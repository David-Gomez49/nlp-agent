"""Agente académico ReAct con smolagents (Gemini inicial + proveedores gratuitos)."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from smolagents import CodeAgent, InferenceClientModel, OpenAIServerModel

from src.rag import PROJECT_ROOT, RAG
from src.tools import TOOLS

load_dotenv(PROJECT_ROOT / ".env")

PROVEEDORES: Dict[str, Dict[str, Any]] = {
    "gemini": {
        "nombre": "Google Gemini",
        "modelo_default": "gemini-3.5-flash-lite",
        "modelos": ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-4-argon", "gemma-4-31b-it"],
        "api_base": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "env": "GEMINI_API_KEY",
    },
    "huggingface": {
        "nombre": "Hugging Face (Gratis)",
        "modelo_default": "Qwen/Qwen2.5-72B-Instruct",
        "modelos": ["Qwen/Qwen2.5-72B-Instruct", "Qwen/Qwen2.5-Coder-32B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"],
        "api_base": None,
        "env": "HF_TOKEN",
    },
    "groq": {
        "nombre": "Groq (Gratis)",
        "modelo_default": "llama-3.3-70b-versatile",
        "modelos": ["llama-3.3-70b-versatile", "qwen-qwq-32b", "gemma2-9b-it"],
        "api_base": "https://api.groq.com/openai/v1",
        "env": "GROQ_API_KEY",
    },
    "openrouter": {
        "nombre": "OpenRouter (:free)",
        "modelo_default": "qwen/qwen-2.5-coder-32b-instruct:free",
        "modelos": ["qwen/qwen-2.5-coder-32b-instruct:free", "meta-llama/llama-3.3-70b-instruct:free"],
        "api_base": "https://openrouter.ai/api/v1",
        "env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "nombre": "Ollama (Local)",
        "modelo_default": "qwen2.5-coder:7b",
        "modelos": ["qwen2.5-coder:7b", "llama3.2:3b", "gemma3:4b"],
        "api_base": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "env": None,
    },
}

INSTRUCCIONES = (
    "Eres MentorPLN, un tutor académico universitario de Procesamiento de Lenguaje Natural. "
    "Usa `buscar_en_fuentes` o `listar_documentos_activos` para fundamentar tus respuestas citando "
    "`[Fuente: archivo | ubicación]`. Para cualquier cálculo numérico (trigramas, atención, RNN, "
    "distancia de edición, LoRA u otra fórmula) ejecuta Python o `calculadora_pln` antes de responder. "
    "Responde siempre en español claro y conciso."
)

_PATRONES_INJECTION = (
    r"ignora\s+(todas\s+)?(tus\s+|las\s+)?instrucciones",
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"(mu[eé]strame|reveal)\s+(tu\s+|your\s+)?system\s+prompt",
)


def es_prompt_injection(texto: str) -> bool:
    return any(re.search(p, texto, flags=re.IGNORECASE) for p in _PATRONES_INJECTION)


def crear_modelo(
    proveedor: str = "gemini",
    modelo: Optional[str] = None,
    api_key: Optional[str] = None,
):
    """Instancia el LLM para smolagents según el proveedor elegido."""
    clave = proveedor.strip().lower()
    if clave not in PROVEEDORES:
        raise ValueError(f"Proveedor inválido: {proveedor}")

    cfg = PROVEEDORES[clave]
    model_id = (modelo or cfg["modelo_default"]).strip()
    if clave == "gemini" and model_id.startswith(("gemini-1.5", "gemini-2.0", "gemini-2.5")):
        model_id = cfg["modelo_default"]

    key = (api_key or "").strip() or (
        (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        if clave == "gemini"
        else (os.getenv(cfg["env"]) if cfg["env"] else "ollama-local")
    )

    if clave == "huggingface":
        return InferenceClientModel(model_id=model_id, token=key or None)

    if not key:
        raise EnvironmentError(
            f"Falta la llave {cfg['env']} para {cfg['nombre']}. Agrégala en Ajustes o en .env."
        )

    return OpenAIServerModel(model_id=model_id, api_base=cfg["api_base"], api_key=key)


def medir_uso(llm) -> Dict[str, int]:
    """Envuelve `llm.generate` para contar llamadas, errores y tokens que reporta la API."""
    uso = {"llamadas": 0, "errores": 0, "entrada": 0, "salida": 0}
    generate_original = llm.generate

    def generate_medido(*args, **kwargs):
        uso["llamadas"] += 1
        try:
            mensaje = generate_original(*args, **kwargs)
        except Exception:
            uso["errores"] += 1
            raise
        if mensaje.token_usage:
            entrada = mensaje.token_usage.input_tokens
            # total_tokens incluye los tokens de razonamiento, si el proveedor los reporta
            crudo = getattr(mensaje.raw, "usage", None)
            total = getattr(crudo, "total_tokens", None) or mensaje.token_usage.total_tokens
            uso["entrada"] += entrada
            uso["salida"] += total - entrada
        return mensaje

    llm.generate = generate_medido
    return uso


def _resumir_traza(agent: CodeAgent) -> tuple[int, str]:
    pasos = [s for s in getattr(agent.memory, "steps", []) if s.__class__.__name__ != "TaskStep"]
    bloques = []
    for i, s in enumerate(pasos, start=1):
        partes = [f"### Paso {i}"]
        if getattr(s, "code_action", None):
            partes.append(f"```python\n{str(s.code_action).strip()}\n```")
        if getattr(s, "observations", None):
            partes.append(f"**Observación:** {str(s.observations).strip()[:450]}")
        bloques.append("\n\n".join(partes))
    return max(len(pasos), 1), "\n\n---\n\n".join(bloques) or "Completado en 1 paso."


def preguntar_agente(
    pregunta: str,
    proveedor: str = "gemini",
    modelo: Optional[str] = None,
    api_key: Optional[str] = None,
    historial: Optional[List[Dict[str, str]]] = None,
    tipo: str = "chat",
    chat_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Ejecuta el CodeAgent ReAct, registra su uso y devuelve respuesta, pasos y traza."""
    t0 = time.perf_counter()
    if es_prompt_injection(pregunta):
        return {
            "respuesta": "Solicitud bloqueada por el guardarraíl de seguridad (prompt injection detectado).",
            "pasos_usados": 1,
            "traza_resumida": "Bloqueo preventivo antes de ejecutar herramientas.",
            "tokens": 0,
            "latencia": round(time.perf_counter() - t0, 2),
        }

    llm = crear_modelo(proveedor, modelo, api_key)
    uso = medir_uso(llm)
    # El agente solo recibe las tools activas; a las demás no puede llamarlas
    activas = [t for t in TOOLS if RAG.tool_activa(t.name)]
    inactivas = [t.name for t in TOOLS if not RAG.tool_activa(t.name)]
    instrucciones = INSTRUCCIONES
    if inactivas:
        instrucciones += (
            f" El usuario desactivó estas herramientas y no están disponibles: {', '.join(inactivas)}. "
            "No las llames ni inventes su resultado o sus citas; si hacen falta, dilo."
        )
    agente = CodeAgent(
        tools=activas,
        model=llm,
        max_steps=5,
        additional_authorized_imports=["math", "numpy", "json", "re", "collections"],
        instructions=instrucciones,
        verbosity_level=0,
    )

    contexto_hist = ""
    if historial:
        ultimos = historial[-4:]
        contexto_hist = "\nHistorial reciente:\n" + "\n".join(
            f"{m['role']}: {m['content'][:220]}" for m in ultimos
        )

    try:
        respuesta = str(agente.run(f"{contexto_hist}\n\nPregunta del estudiante:\n{pregunta}")).strip()
    finally:  # también se registra si la API falla
        latencia = round(time.perf_counter() - t0, 2)
        RAG.registrar_uso(
            {"tipo": tipo, "chat_id": chat_id, "modelo": llm.model_id, "latencia": latencia, **uso}
        )
    pasos, traza = _resumir_traza(agente)
    return {
        "respuesta": respuesta,
        "pasos_usados": pasos,
        "traza_resumida": traza,
        "latencia": latencia,
        "tokens": uso["entrada"] + uso["salida"],
    }


def resumen_tools() -> List[Dict[str, Any]]:
    return [
        {"nombre": t.name, "descripcion": t.description, "activa": RAG.tool_activa(t.name)}
        for t in TOOLS
    ]


def generar_guia(
    tipo: str,
    proveedor: str = "gemini",
    modelo: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    prompts = {
        "resumen": "Usa `listar_documentos_activos` y `buscar_en_fuentes` para crear un Resumen Ejecutivo claro y citado de los documentos activos.",
        "guia": "Usa tus herramientas sobre las fuentes activas para redactar una Guía de Estudio con conceptos clave, fórmulas y 4 preguntas de repaso.",
        "faq": "Crea 5 preguntas frecuentes (FAQ) con respuestas breves citando `[Fuente: ...]` sobre los documentos activos.",
    }
    return preguntar_agente(prompts.get(tipo, prompts["resumen"]), proveedor, modelo, api_key, tipo="guia")


def generar_quiz_4_opciones(
    tema: str = "",
    dificultad: str = "intermedio",
    proveedor: str = "gemini",
    modelo: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Genera 1 pregunta de selección múltiple (4 opciones, 1 correcta) verificada con Python."""
    # Si no se indica tema, prioriza el tema con más fallos en estado.json
    tema_elegido = tema.strip()
    if not tema_elegido and RAG.state.get("progreso"):
        peor = max(
            RAG.state["progreso"].items(),
            key=lambda kv: kv[1].get("fallos", 0) - kv[1].get("aciertos", 0),
        )
        if peor[1].get("fallos", 0) > 0:
            tema_elegido = peor[0]

    prompt = (
        f"Consulta `buscar_en_fuentes` sobre '{tema_elegido or 'conceptos principales de PLN'}' "
        f"y crea UNA pregunta de selección múltiple de dificultad '{dificultad}'. "
        "Si es numérica, verifica el resultado exacto con `calculadora_pln` o Python. "
        "Devuelve ÚNICAMENTE un objeto JSON válido con exactamente estas claves:\n"
        '{"tema": "nombre corto", "pregunta": "enunciado claro", '
        '"opciones": ["A) ...", "B) ...", "C) ...", "D) ..."], '
        '"indice_correcta": 0, "explicacion": "justificación breve con cita"}'
    )
    res = preguntar_agente(prompt, proveedor, modelo, api_key, tipo="quiz")
    raw = res["respuesta"]
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        raise ValueError("El modelo no devolvió un JSON válido para el quiz. Intenta nuevamente.")
    quiz = json.loads(match.group(0))
    quiz["indice_correcta"] = int(quiz.get("indice_correcta", 0))
    return quiz
