"""Backend FastAPI minimalista para DennarIA (fuentes, chats, guías, quiz, tools y métricas)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agent import (
    PROVEEDORES,
    generar_guia,
    generar_quiz_4_opciones,
    preguntar_agente,
    resumen_tools,
)
from src.rag import PROJECT_ROOT, RAG

WEB_DIR = PROJECT_ROOT / "web"
app = FastAPI(title="DennarIA", version="3.0-simple")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.middleware("http")
async def revalidar_cache(request, call_next):
    """El navegador comprueba siempre si hay versión nueva; así no mezcla HTML y JS distintos."""
    respuesta = await call_next(request)
    respuesta.headers["Cache-Control"] = "no-cache"
    return respuesta


class SourcesAction(BaseModel):
    action: str  # "toggle" | "note" | "delete"
    activas: Optional[List[str]] = None
    nombre: Optional[str] = None
    titulo: Optional[str] = None
    texto: Optional[str] = None


class ChatRequest(BaseModel):
    chat_id: str
    pregunta: str
    proveedor: str = "gemini"
    modelo: Optional[str] = None
    api_key: Optional[str] = None


class GuideRequest(BaseModel):
    tipo: str = "resumen"
    proveedor: str = "gemini"
    modelo: Optional[str] = None
    api_key: Optional[str] = None


class QuizRequest(BaseModel):
    tema: str = ""
    dificultad: str = "intermedio"
    cantidad: int = 1
    quiz_id: Optional[str] = None
    total_esperado: Optional[int] = None
    proveedor: str = "gemini"
    modelo: Optional[str] = None
    api_key: Optional[str] = None


class ToolRequest(BaseModel):
    nombre: str
    activa: bool


class QuizAnswerRequest(BaseModel):
    tema: str = "PLN"
    acerto: bool
    quiz_id: Optional[str] = None
    pregunta_idx: Optional[int] = None
    elegida: Optional[int] = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    return {
        "proveedores": PROVEEDORES,
        "fuentes": RAG.resumen_fuentes(),
        "chats": RAG.resumen_chats(),
        "tools": resumen_tools(),
        "progreso": RAG.state.get("progreso", {}),
        "quizzes": RAG.state.get("quizzes", []),
    }


@app.post("/api/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    anonimizar: bool = Form(default=True),
) -> Dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="mpln_up_"))
    reportes = []
    try:
        for f in files:
            dest = tmp / Path(f.filename or "documento.txt").name
            with dest.open("wb") as fh:
                shutil.copyfileobj(f.file, fh)
            reportes.append(RAG.agregar_archivo(dest, anonimizar=anonimizar))
        return {"reportes": reportes, "fuentes": RAG.resumen_fuentes()}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/api/sources")
def manage_sources(req: SourcesAction) -> Dict[str, Any]:
    if req.action == "toggle":
        RAG.actualizar_activas(req.activas or [])
    elif req.action == "note":
        if not req.texto or len(req.texto.strip()) < 20:
            raise HTTPException(status_code=400, detail="Escribe al menos 20 caracteres.")
        RAG.agregar_nota(req.titulo or "Apunte", req.texto)
    elif req.action == "delete" and req.nombre:
        RAG.eliminar_fuente(req.nombre)
    return {"fuentes": RAG.resumen_fuentes()}


@app.get("/api/chats/{chat_id}")
def leer_chat(chat_id: str) -> Dict[str, Any]:
    chat = RAG.leer_chat(chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail="Ese chat no existe.")
    return chat


@app.delete("/api/chats/{chat_id}")
def borrar_chat(chat_id: str) -> Dict[str, Any]:
    RAG.eliminar_chat(chat_id)
    return {"chats": RAG.resumen_chats()}


@app.post("/api/tools")
def activar_tool(req: ToolRequest) -> Dict[str, Any]:
    if req.nombre not in [t["nombre"] for t in resumen_tools()]:
        raise HTTPException(status_code=404, detail="Esa herramienta no existe.")
    RAG.activar_tool(req.nombre, req.activa)
    return {"tools": resumen_tools()}


@app.get("/api/uso")
def uso() -> List[Dict[str, Any]]:
    """Un registro por consulta al agente: fecha, tipo, chat, modelo, llamadas, tokens y latencia."""
    return RAG.state["uso"]


@app.post("/api/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    if not req.pregunta.strip():
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")
    chat_previo = RAG.leer_chat(req.chat_id)
    historial = chat_previo["mensajes"] if chat_previo else []
    try:
        res = preguntar_agente(
            req.pregunta, req.proveedor, req.modelo, req.api_key, historial, chat_id=req.chat_id
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    chat_nuevo = RAG.agregar_mensajes(
        req.chat_id,
        [
            {"role": "user", "content": req.pregunta.strip()},
            {
                "role": "assistant",
                "content": res["respuesta"],
                "pasos": res["pasos_usados"],
                "traza": res["traza_resumida"],
                "latencia": res["latencia"],
                "tokens": res["tokens"],
            },
        ],
    )
    return {
        "mensajes": chat_nuevo["mensajes"],
        "chats": RAG.resumen_chats(),
        "quizzes": RAG.state["quizzes"],  # el agente pudo crear uno
    }


def exigir_fuentes() -> None:
    """La guía y el quiz se construyen a partir de las fuentes activas."""
    if not any(f["activa"] for f in RAG.resumen_fuentes()):
        raise HTTPException(status_code=400, detail="Activa o sube al menos una fuente primero.")
    if not RAG.tool_activa("buscar_en_fuentes"):
        raise HTTPException(status_code=400, detail="Activa buscar_en_fuentes en Herramientas primero.")


@app.post("/api/guide")
def guide(req: GuideRequest) -> Dict[str, Any]:
    exigir_fuentes()
    try:
        return generar_guia(req.tipo, req.proveedor, req.modelo, req.api_key)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/quiz")
def quiz(req: QuizRequest) -> Dict[str, Any]:
    exigir_fuentes()
    try:
        nuevo = generar_quiz_4_opciones(
            req.tema,
            req.dificultad,
            req.cantidad,
            req.proveedor,
            req.modelo,
            req.api_key,
            quiz_id=req.quiz_id,
            total_esperado=req.total_esperado,
        )
        return {"quiz": nuevo, "quizzes": RAG.state.get("quizzes", [])}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/quiz/answer")
def quiz_answer(req: QuizAnswerRequest) -> Dict[str, Any]:
    progreso = RAG.registrar_quiz(
        req.tema,
        req.acerto,
        quiz_id=req.quiz_id,
        pregunta_idx=req.pregunta_idx,
        elegida=req.elegida,
    )
    quiz_actual = RAG.leer_quiz(req.quiz_id) if req.quiz_id else None
    return {
        "progreso": progreso,
        "quiz": quiz_actual,
        "quizzes": RAG.state.get("quizzes", []),
    }


@app.delete("/api/quiz/{quiz_id}")
def delete_quiz(quiz_id: str) -> Dict[str, Any]:
    RAG.eliminar_quiz(quiz_id)
    return {"quizzes": RAG.state.get("quizzes", [])}


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=7860, reload=True)
