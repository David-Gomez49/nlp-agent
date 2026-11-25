"""Motor simple de subida dinámica, anonimización y búsqueda híbrida (Embeddings + BM25).

Todo el estado (fuentes, chats, progreso de quizzes y uso de la API) se guarda
en un único archivo legible `datos/estado.json` sin necesidad de bases SQL complejas.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "datos"
# Las pruebas y la evaluación usan otro archivo para no tocar los datos del usuario
STATE_FILE = Path(os.getenv("DENNARIA_ESTADO") or DATA_DIR / "estado.json")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_ENCODER = None
_STOPWORDS = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un",
    "para", "con", "no", "una", "su", "al", "lo", "como", "pero", "the", "and", "for",
    "that", "this", "with", "from", "are", "was", "have", "not", "can", "using",
}
# Hablante de una transcripción o chat: hora opcional y luego nombre y apellido, o una palabra en mayúsculas
_MAY = "A-ZÁÉÍÓÚÑÜ"
_SPEAKER_RE = re.compile(
    rf"^(?:\d\d:\d\d:\d\d\s+)?([{_MAY}][\w.'-]*(?:\s+(?:de|del|la|[{_MAY}][\w.'-]*)){{1,6}}|[{_MAY}]{{4,}}):\s*(.+)$"
)
_PROFESORES = ("tamayo", "ortiz", "profesor", "docente")


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))


def _anonimizar_linea(linea: str, activo: bool = True) -> str:
    """Conserva al profesor y oculta nombres propios de estudiantes en transcripciones."""
    if not activo:
        return linea
    m = _SPEAKER_RE.match(linea.strip())
    if not m:
        return linea
    hablante, texto = m.group(1).lower(), m.group(2).strip()
    if any(k in hablante for k in _PROFESORES):
        return f"PROFESOR: {texto}"
    return f"ESTUDIANTE: {texto}"


def _nombres_estudiantes(texto: str) -> set[str]:
    """Nombres y apellidos (4 letras o más) de quienes hablan en la transcripción, sin el profesor."""
    hablantes = {m[1].lower() for l in texto.splitlines() if (m := _SPEAKER_RE.match(l.strip()))}
    profes = {h for h in hablantes if any(k in h for k in _PROFESORES)}
    palabras = lambda grupo: {_sin_tildes(p) for h in grupo for p in h.split() if len(p) >= 4}
    return palabras(hablantes - profes - {"estudiante"}) - palabras(profes)


def _ocultar_nombres(texto: str, nombres: set[str]) -> str:
    """Reemplaza los nombres de estudiantes mencionados dentro de lo que se dice."""
    return re.sub(
        rf"\b[{_MAY}]\w{{3,}}",
        lambda m: "ESTUDIANTE" if _sin_tildes(m[0].lower()) in nombres else m[0],
        texto,
    )


def _nombre_base(archivo: str) -> str:
    """Nombre sin extensión ni « (1)»: sirve para detectar el mismo material en dos formatos."""
    return re.sub(r" \(\d+\)$", "", Path(archivo).stem).lower()


def _trocear(texto: str, max_chars: int = 1400, overlap: int = 180) -> List[str]:
    limpio = re.sub(r"\n{3,}", "\n\n", texto.strip())
    if len(limpio) < 25:
        return []
    if len(limpio) <= max_chars:
        return [limpio]
    partes, paso = [], max_chars - overlap
    for i in range(0, len(limpio), paso):
        trozo = limpio[i : i + max_chars].strip()
        if len(trozo) >= 25:
            partes.append(trozo)
    return partes


def _leer_archivo(ruta: Path, anonimizar: bool = True) -> List[Dict[str, str]]:
    """Extrae fragmentos con ubicación exacta desde PDF, VTT/SRT, IPYNB, DOCX, MD o TXT."""
    ext = ruta.suffix.lower()
    fragmentos: List[Dict[str, str]] = []

    if ext == ".pdf":
        import pymupdf

        with pymupdf.open(ruta) as pdf:
            for num, pag in enumerate(pdf, start=1):
                for parte in _trocear(pag.get_text("text") or ""):
                    fragmentos.append({"ubicacion": f"Pág. {num}", "texto": parte})

    elif ext == ".ipynb":
        nb = json.loads(ruta.read_text(encoding="utf-8", errors="replace"))
        for idx, celda in enumerate(nb.get("cells", []), start=1):
            src = "".join(celda.get("source", [])).strip()
            if len(src) < 15:
                continue
            etiqueta = f"Celda {idx} ({'Código' if celda.get('cell_type') == 'code' else 'Teoría'})"
            texto = f"```python\n{src}\n```" if celda.get("cell_type") == "code" else src
            for parte in _trocear(texto, max_chars=2000):
                fragmentos.append({"ubicacion": etiqueta, "texto": parte})

    elif ext == ".docx":
        from docx import Document

        texto = "\n\n".join(p.text.strip() for p in Document(str(ruta)).paragraphs if p.text.strip())
        for idx, parte in enumerate(_trocear(texto), start=1):
            fragmentos.append({"ubicacion": f"Sección {idx}", "texto": parte})

    else:  # .vtt, .srt, .md, .txt, .csv
        raw = ruta.read_text(encoding="utf-8", errors="replace")
        # Solo se anonimizan transcripciones y chats: en unos apuntes "CONCLUSIONES:" no es una persona
        anonimizar = anonimizar and (
            ext in (".vtt", ".srt") or bool(re.search("transcript|chat", ruta.name, re.IGNORECASE))
        )
        nombres = _nombres_estudiantes(raw) if anonimizar else set()
        lineas = []
        for l in raw.splitlines():
            s = l.strip()
            if not s or s.upper().startswith("WEBVTT") or s.isdigit() or "-->" in s:
                continue
            lineas.append(_anonimizar_linea(s, activo=anonimizar))
        limpio = _ocultar_nombres("\n".join(lineas), nombres)
        for idx, parte in enumerate(_trocear(limpio), start=1):
            fragmentos.append({"ubicacion": f"Bloque {idx}", "texto": parte})

    return fragmentos


def _tokenizar(texto: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9_\-\+]{2,}", _sin_tildes(texto.lower())) if t not in _STOPWORDS]


def _embed(textos: List[str], ligero: bool = False) -> np.ndarray:
    global _ENCODER
    if not textos:
        return np.zeros((0, 1), dtype=np.float32)
    if ligero:
        # Vectorizador simple de respaldo para pruebas rápidas sin cargar modelo neuronal
        vecs = np.zeros((len(textos), 128), dtype=np.float32)
        for i, t in enumerate(textos):
            for tok in _tokenizar(t):
                vecs[i, hash(tok) % 128] += 1.0
            norm = np.linalg.norm(vecs[i])
            if norm > 0:
                vecs[i] /= norm
        return vecs

    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer

        _ENCODER = SentenceTransformer(EMBEDDING_MODEL)
        # Por defecto solo lee 128 tokens y casi todos los fragmentos son más largos
        _ENCODER.max_seq_length = 256
    return np.asarray(
        _ENCODER.encode(textos, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )


class SimpleRAG:
    """Almacena fuentes, chats, progreso de quizzes y métricas de uso en estado.json."""

    def __init__(self, state_file: Path = STATE_FILE, lightweight: bool = False) -> None:
        self.state_file = Path(state_file)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.lightweight = lightweight
        self.state: Dict[str, Any] = self._cargar_estado()
        self._vectores: np.ndarray | None = None
        self._bm25: BM25Okapi | None = None
        self._reconstruir_indice()

    def _cargar_estado(self) -> Dict[str, Any]:
        estado: Dict[str, Any] = {"fuentes": [], "progreso": {}}
        if self.state_file.exists():
            estado = json.loads(self.state_file.read_text(encoding="utf-8"))
        estado.setdefault("chats", [])
        estado.setdefault("uso", [])
        estado.setdefault("tools_inactivas", [])
        estado.setdefault("quizzes", [])
        # Migración: antes había una sola conversación guardada en "chat"
        mensajes = estado.pop("chat", [])
        if mensajes:
            estado["chats"].append(
                {"id": "c0", "titulo": mensajes[0]["content"][:60], "mensajes": mensajes}
            )
        return estado

    def guardar(self) -> None:
        self.state_file.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _reconstruir_indice(self) -> None:
        self._chunks_planos: List[Dict[str, str]] = []
        for f in self.state["fuentes"]:
            if not f.get("activa", True):
                continue
            for ch in f["fragmentos"]:
                self._chunks_planos.append(
                    {"archivo": f["nombre"], "ubicacion": ch["ubicacion"], "texto": ch["texto"]}
                )

        if not self._chunks_planos:
            self._vectores, self._bm25 = None, None
            return

        corpus_tok = [_tokenizar(f"{c['archivo']} {c['texto']}") for c in self._chunks_planos]
        self._bm25 = BM25Okapi(corpus_tok)
        self._vectores = _embed([c["texto"] for c in self._chunks_planos], ligero=self.lightweight)

    def agregar_archivo(self, ruta: Path, anonimizar: bool = True) -> Dict[str, Any]:
        fragmentos = _leer_archivo(Path(ruta), anonimizar=anonimizar)
        if not fragmentos:
            return {"nombre": Path(ruta).name, "estado": "vacio", "fragmentos": 0}

        # Reemplaza si ya existía un archivo con el mismo nombre
        self.state["fuentes"] = [f for f in self.state["fuentes"] if f["nombre"] != Path(ruta).name]
        # Si el mismo material ya está en otro formato, queda desactivado para no repetir resultados
        duplicado = any(_nombre_base(f["nombre"]) == _nombre_base(ruta) for f in self.state["fuentes"])
        self.state["fuentes"].append(
            {"nombre": Path(ruta).name, "activa": not duplicado, "fragmentos": fragmentos}
        )
        self.guardar()
        self._reconstruir_indice()
        estado = "duplicado" if duplicado else "agregado"
        return {"nombre": Path(ruta).name, "estado": estado, "fragmentos": len(fragmentos)}

    def agregar_nota(self, titulo: str, texto: str) -> Dict[str, Any]:
        nombre = f"{titulo.strip() or 'Apunte'}.md"
        fragmentos = [{"ubicacion": f"Bloque {i}", "texto": p} for i, p in enumerate(_trocear(texto), 1)]
        if not fragmentos:
            return {"nombre": nombre, "estado": "vacio", "fragmentos": 0}
        self.state["fuentes"] = [f for f in self.state["fuentes"] if f["nombre"] != nombre]
        self.state["fuentes"].append({"nombre": nombre, "activa": True, "fragmentos": fragmentos})
        self.guardar()
        self._reconstruir_indice()
        return {"nombre": nombre, "estado": "agregado", "fragmentos": len(fragmentos)}

    def actualizar_activas(self, nombres_activos: List[str]) -> None:
        activos = set(nombres_activos)
        for f in self.state["fuentes"]:
            f["activa"] = f["nombre"] in activos
        self.guardar()
        self._reconstruir_indice()

    def eliminar_fuente(self, nombre: str) -> None:
        self.state["fuentes"] = [f for f in self.state["fuentes"] if f["nombre"] != nombre]
        self.guardar()
        self._reconstruir_indice()

    def buscar(self, consulta: str, top_k: int = 5, modo: str = "hibrida") -> List[Dict[str, str]]:
        """Busca en las fuentes activas. La app usa "hibrida" (Embeddings + BM25 con Reciprocal
        Rank Fusion); "densa" y "bm25" existen para compararlas en la evaluación."""
        if not self._chunks_planos or not consulta.strip():
            return []

        q_vec = _embed([consulta], ligero=self.lightweight)[0]
        sim_densa = (self._vectores @ q_vec) if self._vectores is not None else np.zeros(len(self._chunks_planos))
        sim_bm25 = self._bm25.get_scores(_tokenizar(consulta)) if self._bm25 else np.zeros(len(self._chunks_planos))

        orden_denso = np.argsort(-sim_densa)
        orden_bm25 = np.argsort(-sim_bm25)

        rrf = np.zeros(len(self._chunks_planos), dtype=np.float64)
        if modo != "bm25":
            for rank, idx in enumerate(orden_denso, start=1):
                rrf[idx] += 1.0 / (60 + rank)
        if modo != "densa":
            for rank, idx in enumerate(orden_bm25, start=1):
                if sim_bm25[idx] > 0:
                    rrf[idx] += 1.0 / (60 + rank)

        mejores = np.argsort(-rrf)[:top_k]
        return [
            {
                "archivo": self._chunks_planos[i]["archivo"],
                "ubicacion": self._chunks_planos[i]["ubicacion"],
                "cita": f"[Fuente: {self._chunks_planos[i]['archivo']} | {self._chunks_planos[i]['ubicacion']}]",
                "texto": self._chunks_planos[i]["texto"],
            }
            for i in mejores
        ]

    def citas_activas(self) -> set[str]:
        """Todas las citas posibles: sirve para detectar las inventadas."""
        return {f"[Fuente: {c['archivo']} | {c['ubicacion']}]" for c in self._chunks_planos}

    # ---- Quizzes de múltiples preguntas y progreso por tema ----

    def _normalizar_pregunta_quiz(self, p: Dict[str, Any], numero: int, tema_default: str) -> Dict[str, Any]:
        opciones = list(p.get("opciones", []))[:4]
        while len(opciones) < 4:
            opciones.append(f"Opción {len(opciones) + 1}")
        ind = int(p.get("indice_correcta", 0))
        if ind < 0 or ind > 3:
            ind = 0
        return {
            "numero": numero,
            "tema": (p.get("tema") or tema_default or "PLN").strip(),
            "pregunta": p.get("pregunta", "").strip(),
            "opciones": opciones,
            "indice_correcta": ind,
            "explicacion": p.get("explicacion", "").strip(),
            "elegida": p.get("elegida"),
            "acerto": p.get("acerto"),
        }

    def guardar_quiz(
        self,
        tema: str,
        dificultad: str,
        preguntas: List[Dict[str, Any]],
        quiz_id: str | None = None,
        total_esperado: int | None = None,
    ) -> Dict[str, Any]:
        """Crea o reemplaza una sesión de quiz (puede crecer progresivamente hasta total_esperado)."""
        qid = quiz_id or f"q{int(datetime.now().timestamp() * 1000)}"
        fecha = datetime.now().isoformat(timespec="seconds")
        items = [
            self._normalizar_pregunta_quiz(p, idx + 1, tema)
            for idx, p in enumerate(preguntas)
        ]

        respondidas = sum(1 for x in items if x["elegida"] is not None)
        aciertos = sum(1 for x in items if x["acerto"] is True)
        meta = max(int(total_esperado or len(items)), len(items))
        quiz_obj = {
            "id": qid,
            "fecha": fecha,
            "tema": (tema or items[0]["tema"] if items else "PLN").strip(),
            "dificultad": dificultad,
            "total": len(items),
            "total_esperado": meta,
            "respondidas": respondidas,
            "aciertos": aciertos,
            "preguntas": items,
        }
        quizzes = [q for q in self.state.setdefault("quizzes", []) if q["id"] != qid]
        self.state["quizzes"] = [quiz_obj] + quizzes
        self.guardar()
        return quiz_obj

    def agregar_preguntas_quiz(
        self,
        quiz_id: str,
        nuevas_preguntas: List[Dict[str, Any]],
    ) -> Dict[str, Any] | None:
        """Agrega nuevas preguntas a un quiz existente que se está generando en segundo plano."""
        q_obj = self.leer_quiz(quiz_id)
        if not q_obj:
            return None
        actuales = q_obj.setdefault("preguntas", [])
        tema_base = q_obj.get("tema") or "PLN"
        for p in nuevas_preguntas:
            actuales.append(self._normalizar_pregunta_quiz(p, len(actuales) + 1, tema_base))
        q_obj["total"] = len(actuales)
        q_obj["total_esperado"] = max(int(q_obj.get("total_esperado") or len(actuales)), len(actuales))
        q_obj["respondidas"] = sum(1 for x in actuales if x["elegida"] is not None)
        q_obj["aciertos"] = sum(1 for x in actuales if x["acerto"] is True)
        self.guardar()
        return q_obj

    def leer_quiz(self, quiz_id: str) -> Dict[str, Any] | None:
        return next((q for q in self.state.get("quizzes", []) if q["id"] == quiz_id), None)

    def eliminar_quiz(self, quiz_id: str) -> None:
        self.state["quizzes"] = [q for q in self.state.get("quizzes", []) if q["id"] != quiz_id]
        self.guardar()

    def registrar_quiz(
        self,
        tema: str,
        acerto: bool,
        quiz_id: str | None = None,
        pregunta_idx: int | None = None,
        elegida: int | None = None,
    ) -> Dict[str, Any]:
        """Registra una respuesta en el progreso por tema y dentro del quiz guardado (sin duplicar)."""
        prog = self.state.setdefault("progreso", {})
        ya_respondida = False

        if quiz_id is not None and pregunta_idx is not None:
            q_obj = self.leer_quiz(quiz_id)
            if q_obj and 0 <= pregunta_idx < len(q_obj["preguntas"]):
                item = q_obj["preguntas"][pregunta_idx]
                if item.get("elegida") is not None:
                    ya_respondida = True
                else:
                    ind_corr = int(item.get("indice_correcta", 0))
                    if elegida is not None:
                        acerto = int(elegida) == ind_corr
                        item["elegida"] = int(elegida)
                    else:
                        item["elegida"] = ind_corr if acerto else -1
                    item["acerto"] = bool(acerto)
                    tema = item.get("tema") or tema
                    q_obj["respondidas"] = sum(1 for x in q_obj["preguntas"] if x["elegida"] is not None)
                    q_obj["aciertos"] = sum(1 for x in q_obj["preguntas"] if x["acerto"] is True)

        if not ya_respondida:
            clave_tema = (tema or "PLN").strip()
            entry = prog.setdefault(clave_tema, {"aciertos": 0, "fallos": 0})
            if acerto:
                entry["aciertos"] += 1
            else:
                entry["fallos"] += 1
            self.guardar()

        return prog

    # ---- Chats (el más reciente va primero) ----

    def leer_chat(self, chat_id: str) -> Dict[str, Any] | None:
        return next((c for c in self.state["chats"] if c["id"] == chat_id), None)

    def agregar_mensajes(self, chat_id: str, nuevos: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Agrega mensajes a un chat; si no existe lo crea usando la pregunta como título."""
        chat = self.leer_chat(chat_id) or {
            "id": chat_id,
            "titulo": nuevos[0]["content"][:60],
            "mensajes": [],
        }
        chat["mensajes"] += nuevos
        self.state["chats"] = [chat] + [c for c in self.state["chats"] if c["id"] != chat_id]
        self.guardar()
        return chat

    def eliminar_chat(self, chat_id: str) -> None:
        self.state["chats"] = [c for c in self.state["chats"] if c["id"] != chat_id]
        self.guardar()

    def resumen_chats(self) -> List[Dict[str, str]]:
        return [{"id": c["id"], "titulo": c["titulo"]} for c in self.state["chats"]]

    # ---- Herramientas del agente (se guardan solo las desactivadas) ----

    def activar_tool(self, nombre: str, activa: bool) -> None:
        inactivas = [t for t in self.state["tools_inactivas"] if t != nombre]
        self.state["tools_inactivas"] = inactivas if activa else inactivas + [nombre]
        self.guardar()

    def tool_activa(self, nombre: str) -> bool:
        return nombre not in self.state["tools_inactivas"]

    # ---- Métricas de uso ----

    def registrar_uso(self, registro: Dict[str, Any]) -> None:
        fecha = datetime.now().isoformat(timespec="seconds")
        self.state["uso"].append({"fecha": fecha, **registro})
        self.guardar()

    def resumen_fuentes(self) -> List[Dict[str, Any]]:
        return [
            {"nombre": f["nombre"], "activa": f["activa"], "fragmentos": len(f["fragmentos"])}
            for f in self.state["fuentes"]
        ]


# Instancia global compartida con tools.py y app.py
RAG = SimpleRAG()
