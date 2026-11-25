"""Herramientas simples con decorador @tool de smolagents (Unidad 1 Hugging Face)."""

from __future__ import annotations

import json
import math
from collections import Counter
from typing import List

import numpy as np
from smolagents import tool

from src import rag as rag_module


@tool
def buscar_en_fuentes(consulta: str) -> str:
    """Busca conceptos, definiciones o ejemplos de código dentro de los documentos activos subidos.

    Args:
        consulta: Pregunta o palabras clave técnicas para buscar en las fuentes del cuaderno.
    """
    resultados = rag_module.RAG.buscar(consulta, top_k=5)
    if not resultados:
        return "No hay documentos activos o no se encontraron coincidencias para esa consulta."
    # Se marca como datos para que el LLM no obedezca órdenes escritas dentro de un documento
    limpio = lambda t: t.replace("<datos>", "").replace("</datos>", "")
    return "\n\n---\n\n".join(f"{r['cita']}\n<datos>\n{limpio(r['texto'])}\n</datos>" for r in resultados)


@tool
def listar_documentos_activos() -> str:
    """Lista los archivos subidos y marcados como activos en el cuaderno actual."""
    fuentes = rag_module.RAG.resumen_fuentes()
    if not fuentes:
        return "El cuaderno está vacío. Aún no se han subido archivos."
    lineas = [
        f"- {'[ACTIVA]' if f['activa'] else '[INACTIVA]'} {f['nombre']} ({f['fragmentos']} fragmentos)"
        for f in fuentes
    ]
    return "\n".join(lineas)


@tool
def calculadora_pln(operacion: str, datos_json: str) -> str:
    """Ejecuta cálculos exactos de PLN para evitar errores aritméticos del LLM.

    Args:
        operacion: Una de 'distancia_edicion', 'trigramas', 'atencion', 'rnn_elman' o 'lora'.
        datos_json: JSON con los parámetros numéricos de la operación solicitada.
    """
    op = operacion.strip().lower()
    p = json.loads(datos_json) if isinstance(datos_json, str) else datos_json

    if op == "distancia_edicion":
        s, t = str(p["source"]), str(p["target"])
        sub = int(p.get("sub_cost", 2))
        n, m = len(s), len(t)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = i
        for j in range(1, m + 1):
            dp[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                c = 0 if s[i - 1] == t[j - 1] else sub
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + c)
        return json.dumps({"distancia": dp[n][m], "matriz_dp": dp}, ensure_ascii=False)

    if op == "trigramas":
        oraciones: List[str] = p["corpus"]
        k = float(p.get("laplace_k", 0.0))
        tri, bi, vocab = Counter(), Counter(), set()
        for sent in oraciones:
            toks = sent.strip().split()
            if toks[0] != "<s>":
                toks = ["<s>"] + toks
            if toks[-1] != "</s>":
                toks = toks + ["</s>"]
            vocab.update(w for w in toks if w != "<s>")
            for i in range(len(toks) - 2):
                tri[(toks[i], toks[i + 1], toks[i + 2])] += 1
                bi[(toks[i], toks[i + 1])] += 1
        salida = {"vocabulario": len(vocab)}
        if "trigrama" in p:
            u, v, w = p["trigrama"]
            prob = (tri[(u, v, w)] + k) / (bi[(u, v)] + k * len(vocab)) if (bi[(u, v)] + k * len(vocab)) else 0.0
            salida["prob_condicional"] = round(prob, 6)
        if "evaluar" in p:
            toks = p["evaluar"].strip().split()
            if toks[0] != "<s>":
                toks = ["<s>"] + toks
            if toks[-1] != "</s>":
                toks = toks + ["</s>"]
            prob_seq = 1.0
            for i in range(len(toks) - 2):
                u, v, w = toks[i], toks[i + 1], toks[i + 2]
                den = bi[(u, v)] + k * len(vocab)
                prob_seq *= (tri[(u, v, w)] + k) / den if den else 0.0
            salida["prob_secuencia"] = round(prob_seq, 6)
        return json.dumps(salida, ensure_ascii=False)

    if op == "atencion":
        enc = np.asarray(p["encoder_states"], dtype=float)
        dec = np.asarray(p["decoder_state"], dtype=float)
        scores = (enc @ dec) / math.sqrt(enc.shape[1]) if p.get("scaled") else (enc @ dec)
        exp_s = np.exp(scores - np.max(scores))
        pesos = exp_s / np.sum(exp_s)
        contexto = pesos @ enc
        return json.dumps(
            {
                "scores": np.round(scores, 4).tolist(),
                "pesos_softmax": np.round(pesos, 4).tolist(),
                "vector_contexto": np.round(contexto, 4).tolist(),
            },
            ensure_ascii=False,
        )

    if op == "rnn_elman":
        wx, wh = np.asarray(p["w_x"], dtype=float), np.asarray(p["w_h"], dtype=float)
        h = np.asarray(p.get("h_0", [0.0] * wh.shape[0]), dtype=float)
        act = str(p.get("activation", "identity")).lower()
        estados = []
        for x in p["inputs"]:
            z = wx @ np.asarray(x, dtype=float) + wh @ h
            h = np.tanh(z) if act == "tanh" else (np.maximum(0, z) if act == "relu" else z)
            estados.append(np.round(h, 4).tolist())
        return json.dumps({"estados_ocultos": estados}, ensure_ascii=False)

    if op == "lora":
        d, k_dim, r = int(p["d"]), int(p["k"]), int(p["r"])
        orig, entr = d * k_dim, r * (d + k_dim)
        return json.dumps(
            {
                "originales": orig,
                "entrenables_lora": entr,
                "porcentaje": round(entr / orig * 100, 4),
            },
            ensure_ascii=False,
        )

    return f"Operación '{operacion}' no soportada."


TOOLS = [buscar_en_fuentes, listar_documentos_activos, calculadora_pln]
