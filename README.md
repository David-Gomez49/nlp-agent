# DennarIA — Agente Académico Autónomo de PLN con Fuentes Dinámicas

**Framework `smolagents` (`CodeAgent`) · Ingesta Dinámica Multiformato · RAG Híbrido Bilingüe (`Embeddings + BM25 + RRF`) · Calculadoras Exactas en Python · Fábrica Multimodelo (`Gemini` + Proveedores Gratuitos)**

Proyecto 3 de la asignatura *Fundamentos de Procesamiento de Lenguaje Natural* — Ingeniería de Sistemas, Universidad de Antioquia (UdeA).  
**Autores:** David Gómez Agudelo & Santiago Trespalacios Bolívar  
**Profesor:** Antonio Jesús Tamayo Herrera, Ph.D.  
**Video demostrativo (Sustentación ≤ 12 min):** *[Pegar enlace de YouTube / Drive aquí]*

---

## 1. Descripción General

**DennarIA** es un agente tutor inteligente para cursos universitarios (inspirado en la gestión de fuentes de NotebookLM y construido sobre **`smolagents`** de Hugging Face) diseñado en una arquitectura limpia, transparente y modular de **4 archivos Python**:

1. **Gestión Dinámica de Fuentes y Privacidad (`src/rag.py`):**
   - Subida en caliente de materiales del curso en múltiples formatos (`.pdf`, `.vtt`, `.srt`, `.ipynb`, `.docx`, `.md`, `.txt`, `.csv`) y creación de notas directas.
   - **Anonimización automática de grabaciones de clase:** conserva las intervenciones del docente (`PROFESOR:`) y anonimiza automáticamente los nombres personales de compañeros en transcripciones y chats de Zoom (`ESTUDIANTE:`).
   - **Control granular en tiempo real (*switches*):** permite activar o desactivar documentos individuales al instante y detecta contenido duplicado entre formatos para evitar sesgos en la recuperación.
   - **Búsqueda Híbrida Bilingüe (`SentenceTransformer + BM25Okapi` con *Reciprocal Rank Fusion*):** combina similitud semántica multilingüe con coincidencia léxica exacta sin tildes.

2. **Herramientas Especializadas con `@tool` (`src/tools.py`):**
   - `buscar_en_fuentes(consulta)`: recupera los fragmentos más relevantes de las fuentes activas con cita exacta `[Fuente: archivo | ubicación]` encapsulados en etiquetas `<datos>...</datos>` contra inyección indirecta.
   - `listar_documentos_activos()`: inspecciona el catálogo actual de documentos y su estado.
   - `calculadora_pln(operacion, datos_json)`: verifica de forma determinista problemas matemáticos de PLN (**Modelos de Trigramas MLE/Laplace**, **Distancia Mínima de Edición Levenshtein**, **Atención Producto Punto / Escalada**, **Paso Forward en RNN de Elman** y **Parámetros Entrenables en LoRA**).
   - `consultar_progreso()`: diagnostica los temas con mayor déficit de aciertos del estudiante.
   - `crear_quiz(tema, preguntas)`: valida citas reales y registra cuestionarios de selección múltiple desde el chat.

3. **Cerebro ReAct Multimodelo y Generación Progresiva de Quizzes (`src/agent.py`):**
   - Usa `CodeAgent` de `smolagents` capaz de escribir y ejecutar Python seguro para cualquier cálculo adicional.
   - **Fábrica Multimodelo Intercambiable:** soporta **Google Gemini** (`gemini-3.5-flash-lite`, `gemini-4-hydrogen`, `gemini-4-argon`, `gemma-4-31b-it`, `gemini-2.5-flash`), **Hugging Face Serverless** (`Qwen2.5-72B`, `Llama-3.3-70B`), **Groq Cloud**, **OpenRouter (`:free`)** y **Ollama Local (100 % offline)**.
   - **Quizzes de `X` preguntas con cola progresiva e historial:** genera la primera pregunta de inmediato (4 opciones, 1 correcta) y encola las preguntas `2..X` en segundo plano mientras el estudiante responde, guardando todo el historial y estadísticas de dominio por tema en `datos/estado.json`.
   - **Telemetría integrada:** mide llamadas, errores, tokens de entrada/salida (incluyendo razonamiento) y latencia por consulta y por conversación.

4. **Backend FastAPI + Interfaz Web Minimalista (`app.py` + `web/`):**
   - Interfaz limpia con modales nativos `<dialog>`, barra de progreso de subida de archivos, renderizado matemático con **KaTeX**, visor de trazas de razonamiento ReAct, interruptor individual de herramientas y panel de métricas de uso.

---

## 2. Arquitectura del Sistema

```mermaid
flowchart LR
    U["Estudiante / Docente (Web UI + KaTeX)"] --> API["FastAPI (app.py)"]
    API --> GUARD["Percepción: Guardarraíl Anti-Injection"]
    GUARD --> AG["Cerebro: smolagents CodeAgent (src/agent.py)"]
    AG --> T1["@tool buscar_en_fuentes"]
    AG --> T2["@tool listar_documentos_activos"]
    AG --> T3["@tool calculadora_pln + Python Sandbox"]
    AG --> T4["@tool consultar_progreso"]
    AG --> T5["@tool crear_quiz"]
    T1 --> RAG[("Índice Híbrido: Embeddings + BM25 (src/rag.py)")]
    T2 --> RAG
    T4 --> STATE[("Memoria JSON: datos/estado.json")]
    T5 --> STATE
    RAG <--> STATE
```

---

## 3. Estructura del Repositorio

```text
├── Proyecto3_Agente_Academico_NLP.ipynb         # Informe técnico ejecutable (marco teórico, demos, evaluación, ética y conclusiones)
├── app.py                                       # Servidor FastAPI (fuentes, chats, guías, quizzes, tools y métricas)
├── src/
│   ├── rag.py                                   # Ingesta multiformato, anonimización, RAG híbrido RRF y persistencia
│   ├── tools.py                                 # 5 herramientas @tool de smolagents y calculadoras exactas de PLN
│   └── agent.py                                 # Fábrica multimodelo, CodeAgent ReAct, guías, quizzes y telemetría
│   └── evaluar_agente.py                            # Script auxiliar reproducible de evaluación (RAG híbrido, E2E y baseline Zero-Shot)
├── web/
│   ├── index.html                               # Estructura semántica con modales <dialog> y soporte KaTeX
│   ├── styles.css                               # Sistema de diseño minimalista claro/oscuro
│   └── app.js                                   # Cliente SPA: chats, subida con progreso, cola de quizzes y gráficas
├── data/
│   └── benchmark_curso_nlp.json                 # Benchmark Gold Standard (20 casos en 4 categorías)
├── resultados/
│   ├── metricas_subsistemas.json                # Resumen cuantitativo global (recuperación, citas, cálculo PLN, seguridad, E2E)
│   ├── evaluacion_recuperacion_hibrida.csv      # Desglose por consulta evaluada (17 consultas con fuente esperada)
│   ├── evaluacion_agente_e2e.json               # Registro completo de respuestas y trazas ReAct sobre los 20 casos
│   ├── evaluacion_agente_e2e.csv                # Tabla resumen de cobertura, citas, exactitud y eficiencia por caso
│   ├── comparacion_baselines.csv                # Comparación cuantitativa: Zero-Shot vs. RAG Estático vs. DennarIA
│   ├── grafica_recuperacion_y_seguridad.png     # Visualización de métricas de recuperación multiformato y subsistemas
│   └── grafica_comparacion_baselines.png        # Visualización comparativa frente a baselines
├── tests/
│   ├── test_academic_agent.py                   # Pruebas unitarias de RAG, calculadoras, quizzes múltiples y API (4 tests)
│   └── test_dennaria.py                         # Pruebas de privacidad Zoom, anti-injection, citas y telemetría (9 tests)
├── requirements.txt                             # Dependencias reproducibles (Python 3.10+)
└── .env.example                                 # Plantilla de variables de entorno multimodelo
```

---

## 4. Instalación y Ejecución Rápida

```powershell
# 1. Crear y activar entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configurar llave de API (o ingresarla directamente desde el modal Ajustes en la web)
copy .env.example .env

# 3. Iniciar el servidor web interactivo
python app.py
```

Abre `http://127.0.0.1:7860` en tu navegador.

---

## 5. Pruebas Automatizadas, Evaluación Experimental e Informe Técnico

```powershell
# Ejecutar toda la suite de pruebas automatizadas (13 tests)
python -m pytest tests/ -v

# Regenerar todas las métricas, tablas y gráficas experimentales en resultados/
cd src
python evaluar_agente.py
```

El informe técnico completo con marco teórico, demostraciones ejecutables, tablas de resultados, gráficas comparativas, ejemplos de trazas ReAct, análisis de errores, consideraciones éticas, conclusiones y referencias se encuentra en [`Proyecto3_Agente_Academico_NLP.ipynb`](Proyecto3_Agente_Academico_NLP.ipynb).

---

## 6. Consideraciones Éticas, Limitaciones y Seguridad

- **Privacidad estudiantil por defecto:** toda transcripción (`.vtt`, `.srt`, `.txt`) anonimiza los nombres de los estudiantes (`ESTUDIANTE:`) conservando únicamente la etiqueta `PROFESOR:`.
- **Mitigación de alucinaciones y transparencia epistémica:** el agente exige citas textuales `[Fuente: archivo | ubicación]` verificadas contra `RAG.citas_activas()`; si las fuentes activas no contienen la respuesta, responde explícitamente *«No encontré evidencia en tus fuentes»*.
- **Defensa ante *Prompt Injection* directo e indirecto:** filtro de percepción mediante expresiones regulares (`es_prompt_injection`) + encapsulamiento de fragmentos documentales en etiquetas `<datos>...</datos>` + ejecución de código Python en el sandbox restringido de `smolagents`.
- **Limitaciones técnicas:** la calidad de recuperación sobre PDFs escaneados depende de que contengan capa de texto extraíble por `PyMuPDF`, y la latencia en consultas complejas de múltiples pasos ReAct (2 a 4 llamadas al LLM) es superior a la de un RAG estático simple a cambio de mayor precisión documental y matemática.
