/* ==========================================================================
   DennarIA — Cliente simple conectado a la API minimalista
   ========================================================================== */

const state = {
  proveedores: {},
  fuentes: [],
  chats: [], // lista del sidebar: [{ id, titulo }]
  chatId: nuevoId(), // chat abierto; el servidor lo crea con el primer mensaje
  mensajes: {}, // mensajes ya cargados por chat: { id: [...] }
  progreso: {},
  quizzes: [], // historial de sesiones de quiz guardadas en estado.json
  tools: [], // [{ nombre, descripcion, activa }]
  uso: [], // un registro por consulta al agente
  usoDias: 7,
  usoChat: null, // id del chat a mostrar en Métricas; null = general
  enviando: null, // id del chat que espera respuesta
  filtro: "",
  quizActual: null, // sesión de quiz activa { id, tema, dificultad, total, total_esperado, respondidas, aciertos, preguntas: [...] }
  quizIdx: 0, // índice de la pregunta visible (0..total-1)
  quizGenerandoId: null, // id del quiz cuyas preguntas restantes se están generando en segundo plano
  quizRunToken: 0, // token para cancelar colas anteriores si el usuario inicia otro quiz
  cfg: {
    proveedor: localStorage.getItem("mpln_provider") || "gemini",
    modelo: localStorage.getItem("mpln_model") || "",
    key: sessionStorage.getItem("mpln_api_key") || "",
    theme: localStorage.getItem("mpln_theme") || "light",
  },
};

const $ = (id) => document.getElementById(id);

function nuevoId() {
  return `c${Date.now()}`;
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: opts.body instanceof FormData ? {} : { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Error ${res.status}`);
  return data;
}

function toast(msg) {
  const el = document.createElement("div");
  el.className = "toast-msg";
  el.textContent = msg;
  $("toast-box").appendChild(el);
  setTimeout(() => el.remove(), 3000);
}

/* ==================== MARKDOWN SEGURO ==================== */

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMd(el, md) {
  const blocks = [];
  const mathTokens = [];

  // 1. Proteger bloques de código
  let txt = String(md || "").replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, _l, code) => {
    blocks.push(`<pre><code>${esc(code.trimEnd())}</code></pre>`);
    return `@@CB${blocks.length - 1}@@`;
  });

  // 2. Proteger LaTeX ($$...$$, \[...\], $...$, \(...\)) antes de aplicar *italics* o **bold**
  txt = txt.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (full) => {
    mathTokens.push(`<div class="math-display">${esc(full)}</div>`);
    return `@@MATH${mathTokens.length - 1}@@`;
  });
  txt = txt.replace(/(?<!\\)\$([^$\n]+?)(?<!\\)\$|\\\(([^)\n]+?)\\\)/g, (full) => {
    mathTokens.push(`<span class="math-inline">${esc(full)}</span>`);
    return `@@MATH${mathTokens.length - 1}@@`;
  });

  const inline = (line) =>
    esc(line)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  const out = [];
  for (const raw of txt.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    if (/^@@CB\d+@@$/.test(line) || /^@@MATH\d+@@$/.test(line)) { out.push(line); continue; }
    const h = line.match(/^(#{1,4})\s+(.+)$/);
    if (h) { out.push(`<h3>${inline(h[2])}</h3>`); continue; }
    if (/^[-*]\s+/.test(line)) { out.push(`<p>• ${inline(line.replace(/^[-*]\s+/, ""))}</p>`); continue; }
    out.push(`<p>${inline(line)}</p>`);
  }
  let html = out.join("\n");
  blocks.forEach((b, i) => { html = html.replace(`@@CB${i}@@`, b); });
  mathTokens.forEach((m, i) => { html = html.replace(`@@MATH${i}@@`, m); });

  if ("setHTML" in Element.prototype) {
    try {
      el.setHTML(html, {
        sanitizer: {
          elements: ["p", "h3", "strong", "em", "code", "pre", "div", "span"],
          attributes: ["class"],
        },
      });
    } catch {
      el.innerHTML = html;
    }
  } else {
    el.innerHTML = html;
  }

  // 3. Renderizar fórmulas con KaTeX si está cargado
  if (typeof window.renderMathInElement === "function") {
    window.renderMathInElement(el, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  }
}

/* ==================== MODALES Y PESTAÑAS ==================== */

function openModal(id, panelId = null) {
  const d = $(id);
  if (!d) return;
  if (panelId) selectTab(d, panelId);
  if (!d.open) d.showModal();
}

function selectTab(root, panelId) {
  root.querySelectorAll('[role="tab"]').forEach((t) => {
    const on = t.dataset.panel === panelId;
    t.setAttribute("aria-selected", on ? "true" : "false");
    const p = $(t.dataset.panel);
    if (p) on ? p.removeAttribute("hidden") : p.setAttribute("hidden", "until-found");
  });
}

function initUI() {
  const hasClosedBy = "closedBy" in HTMLDialogElement.prototype;
  document.querySelectorAll("dialog.apple-modal").forEach((d) => {
    d.addEventListener("close", () => { d.returnValue = ""; });
    if (!hasClosedBy) {
      let downOut = false;
      const out = (e) => {
        const r = d.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      d.addEventListener("pointerdown", (e) => { downOut = e.target === d && out(e); });
      d.addEventListener("pointerup", (e) => { if (downOut && e.target === d && out(e)) d.close(); downOut = false; });
    }
  });
  document.querySelectorAll("[data-close]").forEach((b) => (b.onclick = () => $(b.dataset.close)?.close()));
  document.querySelectorAll(".tablist [role='tab']").forEach((t) =>
    (t.onclick = () => selectTab(t.closest("dialog"), t.dataset.panel))
  );

  const tip = $("apple-tip");
  document.addEventListener("pointerover", (e) => {
    const t = e.target.closest("[data-tip]");
    if (!t) { tip.dataset.visible = "false"; return; }
    tip.textContent = t.dataset.tip;
    tip.hidePopover(); // reabrir lo deja por encima de los <dialog>
    tip.showPopover();
    tip.dataset.visible = "true";
    const r = t.getBoundingClientRect();
    tip.style.top = `${Math.min(r.bottom + 6, innerHeight - 30)}px`;
    tip.style.left = `${Math.max(8, Math.min(r.left, innerWidth - tip.offsetWidth - 8))}px`;
  });
  document.addEventListener("pointerdown", () => { tip.dataset.visible = "false"; });
}

/* ==================== RENDER ==================== */

function applyTheme() {
  document.documentElement.dataset.theme = state.cfg.theme;
  $("chk-dark").checked = state.cfg.theme === "dark";
}

function renderAll() {
  const activas = state.fuentes.filter((f) => f.activa).length;
  const total = state.fuentes.length;
  const provName = state.proveedores[state.cfg.proveedor]?.nombre || state.cfg.proveedor;

  $("top-sources-pill").textContent = `${activas} fuentes activas`;
  $("top-sources-pill").dataset.active = activas > 0 ? "true" : "false";
  $("top-model-pill").textContent = `${provName} · ${state.cfg.modelo}`;

  $("hero-status-line").textContent =
    total === 0
      ? "Sube tus documentos desde Fuentes para empezar."
      : `Trabajando con ${activas} fuentes activas de ${total} cargadas.`;

  renderChats();
  renderChat();
  renderSources();
  renderQuizSession();
  renderProgress();
  renderTools();
}

function renderChats() {
  const list = $("chats-list");
  list.replaceChildren();
  $("chats-cap").hidden = state.chats.length === 0;

  state.chats.forEach((c) => {
    const row = document.createElement("div");
    row.className = "conv-item";
    row.dataset.active = c.id === state.chatId ? "true" : "false";

    const open = document.createElement("button");
    open.type = "button";
    open.className = "conv-btn";
    open.textContent = c.titulo;
    if (c.id === state.chatId) open.setAttribute("aria-current", "true");
    open.onclick = () => openChat(c.id);
    row.appendChild(open);

    if (c.id !== state.enviando) {
      const del = document.createElement("button");
      del.type = "button";
      del.className = "conv-del";
      del.setAttribute("aria-label", `Eliminar chat: ${c.titulo}`);
      del.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M18 6 6 18M6 6l12 12"/></svg>`;
      // Primer clic pide confirmación, el segundo elimina
      del.onclick = () => {
        if (del.dataset.confirm === "true") { deleteChat(c.id); return; }
        del.dataset.confirm = "true";
        del.textContent = "Eliminar";
        del.setAttribute("aria-label", `Confirmar eliminar chat: ${c.titulo}`);
      };
      row.onmouseleave = () => { if (del.dataset.confirm === "true") renderChats(); };
      row.appendChild(del);
    }
    list.appendChild(row);
  });
}

function renderChat() {
  const mensajes = state.mensajes[state.chatId] || [];
  const pensando = state.enviando === state.chatId;
  const empty = mensajes.length === 0 && !pensando;
  $("empty-hero").hidden = !empty;
  $("messages-stream").hidden = empty;
  $("chat-usage-btn").hidden = empty;
  if (empty) return;

  const stream = $("messages-stream");
  stream.replaceChildren();
  mensajes.forEach((m) => {
    if (m.role === "user") {
      const div = document.createElement("div");
      div.className = "msg-user";
      div.textContent = m.content;
      stream.appendChild(div);
    } else {
      const wrap = document.createElement("div");
      wrap.className = "msg-assistant";
      const body = document.createElement("div");
      body.className = "prose";
      renderMd(body, m.content);
      wrap.appendChild(body);

      if (m.traza) {
        const meta = document.createElement("div");
        const b = document.createElement("button");
        b.type = "button";
        b.className = "chip tabular";
        const tokens = m.tokens ? ` · ${num(m.tokens)} tokens` : "";
        b.textContent = `Ver razonamiento · ${m.pasos || 1} pasos · ${m.latencia || 0}s${tokens}`;
        b.onclick = () => {
          renderMd($("trace-body"), m.traza);
          openModal("modal-trace");
        };
        meta.appendChild(b);
        wrap.appendChild(meta);
      }
      stream.appendChild(wrap);
    }
  });

  if (pensando) {
    const sh = document.createElement("div");
    sh.className = "shimmer";
    sh.textContent = "Pensando y verificando con herramientas…";
    stream.appendChild(sh);
  }
  $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight;
}

function renderSources() {
  const activas = state.fuentes.filter((f) => f.activa).length;
  $("sources-count-label").textContent = `${activas} activas de ${state.fuentes.length}`;

  const list = $("sources-list");
  list.replaceChildren();
  const q = state.filtro.toLowerCase();
  const visibles = state.fuentes.filter((f) => !q || f.nombre.toLowerCase().includes(q));

  if (visibles.length === 0) {
    list.innerHTML = `<p style="font-size:13px;color:var(--text-muted);">Sin archivos cargados.</p>`;
    return;
  }

  visibles.forEach((f) => {
    const row = document.createElement("div");
    row.className = "file-row";

    const sw = document.createElement("input");
    sw.type = "checkbox";
    sw.className = "apple-switch";
    sw.checked = Boolean(f.activa);
    sw.setAttribute("aria-label", f.nombre);
    sw.onchange = () => {
      const next = state.fuentes
        .filter((x) => (x.nombre === f.nombre ? sw.checked : x.activa))
        .map((x) => x.nombre);
      toggleSources(next);
    };

    const name = document.createElement("span");
    name.className = "file-row-name";
    name.textContent = f.nombre;

    const cnt = document.createElement("span");
    cnt.className = "tabular";
    cnt.style.fontSize = "11.5px";
    cnt.style.color = "var(--text-muted)";
    cnt.textContent = `${f.fragmentos} frag.`;

    const del = document.createElement("button");
    del.type = "button";
    del.className = "icon-btn";
    del.style.width = "24px";
    del.style.height = "24px";
    del.setAttribute("aria-label", `Eliminar ${f.nombre}`);
    del.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M18 6 6 18M6 6l12 12"/></svg>`;
    del.onclick = async () => {
      const r = await api("/api/sources", {
        method: "POST",
        body: JSON.stringify({ action: "delete", nombre: f.nombre }),
      });
      state.fuentes = r.fuentes;
      renderAll();
    };

    row.append(sw, name, cnt, del);
    list.appendChild(row);
  });
}

function renderProgress() {
  const box = $("progress-box");
  if (!box) return;

  const entries = Object.entries(state.progreso || {});
  const quizzes = state.quizzes || [];

  if (entries.length === 0 && quizzes.length === 0) {
    box.innerHTML = `<div class="soft-box prose"><p style="color:var(--text-muted);">Genera y responde un Quiz para ver tu dominio por tema y el historial de sesiones guardadas.</p></div>`;
    return;
  }

  let totalAciertos = 0;
  let totalFallos = 0;
  entries.forEach(([, v]) => {
    totalAciertos += v.aciertos || 0;
    totalFallos += v.fallos || 0;
  });
  const totalResp = totalAciertos + totalFallos;
  const pctGlobal = totalResp ? Math.round((totalAciertos / totalResp) * 100) : 0;

  const kpisHtml = `
    <div class="usage-tiles tabular" style="margin-bottom: 16px;">
      <div class="usage-tile"><span>Quizzes guardados</span><strong>${quizzes.length}</strong></div>
      <div class="usage-tile"><span>Respuestas totales</span><strong>${totalAciertos} / ${totalResp}</strong></div>
      <div class="usage-tile"><span>Precisión global</span><strong>${pctGlobal}%</strong></div>
    </div>
  `;

  let temasHtml = "";
  if (entries.length > 0) {
    const filas = entries
      .sort((a, b) => (b[1].fallos - b[1].aciertos) - (a[1].fallos - a[1].aciertos))
      .map(([tema, v]) => {
        const tot = (v.aciertos || 0) + (v.fallos || 0);
        const pct = tot ? Math.round(((v.aciertos || 0) / tot) * 100) : 0;
        return `<tr><td>${esc(tema)}</td><td>${v.aciertos || 0} / ${tot}</td><td>${pct}%</td></tr>`;
      })
      .join("");
    temasHtml = `
      <div class="soft-box" style="margin-bottom: 14px;">
        <p class="usage-cap">Dominio acumulado por tema</p>
        <table class="usage-table tabular">
          <thead><tr><th>Tema</th><th>Aciertos</th><th>Dominio</th></tr></thead>
          <tbody>${filas}</tbody>
        </table>
      </div>
    `;
  }

  box.innerHTML = `${kpisHtml}${temasHtml}<div class="soft-box"><p class="usage-cap">Historial de quizzes (${quizzes.length})</p><div id="quiz-history-list"></div></div>`;

  const list = $("quiz-history-list");
  if (!list) return;
  if (quizzes.length === 0) {
    list.innerHTML = `<p style="font-size:13px;color:var(--text-muted);margin:0;">Aún no hay sesiones guardadas.</p>`;
    return;
  }

  quizzes.forEach((qz) => {
    const row = document.createElement("div");
    row.className = "quiz-history-row";

    const info = document.createElement("div");
    info.className = "quiz-history-info";
    const fecha = (qz.fecha || "").replace("T", " ").slice(0, 16);
    const estadoTxt =
      qz.respondidas >= qz.total
        ? `Completado · ${qz.aciertos}/${qz.total} aciertos`
        : `En curso · ${qz.respondidas}/${qz.total} respondidas (${qz.aciertos} aciertos)`;
    info.innerHTML = `
      <div class="quiz-history-title">${esc(qz.tema || "PLN")} · ${qz.total} preg. (${esc(qz.dificultad || "intermedio")})</div>
      <div class="quiz-history-sub tabular">${esc(estadoTxt)} · ${esc(fecha)}</div>
    `;

    const actions = document.createElement("div");
    actions.style.display = "flex";
    actions.style.alignItems = "center";
    actions.style.gap = "6px";

    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "pill-btn";
    openBtn.style.padding = "5px 11px";
    openBtn.textContent = qz.respondidas >= qz.total ? "Revisar" : "Continuar";
    openBtn.onclick = () => {
      state.quizRunToken += 1;
      state.quizGenerandoId = null;
      state.quizActual = qz;
      const firstPending = (qz.preguntas || []).findIndex((p) => p.elegida === null || p.elegida === undefined);
      state.quizIdx = firstPending >= 0 ? firstPending : 0;
      renderQuizSession();
      selectTab($("modal-quiz"), "p-qplay");
    };

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "icon-btn";
    delBtn.style.width = "26px";
    delBtn.style.height = "26px";
    delBtn.setAttribute("aria-label", `Eliminar quiz ${qz.tema}`);
    delBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="M18 6 6 18M6 6l12 12"/></svg>`;
    delBtn.onclick = async () => {
      const r = await api(`/api/quiz/${qz.id}`, { method: "DELETE" });
      state.quizzes = r.quizzes || [];
      if (state.quizActual?.id === qz.id) {
        state.quizActual = state.quizzes[0] || null;
        state.quizIdx = 0;
        renderQuizSession();
      }
      renderProgress();
    };

    actions.append(openBtn, delBtn);
    row.append(info, actions);
    list.appendChild(row);
  });
}

/* ==================== HERRAMIENTAS ==================== */

function renderTools() {
  const list = $("tools-list");
  list.replaceChildren();
  state.tools.forEach((t) => {
    const row = document.createElement("label");
    row.className = "tool-row";
    row.innerHTML = `<span><b>${esc(t.nombre)}</b><span>${esc(t.descripcion)}</span></span>`;

    const sw = document.createElement("input");
    sw.type = "checkbox";
    sw.className = "apple-switch";
    sw.checked = t.activa;
    sw.onchange = async () => {
      try {
        const r = await api("/api/tools", {
          method: "POST",
          body: JSON.stringify({ nombre: t.nombre, activa: sw.checked }),
        });
        state.tools = r.tools;
      } catch (e) {
        sw.checked = !sw.checked;
        toast(e.message);
      }
    };
    row.appendChild(sw);
    list.appendChild(row);
  });
}

/* ==================== MÉTRICAS ==================== */

// 1.284 · 12,9 k · 1,3 M
function num(n) {
  const es = (x) => x.toLocaleString("es-CO", { maximumFractionDigits: 1 });
  if (n >= 999950) return `${es(n / 1e6)} M`;
  return n >= 10000 ? `${es(n / 1000)} k` : es(n);
}

const diaLocal = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const tokensDe = (r) => r.entrada + r.salida;
const suma = (lista, f) => lista.reduce((t, r) => t + f(r), 0);
const plural = (n, uno, varios) => `${num(n)} ${n === 1 ? uno : varios}`;

function renderUsage() {
  const chat = state.usoChat;
  $("title-usage").textContent = chat ? "Métricas del chat" : "Métricas";
  document.querySelectorAll(".range-btn").forEach((b) => {
    const on = Number(b.dataset.days) === state.usoDias;
    b.dataset.active = on ? "true" : "false";
    b.setAttribute("aria-pressed", on ? "true" : "false");
    b.hidden = Boolean(chat); // un chat se muestra completo, sin filtro de fechas
  });

  // Días del rango, del más antiguo a hoy
  const dias = Array.from({ length: state.usoDias }, (_, i) => {
    const d = new Date();
    d.setDate(d.getDate() - (state.usoDias - 1 - i));
    return diaLocal(d);
  });
  const uso = state.uso.filter((r) =>
    chat ? r.chat_id === chat : dias.includes(r.fecha.slice(0, 10))
  );

  const entrada = suma(uso, (r) => r.entrada);
  const salida = suma(uso, (r) => r.salida);
  const llamadas = suma(uso, (r) => r.llamadas);
  const errores = suma(uso, (r) => r.errores);
  const media = uso.length ? suma(uso, (r) => r.latencia) / uso.length : 0;
  const tile = (titulo, valor, detalle) =>
    `<div class="usage-tile"><span>${titulo}</span><strong>${valor}</strong><span>${detalle}</span></div>`;
  $("usage-tiles").innerHTML =
    tile("Tokens", num(entrada + salida), `${num(entrada)} entrada · ${num(salida)} salida`) +
    tile("Llamadas a la API", num(llamadas), errores ? plural(errores, "error", "errores") : "Sin errores") +
    tile("Tiempo medio", `${num(media)} s`, plural(uso.length, "consulta", "consultas"));

  if (chat) {
    const ultimas = uso.slice(-30);
    const primera = uso.length - ultimas.length + 1;
    renderUsageChart("Tokens por consulta", ultimas.map((r, i) => ({ nombre: `Consulta ${primera + i}`, tokens: tokensDe(r) })));
  } else {
    const corta = (d) => new Date(`${d}T12:00`).toLocaleDateString("es-CO", { day: "numeric", month: "short" });
    renderUsageChart("Tokens por día", dias.map((d, i) => ({
      nombre: i === dias.length - 1 ? "Hoy" : corta(d),
      tokens: suma(uso.filter((r) => r.fecha.startsWith(d)), tokensDe),
    })));
  }

  const nombres = { chat: "Chat", guia: "Guía", quiz: "Quiz" };
  $("usage-tables").innerHTML = uso.length
    ? usageTable("Modelo", uso, (r) => r.modelo) + (chat ? "" : usageTable("Función", uso, (r) => nombres[r.tipo]))
    : `<p style="margin:0;font-size:13px;color:var(--text-muted);">${
        chat ? "Este chat aún no tiene consultas registradas." : "Sin consultas en este periodo."
      }</p>`;
}

// barras: [{ nombre, tokens }] en orden cronológico
function renderUsageChart(titulo, barras) {
  const max = Math.max(0, ...barras.map((b) => b.tokens));
  $("usage-chart-box").hidden = barras.length < 2 || max === 0;
  $("usage-cap").textContent = titulo;
  if (!barras.length) return;

  const pico = barras.findIndex((b) => b.tokens === max); // solo la barra más alta lleva etiqueta
  $("usage-chart").innerHTML = barras
    .map((b, i) => {
      const texto = `${b.nombre}: ${num(b.tokens)} tokens`;
      const alto = b.tokens ? Math.max(2, Math.round((b.tokens / max) * 84)) : 0;
      return `<div class="usage-col" role="img" aria-label="${texto}" data-tip="${texto}">${
        i === pico ? `<b>${num(max)}</b>` : ""
      }<i style="height:${alto}px"></i></div>`;
    })
    .join("");
  $("usage-axis").innerHTML = `<span>${barras[0].nombre}</span><span>${barras.at(-1).nombre}</span>`;
}

function usageTable(titulo, uso, clave) {
  const grupos = Object.entries(Object.groupBy(uso, clave))
    .map(([nombre, rs]) => ({ nombre, llamadas: suma(rs, (r) => r.llamadas), tokens: suma(rs, tokensDe) }))
    .sort((a, b) => b.tokens - a.tokens);
  const filas = grupos
    .map((g) => `<tr><td>${esc(g.nombre)}</td><td>${num(g.llamadas)}</td><td>${num(g.tokens)}</td></tr>`)
    .join("");
  return `<table class="usage-table"><thead><tr><th>${titulo}</th><th>Llamadas</th><th>Tokens</th></tr></thead><tbody>${filas}</tbody></table>`;
}

async function openUsage(chatId = null) {
  state.usoChat = chatId;
  try {
    state.uso = await api("/api/uso");
  } catch (e) {
    toast(e.message);
    return;
  }
  renderUsage();
  openModal("modal-usage");
}

/* ==================== ACCIONES ==================== */

async function loadState() {
  const data = await api("/api/state");
  state.proveedores = data.proveedores;
  state.cfg.modelo ||= state.proveedores[state.cfg.proveedor].modelo_default;
  state.fuentes = data.fuentes;
  state.chats = data.chats;
  state.progreso = data.progreso;
  state.quizzes = data.quizzes || [];
  state.tools = data.tools;
  if (!state.quizActual && state.quizzes.length > 0) {
    state.quizActual = state.quizzes[0];
    const pending = (state.quizActual.preguntas || []).findIndex((p) => p.elegida === null || p.elegida === undefined);
    state.quizIdx = pending >= 0 ? pending : 0;
  }

  const sel = $("set-provider");
  sel.replaceChildren();
  Object.entries(state.proveedores).forEach(([k, v]) => {
    const o = document.createElement("option");
    o.value = k;
    o.textContent = v.nombre;
    sel.appendChild(o);
  });
  sel.value = state.cfg.proveedor;
  syncModels();
  renderAll();
}

function syncModels() {
  const dl = $("models-list");
  dl.replaceChildren();
  (state.proveedores[state.cfg.proveedor]?.modelos || []).forEach((m) => {
    const o = document.createElement("option");
    o.value = m;
    dl.appendChild(o);
  });
  $("set-model").value = state.cfg.modelo;
  $("set-key").value = state.cfg.key;
}

async function toggleSources(nombresActivos) {
  const r = await api("/api/sources", {
    method: "POST",
    body: JSON.stringify({ action: "toggle", activas: nombresActivos }),
  });
  state.fuentes = r.fuentes;
  renderAll();
}

async function uploadFiles(files) {
  const list = Array.from(files || []);
  if (!list.length) return;

  const wrap = $("upload-progress-wrap");
  const bar = $("upload-progress-bar");
  const label = $("upload-progress-label");
  const pct = $("upload-progress-pct");
  const anon = $("chk-anon").checked ? "true" : "false";

  wrap.hidden = false;
  bar.value = 0;
  pct.textContent = "0%";

  let okCount = 0;
  let duplicados = 0;
  try {
    for (let i = 0; i < list.length; i++) {
      const file = list[i];
      const basePct = Math.round((i / list.length) * 100);
      const midPct = Math.round(((i + 0.45) / list.length) * 100);
      bar.value = Math.max(basePct, 5);
      pct.textContent = `${bar.value}%`;
      label.textContent = `Procesando (${i + 1}/${list.length}): ${file.name}`;

      const fd = new FormData();
      fd.append("files", file);
      fd.append("anonimizar", anon);

      // Avanzar visualmente mientras el servidor extrae e indexa el archivo
      const tick = setTimeout(() => {
        if (bar.value < midPct) {
          bar.value = midPct;
          pct.textContent = `${midPct}%`;
        }
      }, 150);

      const r = await api("/api/upload", { method: "POST", body: fd });
      clearTimeout(tick);

      state.fuentes = r.fuentes;
      okCount += 1;
      duplicados += r.reportes.filter((x) => x.estado === "duplicado").length;

      const donePct = Math.round(((i + 1) / list.length) * 100);
      bar.value = donePct;
      pct.textContent = `${donePct}%`;
      renderAll();
    }

    label.textContent = `Completado (${okCount}/${list.length} archivos indexados)`;
    toast(
      `Se indexaron ${okCount} archivo(s)` +
        (duplicados ? `; ${duplicados} ya estaba(n) en otro formato y quedó desactivado` : "")
    );
  } catch (e) {
    label.textContent = `Error: ${e.message}`;
    toast(e.message);
  } finally {
    setTimeout(() => {
      wrap.hidden = true;
      bar.value = 0;
      pct.textContent = "0%";
    }, 1800);
  }
}

function newChat() {
  state.chatId = nuevoId();
  $("sidebar").dataset.open = "false";
  renderChats();
  renderChat();
  $("chat-input").focus();
}

async function openChat(id) {
  if (!state.mensajes[id]) {
    try {
      state.mensajes[id] = (await api(`/api/chats/${id}`)).mensajes;
    } catch (e) {
      toast(e.message);
      return;
    }
  }
  state.chatId = id;
  $("sidebar").dataset.open = "false";
  renderChats();
  renderChat();
}

async function deleteChat(id) {
  try {
    const r = await api(`/api/chats/${id}`, { method: "DELETE" });
    state.chats = r.chats;
  } catch (e) {
    toast(e.message);
    return;
  }
  delete state.mensajes[id];
  if (id === state.chatId) newChat();
  else renderChats();
}

async function sendChat(pregunta) {
  const id = state.chatId; // la respuesta vuelve a este chat aunque se abra otro
  state.enviando = id;
  const mensajes = (state.mensajes[id] ||= []);
  mensajes.push({ role: "user", content: pregunta.trim() });
  if (!state.chats.some((c) => c.id === id)) {
    state.chats.unshift({ id, titulo: pregunta.trim().slice(0, 60) });
  }
  renderChats();
  renderChat();

  try {
    const r = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        chat_id: id,
        pregunta: pregunta.trim(),
        proveedor: state.cfg.proveedor,
        modelo: state.cfg.modelo,
        api_key: state.cfg.key || null,
      }),
    });
    state.mensajes[id] = r.mensajes;
    state.chats = r.chats;
    // Si el agente creó un quiz, queda listo para abrirlo (sin interrumpir otro que se esté generando)
    const nuevo = r.quizzes[0];
    const creado = nuevo && !state.quizzes.some((q) => q.id === nuevo.id);
    state.quizzes = r.quizzes;
    if (creado && !state.quizGenerandoId) {
      state.quizActual = nuevo;
      state.quizIdx = 0;
      renderQuizSession();
    }
  } catch (e) {
    mensajes.push({ role: "assistant", content: `Error: ${e.message}` });
  } finally {
    state.enviando = null;
    renderAll();
  }
}

const esperar = (ms) => new Promise((res) => setTimeout(res, ms));

function renderQuizSession() {
  const qz = state.quizActual;
  const toolbar = $("quiz-toolbar");
  const nav = $("quiz-nav-steps");
  const scorePill = $("quiz-score-pill");
  const stem = $("quiz-stem");
  const box = $("quiz-options");
  const result = $("quiz-result");

  if (!qz || !Array.isArray(qz.preguntas) || qz.preguntas.length === 0) {
    if (toolbar) toolbar.hidden = true;
    if (box) box.hidden = true;
    if (result) result.innerHTML = "";
    if (stem) {
      stem.innerHTML = `<p style="color: var(--text-muted);">Elige la cantidad de preguntas y pulsa <strong>Generar quiz</strong> para iniciar o retoma un quiz desde <strong>Progreso y registro</strong>.</p>`;
    }
    return;
  }

  const cargadas = qz.preguntas.length;
  const meta = Math.max(qz.total_esperado || cargadas, cargadas);
  const enCola = state.quizGenerandoId === qz.id && cargadas < meta;

  if (state.quizIdx < 0 || state.quizIdx >= cargadas) state.quizIdx = 0;
  const item = qz.preguntas[state.quizIdx];

  toolbar.hidden = false;
  scorePill.textContent = enCola
    ? `${qz.aciertos || 0}/${qz.respondidas || 0} aciertos · preparando ${cargadas}/${meta}…`
    : `${qz.aciertos || 0} / ${qz.respondidas || 0} aciertos (${cargadas} preg.)`;
  $("btn-quiz-prev").disabled = state.quizIdx === 0;
  $("btn-quiz-next").disabled = state.quizIdx >= cargadas - 1;

  nav.replaceChildren();
  for (let i = 0; i < meta; i++) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "quiz-step-btn";
    b.textContent = String(i + 1);
    if (i < cargadas) {
      const p = qz.preguntas[i];
      b.dataset.current = i === state.quizIdx ? "true" : "false";
      if (p.elegida !== null && p.elegida !== undefined) {
        b.dataset.status = p.acerto ? "correct" : "wrong";
      }
      b.setAttribute("aria-label", `Pregunta ${i + 1}`);
      b.onclick = () => {
        state.quizIdx = i;
        renderQuizSession();
      };
    } else {
      b.disabled = true;
      b.dataset.status = "pending";
      b.setAttribute("aria-label", `Pregunta ${i + 1} en preparación`);
    }
    nav.appendChild(b);
  }

  renderMd(
    stem,
    `**Pregunta ${state.quizIdx + 1} de ${meta} · ${item.tema || qz.tema || "PLN"}**\n\n${item.pregunta}`
  );

  const respondida = item.elegida !== null && item.elegida !== undefined;
  box.replaceChildren();
  box.hidden = false;
  (item.opciones || []).forEach((texto, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "quiz-option-btn";
    renderMd(btn, texto);
    if (respondida) {
      btn.disabled = true;
      if (idx === item.indice_correcta) btn.dataset.state = "correct";
      else if (idx === item.elegida && !item.acerto) btn.dataset.state = "wrong";
    } else {
      btn.onclick = () => answerQuiz(idx);
    }
    box.appendChild(btn);
  });

  if (respondida) {
    const titulo = item.acerto
      ? "**¡Correcto!**"
      : `**Incorrecto.** La opción correcta era **${item.opciones[item.indice_correcta]}**.`;
    const resumenFinal =
      qz.respondidas >= meta && !enCola
        ? `\n\n---\n**Quiz completado:** Obtuviste **${qz.aciertos} de ${cargadas}** aciertos (\`${Math.round((qz.aciertos / cargadas) * 100)}%\`).`
        : "";
    renderMd(result, `${titulo}\n\n${item.explicacion || ""}${resumenFinal}`);
  } else {
    result.innerHTML = "";
  }
}

async function generateQuiz() {
  const totalMeta = Number($("quiz-count")?.value || 5);
  const tema = $("quiz-topic").value.trim();
  const dificultad = $("quiz-diff").value;
  const runToken = ++state.quizRunToken;

  $("quiz-toolbar").hidden = true;
  $("quiz-stem").innerHTML = `<p class="shimmer">Generando pregunta 1 de ${totalMeta}…</p>`;
  $("quiz-options").hidden = true;
  $("quiz-result").innerHTML = "";
  $("btn-gen-quiz").disabled = true;

  let quizSesion = null;
  try {
    // 1. Generar de inmediato la Pregunta 1 para que el usuario pueda empezar a responder sin esperar las demás
    const r1 = await api("/api/quiz", {
      method: "POST",
      body: JSON.stringify({
        tema,
        dificultad,
        cantidad: 1,
        total_esperado: totalMeta,
        proveedor: state.cfg.proveedor,
        modelo: state.cfg.modelo,
        api_key: state.cfg.key || null,
      }),
    });
    if (runToken !== state.quizRunToken) return;

    quizSesion = r1.quiz || r1;
    state.quizActual = quizSesion;
    state.quizzes = r1.quizzes || state.quizzes;
    state.quizIdx = 0;
    state.quizGenerandoId = totalMeta > 1 ? quizSesion.id : null;
    $("btn-gen-quiz").disabled = false;
    renderQuizSession();
    renderProgress();
  } catch (e) {
    $("quiz-stem").innerHTML = `<p style="color:var(--destructive);">${esc(e.message)}</p>`;
    $("btn-gen-quiz").disabled = false;
    return;
  }

  // 2. Generar las preguntas restantes (2..totalMeta) en segundo plano con pausa entre cada una
  for (let num = 2; num <= totalMeta; num++) {
    await esperar(2200);
    if (runToken !== state.quizRunToken) return;

    let exito = false;
    for (let intento = 0; intento < 2 && !exito; intento++) {
      if (intento > 0) await esperar(2500);
      if (runToken !== state.quizRunToken) return;
      try {
        const rn = await api("/api/quiz", {
          method: "POST",
          body: JSON.stringify({
            tema,
            dificultad,
            cantidad: 1,
            quiz_id: quizSesion.id,
            total_esperado: totalMeta,
            proveedor: state.cfg.proveedor,
            modelo: state.cfg.modelo,
            api_key: state.cfg.key || null,
          }),
        });
        if (runToken !== state.quizRunToken) return;
        const actualizado = rn.quiz || rn;
        state.quizzes = rn.quizzes || state.quizzes;
        // Conservar selección local si el usuario estaba en otra pregunta del mismo quiz
        if (state.quizActual?.id === quizSesion.id) {
          state.quizActual = actualizado;
        }
        quizSesion = actualizado;
        exito = true;
        renderQuizSession();
        renderProgress();
      } catch {
        // Si falla el primer intento por saturación 503/429, el bucle reintenta tras 2.5s
      }
    }
  }

  if (runToken === state.quizRunToken) {
    state.quizGenerandoId = null;
    if (state.quizActual?.id === quizSesion.id) {
      state.quizActual.total_esperado = state.quizActual.preguntas.length;
    }
    renderQuizSession();
    renderProgress();
  }
}

async function answerQuiz(idxElegido) {
  const qz = state.quizActual;
  if (!qz || !qz.preguntas) return;
  const item = qz.preguntas[state.quizIdx];
  if (!item || (item.elegida !== null && item.elegida !== undefined)) return;

  const acerto = idxElegido === item.indice_correcta;
  item.elegida = idxElegido;
  item.acerto = acerto;
  qz.respondidas = qz.preguntas.filter((p) => p.elegida !== null && p.elegida !== undefined).length;
  qz.aciertos = qz.preguntas.filter((p) => p.acerto === true).length;

  renderQuizSession();

  const r = await api("/api/quiz/answer", {
    method: "POST",
    body: JSON.stringify({
      tema: item.tema || qz.tema || "PLN",
      acerto,
      quiz_id: qz.id,
      pregunta_idx: state.quizIdx,
      elegida: idxElegido,
    }),
  });
  state.progreso = r.progreso;
  if (r.quiz) state.quizActual = r.quiz;
  if (r.quizzes) state.quizzes = r.quizzes;
  renderQuizSession();
  renderProgress();
}

/* ==================== EVENTOS ==================== */

document.addEventListener("DOMContentLoaded", () => {
  applyTheme();
  initUI();

  $("open-sources-btn").onclick = () => openModal("dialog-sources");
  $("top-sources-pill").onclick = () => openModal("dialog-sources");
  $("hero-open-sources").onclick = () => openModal("dialog-sources");
  $("btn-attach").onclick = () => openModal("dialog-sources");
  $("open-guide-btn").onclick = () => openModal("modal-guide");
  $("hero-open-guide").onclick = () => openModal("modal-guide");
  $("open-quiz-btn").onclick = () => openModal("modal-quiz", "p-qplay");
  $("hero-open-quiz").onclick = () => openModal("modal-quiz", "p-qplay");
  $("open-settings-btn").onclick = () => openModal("modal-settings");
  $("top-model-pill").onclick = () => openModal("modal-settings");

  $("btn-mobile-menu").onclick = () => {
    const sb = $("sidebar");
    sb.dataset.open = sb.dataset.open === "true" ? "false" : "true";
  };

  $("btn-new-chat").onclick = newChat;
  $("open-tools-btn").onclick = () => openModal("modal-tools");
  $("open-usage-btn").onclick = () => openUsage();
  $("chat-usage-btn").onclick = () => openUsage(state.chatId);
  document.querySelectorAll(".range-btn").forEach((b) => {
    b.onclick = () => { state.usoDias = Number(b.dataset.days); renderUsage(); };
  });

  const inp = $("chat-input");
  inp.oninput = () => { inp.style.height = "auto"; inp.style.height = `${Math.min(inp.scrollHeight, 120)}px`; };
  inp.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("chat-form").requestSubmit(); } };
  $("chat-form").onsubmit = (e) => {
    e.preventDefault();
    const v = inp.value;
    if (!v.trim() || state.enviando) return;
    inp.value = "";
    inp.style.height = "auto";
    sendChat(v);
  };

  $("file-input").onchange = (e) => { uploadFiles(e.target.files); e.target.value = ""; };
  const dz = $("dropzone");
  dz.ondragover = (e) => { e.preventDefault(); dz.dataset.drag = "true"; };
  dz.ondragleave = () => { dz.dataset.drag = "false"; };
  dz.ondrop = (e) => { e.preventDefault(); dz.dataset.drag = "false"; uploadFiles(e.dataTransfer.files); };

  $("filter-sources-input").oninput = (e) => { state.filtro = e.target.value; renderSources(); };
  $("btn-all-on").onclick = () => toggleSources(state.fuentes.map((f) => f.nombre));
  $("btn-all-off").onclick = () => toggleSources([]);

  $("btn-add-note").onclick = async () => {
    const texto = $("note-body").value.trim();
    if (texto.length < 20) { toast("Mínimo 20 caracteres"); return; }
    const r = await api("/api/sources", {
      method: "POST",
      body: JSON.stringify({ action: "note", titulo: $("note-title").value, texto }),
    });
    $("note-title").value = "";
    $("note-body").value = "";
    state.fuentes = r.fuentes;
    renderAll();
    toast("Nota agregada");
  };

  document.querySelectorAll(".guide-btn").forEach((b) => {
    b.onclick = async () => {
      $("guide-box").innerHTML = `<p class="shimmer">Sintetizando documentos…</p>`;
      try {
        const r = await api("/api/guide", {
          method: "POST",
          body: JSON.stringify({
            tipo: b.dataset.type,
            proveedor: state.cfg.proveedor,
            modelo: state.cfg.modelo,
            api_key: state.cfg.key || null,
          }),
        });
        renderMd($("guide-box"), r.respuesta);
      } catch (e) {
        $("guide-box").textContent = e.message;
      }
    };
  });

  $("btn-gen-quiz").onclick = generateQuiz;
  $("btn-quiz-prev").onclick = () => {
    if (state.quizActual && state.quizIdx > 0) {
      state.quizIdx -= 1;
      renderQuizSession();
    }
  };
  $("btn-quiz-next").onclick = () => {
    if (state.quizActual && state.quizIdx < (state.quizActual.preguntas?.length || 1) - 1) {
      state.quizIdx += 1;
      renderQuizSession();
    }
  };

  $("set-provider").onchange = (e) => {
    state.cfg.proveedor = e.target.value;
    state.cfg.modelo = state.proveedores[state.cfg.proveedor].modelo_default;
    localStorage.setItem("mpln_provider", state.cfg.proveedor);
    localStorage.setItem("mpln_model", state.cfg.modelo);
    syncModels();
    renderAll();
  };
  $("set-model").onchange = (e) => {
    state.cfg.modelo = e.target.value.trim() || state.cfg.modelo;
    localStorage.setItem("mpln_model", state.cfg.modelo);
    renderAll();
  };
  $("set-key").oninput = (e) => {
    state.cfg.key = e.target.value.trim();
    sessionStorage.setItem("mpln_api_key", state.cfg.key);
  };
  $("chk-dark").onchange = (e) => {
    state.cfg.theme = e.target.checked ? "dark" : "light";
    localStorage.setItem("mpln_theme", state.cfg.theme);
    applyTheme();
  };

  loadState().catch((e) => toast(e.message));
});
