/* ==========================================================================
   MentorPLN — Cliente Simple (~210 líneas) conectado a la API minimalista
   ========================================================================== */

const state = {
  proveedores: {},
  fuentes: [],
  chat: [],
  progreso: {},
  enviando: false,
  filtro: "",
  quizActual: null,
  cfg: {
    proveedor: localStorage.getItem("mpln_provider") || "gemini",
    modelo: localStorage.getItem("mpln_model") || "gemini-4-hydrogen",
    key: sessionStorage.getItem("mpln_api_key") || "",
    theme: localStorage.getItem("mpln_theme") || "light",
    accent: localStorage.getItem("mpln_accent") || "blue",
  },
};

const $ = (id) => document.getElementById(id);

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
    tip.dataset.visible = "true";
    const r = t.getBoundingClientRect();
    tip.style.top = `${Math.min(r.bottom + 6, innerHeight - 30)}px`;
    tip.style.left = `${Math.max(8, r.left)}px`;
  });
  document.addEventListener("pointerdown", () => { tip.dataset.visible = "false"; });
}

/* ==================== RENDER ==================== */

function applyTheme() {
  document.documentElement.dataset.theme = state.cfg.theme;
  document.documentElement.dataset.accent = state.cfg.accent;
  $("chk-dark").checked = state.cfg.theme === "dark";
}

function renderAll() {
  const activas = state.fuentes.filter((f) => f.activa).length;
  const total = state.fuentes.length;
  const provName = state.proveedores[state.cfg.proveedor]?.nombre || state.cfg.proveedor;

  $("sidebar-src-badge").textContent = `${activas}/${total}`;
  $("top-sources-pill").textContent = `${activas} fuentes activas`;
  $("top-sources-pill").dataset.active = activas > 0 ? "true" : "false";
  $("sidebar-provider-badge").textContent = provName.split(" ")[0];
  $("top-model-pill").textContent = `${provName} · ${state.cfg.modelo}`;

  $("hero-status-line").textContent =
    total === 0
      ? "Sube tus documentos desde Fuentes para empezar."
      : `Trabajando con ${activas} fuentes activas de ${total} cargadas.`;

  renderChat();
  renderSources();
  renderProgress();
}

function renderChat() {
  const empty = state.chat.length === 0 && !state.enviando;
  $("empty-hero").hidden = !empty;
  $("messages-stream").hidden = empty;
  if (empty) return;

  const stream = $("messages-stream");
  stream.replaceChildren();
  state.chat.forEach((m) => {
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
        b.textContent = `Ver razonamiento · ${m.pasos || 1} pasos · ${m.latencia || 0}s`;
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

  if (state.enviando) {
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
  const entries = Object.entries(state.progreso || {});
  if (entries.length === 0) {
    $("progress-box").innerHTML = `<p style="color:var(--text-muted);">Responde preguntas del Quiz para ver tus aciertos y temas a reforzar.</p>`;
    return;
  }
  const lineas = entries.map(([tema, v]) => {
    const tot = v.aciertos + v.fallos;
    const pct = tot ? Math.round((v.aciertos / tot) * 100) : 0;
    return `• **${tema}** — ${v.aciertos} aciertos / ${v.fallos} fallos (\`${pct}%\`)`;
  });
  renderMd($("progress-box"), `### Tu desempeño por tema\n\n${lineas.join("\n")}`);
}

/* ==================== ACCIONES ==================== */

async function loadState() {
  const data = await api("/api/state");
  state.proveedores = data.proveedores;
  state.fuentes = data.fuentes;
  state.chat = data.chat;
  state.progreso = data.progreso;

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

      const donePct = Math.round(((i + 1) / list.length) * 100);
      bar.value = donePct;
      pct.textContent = `${donePct}%`;
      renderAll();
    }

    label.textContent = `Completado (${okCount}/${list.length} archivos indexados)`;
    toast(`Se indexaron ${okCount} archivo(s)`);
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

async function sendChat(pregunta) {
  if (state.enviando || !pregunta.trim()) return;
  state.enviando = true;
  state.chat.push({ role: "user", content: pregunta.trim() });
  renderChat();

  try {
    const r = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        pregunta: pregunta.trim(),
        proveedor: state.cfg.proveedor,
        modelo: state.cfg.modelo,
        api_key: state.cfg.key || null,
      }),
    });
    state.chat = r.chat;
  } catch (e) {
    state.chat.push({ role: "assistant", content: `Error: ${e.message}` });
  } finally {
    state.enviando = false;
    renderAll();
  }
}

async function generateQuiz() {
  $("quiz-stem").innerHTML = `<p class="shimmer">Generando pregunta con 4 opciones…</p>`;
  $("quiz-options").hidden = true;
  $("quiz-result").innerHTML = "";

  try {
    const q = await api("/api/quiz", {
      method: "POST",
      body: JSON.stringify({
        tema: $("quiz-topic").value.trim(),
        dificultad: $("quiz-diff").value,
        proveedor: state.cfg.proveedor,
        modelo: state.cfg.modelo,
        api_key: state.cfg.key || null,
      }),
    });
    state.quizActual = q;
    renderMd($("quiz-stem"), `**${q.tema || "PLN"}**\n\n${q.pregunta}`);

    const box = $("quiz-options");
    box.replaceChildren();
    box.hidden = false;
    (q.opciones || []).forEach((texto, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quiz-option-btn";
      btn.textContent = texto;
      btn.onclick = () => answerQuiz(idx, btn);
      box.appendChild(btn);
    });
  } catch (e) {
    $("quiz-stem").innerHTML = `<p style="color:var(--destructive);">${esc(e.message)}</p>`;
  }
}

async function answerQuiz(idxElegido, btnElegido) {
  const q = state.quizActual;
  if (!q) return;
  const acerto = idxElegido === q.indice_correcta;

  Array.from($("quiz-options").children).forEach((b, i) => {
    b.disabled = true;
    if (i === q.indice_correcta) b.dataset.state = "correct";
    else if (b === btnElegido && !acerto) b.dataset.state = "wrong";
  });

  const titulo = acerto ? "**¡Correcto!**" : `**Incorrecto.** La opción correcta era **${q.opciones[q.indice_correcta]}**.`;
  renderMd($("quiz-result"), `${titulo}\n\n${q.explicacion || ""}`);

  const r = await api("/api/quiz/answer", {
    method: "POST",
    body: JSON.stringify({ tema: q.tema || "PLN", acerto }),
  });
  state.progreso = r.progreso;
  renderProgress();
}

/* ==================== EVENTOS ==================== */

document.addEventListener("DOMContentLoaded", () => {
  applyTheme();
  initUI();

  $("open-sources-btn").onclick = () => openModal("dialog-sources", "p-files");
  $("top-sources-pill").onclick = () => openModal("dialog-sources", "p-files");
  $("hero-open-sources").onclick = () => openModal("dialog-sources", "p-files");
  $("btn-attach").onclick = () => openModal("dialog-sources", "p-files");
  $("hero-open-guide").onclick = () => openModal("dialog-sources", "p-guide");
  $("open-quiz-btn").onclick = () => openModal("modal-quiz", "p-qplay");
  $("hero-open-quiz").onclick = () => openModal("modal-quiz", "p-qplay");
  $("open-settings-btn").onclick = () => openModal("modal-settings");
  $("top-model-pill").onclick = () => openModal("modal-settings");

  $("btn-mobile-menu").onclick = () => {
    const sb = $("sidebar");
    sb.dataset.open = sb.dataset.open === "true" ? "false" : "true";
  };

  $("btn-clear-chat").onclick = async () => {
    const r = await api("/api/sources", { method: "POST", body: JSON.stringify({ action: "clear_chat" }) });
    state.chat = r.chat;
    renderAll();
  };

  const inp = $("chat-input");
  inp.oninput = () => { inp.style.height = "auto"; inp.style.height = `${Math.min(inp.scrollHeight, 120)}px`; };
  inp.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("chat-form").requestSubmit(); } };
  $("chat-form").onsubmit = (e) => {
    e.preventDefault();
    const v = inp.value;
    if (!v.trim()) return;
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
  document.querySelectorAll(".accent-btn").forEach((b) => {
    b.onclick = () => {
      state.cfg.accent = b.dataset.accent;
      localStorage.setItem("mpln_accent", state.cfg.accent);
      applyTheme();
    };
  });

  loadState().catch((e) => toast(e.message));
});
