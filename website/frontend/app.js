import { DEFAULT_MODELS, PRESET_PROMPTS } from "./config.js";

const ENDPOINTS_KEY = "causal_slm_demo_endpoints_v4";
const CHATS_KEY = "causal_slm_demo_chats_v1";
const ACTIVE_CHAT_KEY = "causal_slm_demo_active_chat_v1";
const THEME_KEY = "causal_slm_demo_theme_v1";

let models = loadModels();
let chats = loadChats();
let activeChatId = loadActiveChatId();
let mode = "single"; // "single" | "compare"
let activeControllers = [];

const el = {
  shell: document.getElementById("app-shell"),
  stage: document.getElementById("stage"),
  btnToggleSidebar: document.getElementById("btn-toggle-sidebar"),
  btnMobileMenu: document.getElementById("btn-mobile-menu"),
  sidebarBackdrop: document.getElementById("sidebar-backdrop"),
  btnNewChat: document.getElementById("btn-new-chat"),
  btnRailParams: document.getElementById("btn-rail-params"),
  btnOpenServersInline: document.getElementById("btn-open-servers-inline"),
  accParams: document.getElementById("acc-params"),
  chatList: document.getElementById("chat-list"),

  btnSingle: document.getElementById("btn-mode-single"),
  btnCompare: document.getElementById("btn-mode-compare"),
  btnEndpoints: document.getElementById("btn-endpoints"),
  btnTheme: document.getElementById("btn-theme"),
  themeLabel: document.getElementById("theme-label"),
  globalDot: document.getElementById("global-status-dot"),

  modelASelect: document.getElementById("model-a-select"),
  modelBSelect: document.getElementById("model-b-select"),
  vsSep: document.getElementById("vs-sep"),
  modelAMeta: document.getElementById("model-a-meta"),
  modelBMeta: document.getElementById("model-b-meta"),

  maxTokens: document.getElementById("max-tokens"),
  maxTokensVal: document.getElementById("max-tokens-val"),
  temperature: document.getElementById("temperature"),
  temperatureVal: document.getElementById("temperature-val"),
  topK: document.getElementById("top-k"),
  topKVal: document.getElementById("top-k-val"),
  forceLoops: document.getElementById("force-loops"),
  includeHistory: document.getElementById("include-history"),

  presetList: document.getElementById("preset-list"),
  starterChips: document.getElementById("starter-chips"),
  welcomeView: document.getElementById("welcome-view"),
  chatThread: document.getElementById("chat-thread"),
  composerFootnote: document.getElementById("composer-footnote"),

  chipParams: document.getElementById("chip-params"),
  chipParamsText: document.getElementById("chip-params-text"),
  promptInput: document.getElementById("prompt-input"),
  btnGenerate: document.getElementById("btn-generate"),
  btnStop: document.getElementById("btn-stop"),

  modal: document.getElementById("endpoints-modal"),
  endpointRows: document.getElementById("endpoint-rows"),
  btnCloseModal: document.getElementById("btn-close-modal"),
  btnAddModel: document.getElementById("btn-add-model"),
  btnResetEndpoints: document.getElementById("btn-reset-endpoints"),
  btnPingAll: document.getElementById("btn-ping-all"),
  btnSaveEndpoints: document.getElementById("btn-save-endpoints"),
};

// Persistence helpers
function loadModels() {
  try {
    const raw = localStorage.getItem(ENDPOINTS_KEY);
    if (!raw) return structuredClone(DEFAULT_MODELS);
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed) && parsed.length > 0) return parsed;
  } catch {
    // ignore
  }
  return structuredClone(DEFAULT_MODELS);
}

function saveModels(next) {
  models = next;
  try {
    localStorage.setItem(ENDPOINTS_KEY, JSON.stringify(models));
  } catch {
    // ignore
  }
}

function loadChats() {
  try {
    const raw = localStorage.getItem(CHATS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) return parsed;
  } catch {
    // ignore
  }
  return [];
}

function saveChats() {
  try {
    // Keep up to 40 most recent conversations in localStorage
    localStorage.setItem(CHATS_KEY, JSON.stringify(chats.slice(0, 40)));
    if (activeChatId) {
      localStorage.setItem(ACTIVE_CHAT_KEY, activeChatId);
    } else {
      localStorage.removeItem(ACTIVE_CHAT_KEY);
    }
  } catch {
    // ignore quota errors
  }
}

function loadActiveChatId() {
  try {
    const saved = localStorage.getItem(ACTIVE_CHAT_KEY);
    if (saved && chats.some((c) => c.id === saved)) return saved;
  } catch {
    // ignore
  }
  return chats[0]?.id || null;
}

function getActiveChat() {
  return chats.find((c) => c.id === activeChatId) || null;
}

function createChatFromPrompt(prompt) {
  const title = prompt.trim().replace(/\s+/g, " ").slice(0, 44) || "Untitled chat";
  const chat = {
    id: `chat-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    title,
    updatedAt: Date.now(),
    turns: [],
  };
  chats.unshift(chat);
  activeChatId = chat.id;
  saveChats();
  renderChatList();
  return chat;
}

function touchChat(chat) {
  chat.updatedAt = Date.now();
  chats = [chat, ...chats.filter((c) => c.id !== chat.id)];
  saveChats();
  renderChatList();
}

function getModelById(id) {
  return models.find((m) => m.id === id) || models[0];
}

function normalizeUrl(url) {
  return String(url || "").trim().replace(/\/+$/, "");
}

function isDemoEndpoint(model) {
  const u = normalizeUrl(model.baseUrl).toLowerCase();
  return !u || u === "demo" || u === "mock";
}

// Sidebar fold / unfold
function setSidebarOpen(open) {
  el.shell.classList.toggle("sidebar-collapsed", !open);
  el.btnToggleSidebar.setAttribute("aria-expanded", String(open));
  const isMobile = window.matchMedia("(max-width: 860px)").matches;
  el.sidebarBackdrop.classList.toggle("hidden", !(open && isMobile));
}

function isSidebarOpen() {
  return !el.shell.classList.contains("sidebar-collapsed");
}

// Theme
function initTheme() {
  applyTheme(localStorage.getItem(THEME_KEY) || "dark");
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  el.themeLabel.textContent = theme === "dark" ? "Light mode" : "Dark mode";
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // ignore
  }
}

// Selectors & Metadata
function renderModelSelectors() {
  const prevA = el.modelASelect.value || models[0]?.id;
  const prevB = el.modelBSelect.value || models[1]?.id || models[0]?.id;

  el.modelASelect.innerHTML = "";
  el.modelBSelect.innerHTML = "";

  for (const m of models) {
    el.modelASelect.add(new Option(m.name, m.id));
    el.modelBSelect.add(new Option(m.name, m.id));
  }

  el.modelASelect.value = models.some((m) => m.id === prevA) ? prevA : models[0].id;
  el.modelBSelect.value = models.some((m) => m.id === prevB)
    ? prevB
    : (models[1] || models[0]).id;

  syncSelectedMeta();
}

function syncSelectedMeta() {
  const mA = getModelById(el.modelASelect.value);
  const mB = getModelById(el.modelBSelect.value);

  el.modelAMeta.innerHTML = formatMetaHtml(mA);
  el.modelBMeta.innerHTML = formatMetaHtml(mB);

  const anyLive = models.some((m) => !isDemoEndpoint(m));
  el.globalDot.className = `dot ${anyLive ? "ok" : "demo"}`;
  el.promptInput.placeholder =
    mode === "compare"
      ? `Compare ${mA.name} vs ${mB.name}...`
      : `Ask ${mA.name}...`;
  el.composerFootnote.textContent = anyLive
    ? "Conversations auto-save in your browser · Enter to send · Shift+Enter for newline."
    : "Demo mode active — open Servers in the left bar to connect Hugging Face, Modal, or localhost.";
}

function formatMetaHtml(m) {
  if (isDemoEndpoint(m)) {
    return `<strong>${escapeHtml(m.name)}</strong>: Demo preview`;
  }
  return `<strong>${escapeHtml(m.name)}</strong>: <code>${escapeHtml(normalizeUrl(m.baseUrl))}</code>`;
}

function setMode(nextMode) {
  mode = nextMode;
  const isCompare = mode === "compare";
  el.btnSingle.classList.toggle("active", !isCompare);
  el.btnCompare.classList.toggle("active", isCompare);
  el.btnSingle.setAttribute("aria-selected", String(!isCompare));
  el.btnCompare.setAttribute("aria-selected", String(isCompare));

  el.vsSep.classList.toggle("hidden", !isCompare);
  el.modelBSelect.classList.toggle("hidden", !isCompare);
  el.modelBMeta.classList.toggle("hidden", !isCompare);
  syncSelectedMeta();
  updateThreadWidth();
}

function updateThreadWidth() {
  const chat = getActiveChat();
  const hasCompareTurn = chat?.turns?.some((t) => t.responses.length > 1) || false;
  el.chatThread.classList.toggle("wide", mode === "compare" || hasCompareTurn);
}

function updateParamChip() {
  const loops = el.forceLoops.value ? `k=${el.forceLoops.value}` : "Auto loops";
  const hist = el.includeHistory.checked ? " · Context on" : "";
  el.chipParamsText.textContent = `${el.maxTokens.value} tok · T=${Number(el.temperature.value).toFixed(2)} · ${loops}${hist}`;
}

function autoResizePrompt() {
  el.promptInput.style.height = "auto";
  el.promptInput.style.height = `${Math.min(el.promptInput.scrollHeight, 180)}px`;
}

function scrollStageToBottom() {
  el.stage.scrollTop = el.stage.scrollHeight;
}

// Render Sidebar Recent Chats
function renderChatList() {
  el.chatList.innerHTML = "";
  if (!chats.length) {
    el.chatList.innerHTML = `<div class="chat-empty">No saved chats yet</div>`;
    return;
  }

  for (const chat of chats) {
    const item = document.createElement("div");
    item.className = `chat-item${chat.id === activeChatId ? " active" : ""}`;

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "chat-select-btn";
    selectBtn.textContent = chat.title;
    selectBtn.title = chat.title;
    selectBtn.addEventListener("click", () => {
      stopAll();
      activeChatId = chat.id;
      saveChats();
      renderChatList();
      renderActiveChat();
      if (window.matchMedia("(max-width: 860px)").matches) setSidebarOpen(false);
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "chat-del-btn";
    delBtn.title = "Delete chat";
    delBtn.textContent = "×";
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      stopAll();
      chats = chats.filter((c) => c.id !== chat.id);
      if (activeChatId === chat.id) {
        activeChatId = chats[0]?.id || null;
      }
      saveChats();
      renderChatList();
      renderActiveChat();
    });

    item.appendChild(selectBtn);
    item.appendChild(delBtn);
    el.chatList.appendChild(item);
  }
}

// Render Conversation Thread
function renderActiveChat() {
  const chat = getActiveChat();
  if (!chat || !chat.turns.length) {
    el.welcomeView.classList.remove("hidden");
    el.chatThread.classList.add("hidden");
    el.chatThread.innerHTML = "";
    return;
  }

  el.welcomeView.classList.add("hidden");
  el.chatThread.classList.remove("hidden");
  el.chatThread.innerHTML = "";
  updateThreadWidth();

  for (const turn of chat.turns) {
    el.chatThread.appendChild(buildTurnElement(turn));
  }
  scrollStageToBottom();
}

function buildTurnElement(turn) {
  const wrapper = document.createElement("div");
  wrapper.className = "turn";
  wrapper.dataset.turnId = turn.id;

  const userTurn = document.createElement("div");
  userTurn.className = "user-turn";
  const bubble = document.createElement("div");
  bubble.className = "user-bubble";
  bubble.textContent = turn.prompt;
  userTurn.appendChild(bubble);
  wrapper.appendChild(userTurn);

  const grid = document.createElement("div");
  grid.className = `outputs-grid ${turn.responses.length > 1 ? "compare" : "single"}`;

  turn.responses.forEach((resp, idx) => {
    const card = buildResponseCardElement(resp, idx);
    grid.appendChild(card);
  });

  wrapper.appendChild(grid);
  return wrapper;
}

function buildResponseCardElement(resp, idx) {
  const card = document.createElement("article");
  card.className = "response-card";
  card.dataset.respId = resp.id;

  const head = document.createElement("header");
  head.className = "response-head";
  head.innerHTML = `
    <div class="response-head-left">
      <span class="spark ${idx === 1 ? "secondary" : ""}" aria-hidden="true">✦</span>
      <strong>${escapeHtml(resp.modelName)}</strong>
      <span class="provider-tag">${escapeHtml(resp.providerLabel)}</span>
    </div>
    <span class="status-text ${escapeAttr(resp.statusState || "")}">${escapeHtml(resp.statusText || "")}</span>
  `;

  const body = document.createElement("div");
  body.className = "response-body";
  if (resp.error) {
    body.innerHTML = `<div class="error-box">${escapeHtml(resp.error)}</div>`;
  } else {
    body.textContent = resp.text || "";
  }

  const foot = document.createElement("footer");
  foot.className = "response-foot";

  const telemetry = document.createElement("div");
  telemetry.className = "telemetry-inline";
  telemetry.innerHTML = formatTelemetryHtml(resp.stats);

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "copy-btn";
  copyBtn.textContent = "Copy";
  copyBtn.addEventListener("click", async () => {
    const full = resp.text || "";
    if (!full) return;
    try {
      await navigator.clipboard.writeText(full);
      copyBtn.textContent = "Copied";
      setTimeout(() => {
        copyBtn.textContent = "Copy";
      }, 1200);
    } catch {
      // ignore
    }
  });

  foot.appendChild(telemetry);
  foot.appendChild(copyBtn);

  card.appendChild(head);
  card.appendChild(body);
  card.appendChild(foot);
  return card;
}

function getCardDomHandles(respId) {
  const card = el.chatThread.querySelector(`[data-resp-id="${respId}"]`);
  if (!card) return null;
  return {
    status: card.querySelector(".status-text"),
    body: card.querySelector(".response-body"),
    telemetry: card.querySelector(".telemetry-inline"),
  };
}

function formatTelemetryHtml(stats) {
  if (!stats) return "";
  const parts = [];
  if (stats.tokens != null) parts.push(`<span><strong>${stats.tokens}</strong> tok</span>`);
  if (stats.tokPerSec != null) parts.push(`<span><strong>${stats.tokPerSec.toFixed(1)}</strong> tok/s</span>`);
  if (stats.elapsedSec != null) parts.push(`<span><strong>${stats.elapsedSec.toFixed(2)}s</strong></span>`);
  if (stats.telemetry?.avg_loops != null) {
    parts.push(`<span>loops <strong>${Number(stats.telemetry.avg_loops).toFixed(2)}</strong></span>`);
  }
  if (stats.telemetry?.compression_ratio != null) {
    parts.push(`<span>comp <strong>${Number(stats.telemetry.compression_ratio).toFixed(2)}x</strong></span>`);
  }
  return parts.join("");
}

function renderPresets() {
  el.presetList.innerHTML = "";
  el.starterChips.innerHTML = "";

  for (const p of PRESET_PROMPTS) {
    const sideBtn = document.createElement("button");
    sideBtn.type = "button";
    sideBtn.className = "preset-btn";
    sideBtn.innerHTML = `<span>${escapeHtml(p.name)}</span><span class="preset-tag">${escapeHtml(p.tag)}</span>`;
    sideBtn.addEventListener("click", () => {
      el.promptInput.value = p.prompt;
      autoResizePrompt();
      el.promptInput.focus();
      if (window.matchMedia("(max-width: 860px)").matches) setSidebarOpen(false);
    });
    el.presetList.appendChild(sideBtn);

    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "starter-chip";
    chip.textContent = p.name;
    chip.addEventListener("click", () => {
      el.promptInput.value = p.prompt;
      autoResizePrompt();
      runTurn();
    });
    el.starterChips.appendChild(chip);
  }
}

function startNewChat() {
  stopAll();
  activeChatId = null;
  saveChats();
  renderChatList();
  renderActiveChat();
  el.promptInput.value = "";
  autoResizePrompt();
  el.promptInput.focus();
}

function setRunningUI(running) {
  el.btnGenerate.classList.toggle("hidden", running);
  el.btnStop.classList.toggle("hidden", !running);
}

function buildContextPrompt(chat, currentPrompt) {
  if (!el.includeHistory.checked || !chat || !chat.turns.length) {
    return currentPrompt;
  }
  const chunks = [];
  for (const t of chat.turns) {
    const reply = t.responses[0]?.text || "";
    chunks.push(`${t.prompt}${reply}`);
  }
  chunks.push(currentPrompt);
  return chunks.join("\n\n");
}

// Generation
async function runTurn() {
  const prompt = el.promptInput.value;
  if (!prompt.trim()) {
    el.promptInput.focus();
    return;
  }

  stopAll();

  let chat = getActiveChat();
  if (!chat) {
    chat = createChatFromPrompt(prompt);
  }

  const effectivePrompt = buildContextPrompt(chat, prompt);

  // Clear input right away like Gemini
  el.promptInput.value = "";
  autoResizePrompt();

  const selectedModels = [getModelById(el.modelASelect.value)];
  if (mode === "compare") {
    selectedModels.push(getModelById(el.modelBSelect.value));
  }

  const turnId = `turn-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  const turn = {
    id: turnId,
    prompt,
    createdAt: Date.now(),
    responses: selectedModels.map((m, idx) => ({
      id: `${turnId}-r${idx}`,
      modelId: m.id,
      modelName: m.name,
      providerLabel: isDemoEndpoint(m) ? "Demo" : m.provider,
      text: "",
      error: null,
      statusText: "Starting...",
      statusState: "streaming",
      stats: null,
    })),
  };

  chat.turns.push(turn);
  touchChat(chat);

  el.welcomeView.classList.add("hidden");
  el.chatThread.classList.remove("hidden");
  updateThreadWidth();
  el.chatThread.appendChild(buildTurnElement(turn));
  scrollStageToBottom();

  setRunningUI(true);

  const params = {
    prompt: effectivePrompt,
    max_new_tokens: Number(el.maxTokens.value),
    temperature: Number(el.temperature.value),
    top_k: Number(el.topK.value),
    force_loops: el.forceLoops.value ? Number(el.forceLoops.value) : null,
  };

  const tasks = selectedModels.map((model, idx) =>
    streamIntoResponse(turn.responses[idx], model, params)
  );

  try {
    await Promise.allSettled(tasks);
  } finally {
    activeControllers = [];
    setRunningUI(false);
    saveChats();
  }
}

function stopAll() {
  for (const ctrl of activeControllers) ctrl.abort();
  activeControllers = [];
  setRunningUI(false);
}

function updateResponseView(resp) {
  const handles = getCardDomHandles(resp.id);
  if (!handles) return;
  handles.status.textContent = resp.statusText || "";
  handles.status.className = `status-text ${resp.statusState || ""}`;
  if (resp.error) {
    handles.body.innerHTML = `<div class="error-box">${escapeHtml(resp.error)}</div>`;
  } else {
    handles.body.textContent = resp.text || "";
  }
  handles.telemetry.innerHTML = formatTelemetryHtml(resp.stats);
  scrollStageToBottom();
}

async function streamIntoResponse(resp, model, params) {
  const controller = new AbortController();
  activeControllers.push(controller);

  if (isDemoEndpoint(model)) {
    await runSimulatedDemo(resp, model, params, controller.signal);
    return;
  }

  const baseUrl = normalizeUrl(model.baseUrl);
  const payload = {
    model: model.modelKey || model.id,
    prompt: params.prompt,
    max_new_tokens: params.max_new_tokens,
    temperature: params.temperature,
    top_k: params.top_k,
    force_loops: model.supportsLoops ? params.force_loops : null,
  };

  const startedAt = performance.now();
  let tokenCount = 0;
  let lastTelemetry = null;

  resp.statusText = "Waking server...";
  resp.statusState = "streaming";
  updateResponseView(resp);

  try {
    const res = await fetch(`${baseUrl}/generate/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (res.status === 404) {
      await runNonStreamingFallback(resp, baseUrl, payload, startedAt, controller.signal);
      return;
    }

    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`);
    }

    const contentType = res.headers.get("content-type") || "";
    if (!contentType.includes("text/event-stream") || !res.body) {
      const data = await res.json();
      const elapsedSec = data.elapsed_sec ?? (performance.now() - startedAt) / 1000;
      resp.text = data.generated_text || "";
      resp.stats = {
        tokens: data.tokens_generated ?? 0,
        elapsedSec,
        tokPerSec: data.tok_per_sec ?? (data.tokens_generated || 0) / Math.max(elapsedSec, 0.001),
        telemetry: data.telemetry || null,
      };
      resp.statusText = "";
      resp.statusState = "ok";
      updateResponseView(resp);
      return;
    }

    resp.statusText = "Generating...";
    resp.statusState = "streaming";
    updateResponseView(resp);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const parsed = parseSseFrame(frame);
        if (!parsed) continue;
        if (parsed.event === "error") {
          throw new Error(parsed.data?.error || "Server streaming error");
        }
        if (parsed.event === "token") {
          resp.text += parsed.data?.token ?? "";
          tokenCount = parsed.data?.step ?? tokenCount + 1;
          if (parsed.data?.telemetry) lastTelemetry = parsed.data.telemetry;
          const elapsedSec = (performance.now() - startedAt) / 1000;
          resp.stats = {
            tokens: tokenCount,
            elapsedSec,
            tokPerSec: tokenCount / Math.max(elapsedSec, 0.001),
            telemetry: lastTelemetry,
          };
          updateResponseView(resp);
        } else if (parsed.event === "done") {
          const elapsedSec = parsed.data?.elapsed_sec ?? (performance.now() - startedAt) / 1000;
          const totalTokens = parsed.data?.tokens_generated ?? tokenCount;
          if (typeof parsed.data?.generated_text === "string") {
            resp.text = parsed.data.generated_text;
          }
          resp.stats = {
            tokens: totalTokens,
            elapsedSec,
            tokPerSec: parsed.data?.tok_per_sec ?? totalTokens / Math.max(elapsedSec, 0.001),
            telemetry: parsed.data?.telemetry || lastTelemetry,
          };
        }
      }
    }

    resp.statusText = "";
    resp.statusState = "ok";
    updateResponseView(resp);
  } catch (err) {
    if (err.name === "AbortError") {
      resp.statusText = "Stopped";
      resp.statusState = "";
      updateResponseView(resp);
      return;
    }
    resp.error = `Could not reach ${baseUrl}: ${err.message}`;
    resp.statusText = "Error";
    resp.statusState = "error";
    updateResponseView(resp);
  }
}

async function runNonStreamingFallback(resp, baseUrl, payload, startedAt, signal) {
  resp.statusText = "Generating...";
  resp.statusState = "streaming";
  updateResponseView(resp);

  const res = await fetch(`${baseUrl}/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`);
  const data = await res.json();
  const elapsedSec = data.elapsed_sec ?? (performance.now() - startedAt) / 1000;
  resp.text = data.generated_text || "";
  resp.stats = {
    tokens: data.tokens_generated ?? 0,
    elapsedSec,
    tokPerSec: data.tok_per_sec ?? (data.tokens_generated || 0) / Math.max(elapsedSec, 0.001),
    telemetry: data.telemetry || null,
  };
  resp.statusText = "";
  resp.statusState = "ok";
  updateResponseView(resp);
}

function parseSseFrame(frame) {
  let event = "message";
  const dataLines = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
  }
  if (!dataLines.length) return null;
  const raw = dataLines.join("\n");
  try {
    return { event, data: JSON.parse(raw) };
  } catch {
    return { event, data: { token: raw } };
  }
}

async function runSimulatedDemo(resp, model, params, signal) {
  resp.statusText = "Demo preview...";
  resp.statusState = "streaming";
  updateResponseView(resp);

  const startedAt = performance.now();
  const sample = model.supportsLoops
    ? `lower temperature—around 68 to 70 degrees Celsius instead of 100 degrees Celsius. [Demo preview for ${model.name}. Open Servers in the left bar to connect your Hugging Face Space, Modal, or localhost endpoint.]`
    : `lower temperature than at sea level because fewer air molecules press down on the liquid surface. [Demo preview for ${model.name}. Open Servers in the left bar to connect your live backend.]`;

  const chunks = sample.match(/\S+\s*/g) || [sample];
  const limit = Math.min(chunks.length, Math.max(8, Math.floor(params.max_new_tokens / 2)));
  const telemetry = model.supportsLoops
    ? { avg_loops: params.force_loops || 2.35, compression_ratio: 2.68 }
    : null;

  for (let i = 0; i < limit; i++) {
    if (signal.aborted) {
      resp.statusText = "Stopped";
      resp.statusState = "";
      updateResponseView(resp);
      return;
    }
    await sleep(30);
    resp.text += chunks[i];
    const elapsedSec = (performance.now() - startedAt) / 1000;
    resp.stats = {
      tokens: i + 1,
      elapsedSec,
      tokPerSec: (i + 1) / Math.max(elapsedSec, 0.001),
      telemetry,
    };
    updateResponseView(resp);
  }
  resp.statusText = "";
  resp.statusState = "ok";
  updateResponseView(resp);
}

// Endpoint Modal
function openModal() {
  renderEndpointModalRows(models);
  el.modal.classList.remove("hidden");
}

function closeModal() {
  el.modal.classList.add("hidden");
}

function renderEndpointModalRows(list) {
  el.endpointRows.innerHTML = "";
  list.forEach((m, idx) => {
    const row = document.createElement("div");
    row.className = "endpoint-row";
    row.innerHTML = `
      <div class="endpoint-row-head">
        <strong>Model #${idx + 1}</strong>
        <div style="display:flex;align-items:center;gap:8px;">
          <span class="health-pill ${isDemoEndpoint(m) ? "demo" : ""}" data-health-pill="${idx}">
            ${isDemoEndpoint(m) ? "Demo" : "Not checked"}
          </span>
          ${list.length > 1 ? `<button type="button" class="text-btn" data-remove="${idx}">Remove</button>` : ""}
        </div>
      </div>
      <div>
        <label>Display Name</label>
        <input type="text" data-field="name" value="${escapeAttr(m.name)}" />
      </div>
      <div>
        <label>Provider Label</label>
        <input type="text" data-field="provider" value="${escapeAttr(m.provider)}" />
      </div>
      <div>
        <label>Server Model Key</label>
        <input type="text" data-field="modelKey" value="${escapeAttr(m.modelKey || m.id)}" />
      </div>
      <div>
        <label>Supports Loop Depth</label>
        <select data-field="supportsLoops">
          <option value="true" ${m.supportsLoops ? "selected" : ""}>Yes</option>
          <option value="false" ${!m.supportsLoops ? "selected" : ""}>No</option>
        </select>
      </div>
      <div class="endpoint-row-full">
        <label>Server Base URL ("demo", http://127.0.0.1:7860, https://...hf.space, or https://...modal.run)</label>
        <input type="url" data-field="baseUrl" value="${escapeAttr(m.baseUrl)}" placeholder="http://127.0.0.1:7860" />
      </div>
    `;
    const rm = row.querySelector("[data-remove]");
    if (rm) {
      rm.addEventListener("click", () => {
        const current = collectModalRows();
        current.splice(idx, 1);
        renderEndpointModalRows(current);
      });
    }
    el.endpointRows.appendChild(row);
  });
}

function collectModalRows() {
  const rows = [...el.endpointRows.querySelectorAll(".endpoint-row")];
  return rows.map((row, idx) => {
    const get = (f) => row.querySelector(`[data-field="${f}"]`).value.trim();
    const name = get("name") || `Model ${idx + 1}`;
    const modelKey = get("modelKey") || slugify(name);
    return {
      id: models[idx]?.id || `${slugify(name)}-${idx}`,
      name,
      provider: get("provider") || "Custom",
      modelKey,
      baseUrl: get("baseUrl") || "demo",
      supportsLoops: get("supportsLoops") === "true",
      description: "",
    };
  });
}

async function pingAllModalRows() {
  const current = collectModalRows();
  await Promise.all(
    current.map(async (m, idx) => {
      const pill = el.endpointRows.querySelector(`[data-health-pill="${idx}"]`);
      if (!pill) return;
      if (isDemoEndpoint(m)) {
        pill.className = "health-pill demo";
        pill.textContent = "Demo";
        return;
      }
      pill.className = "health-pill";
      pill.textContent = "Checking...";
      try {
        const res = await fetch(`${normalizeUrl(m.baseUrl)}/health`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        pill.className = "health-pill ok";
        pill.textContent = `Online (${data.device || "ok"})`;
      } catch {
        pill.className = "health-pill err";
        pill.textContent = "Offline";
      }
    })
  );
}

// Utils
function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
function slugify(str) {
  return str.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "model";
}
function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}
function escapeAttr(str) {
  return escapeHtml(str).replaceAll("'", "&#39;");
}

// Events
el.btnToggleSidebar.addEventListener("click", () => setSidebarOpen(!isSidebarOpen()));
el.btnMobileMenu.addEventListener("click", () => setSidebarOpen(true));
el.sidebarBackdrop.addEventListener("click", () => setSidebarOpen(false));
el.btnNewChat.addEventListener("click", startNewChat);

el.btnRailParams.addEventListener("click", () => {
  setSidebarOpen(true);
  el.accParams.open = true;
});
el.chipParams.addEventListener("click", () => {
  setSidebarOpen(true);
  el.accParams.open = true;
});
el.btnOpenServersInline.addEventListener("click", openModal);

el.btnSingle.addEventListener("click", () => setMode("single"));
el.btnCompare.addEventListener("click", () => setMode("compare"));
el.btnTheme.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  applyTheme(cur === "dark" ? "light" : "dark");
});

el.modelASelect.addEventListener("change", syncSelectedMeta);
el.modelBSelect.addEventListener("change", syncSelectedMeta);

el.maxTokens.addEventListener("input", () => {
  el.maxTokensVal.textContent = el.maxTokens.value;
  updateParamChip();
});
el.temperature.addEventListener("input", () => {
  el.temperatureVal.textContent = Number(el.temperature.value).toFixed(2);
  updateParamChip();
});
el.topK.addEventListener("input", () => {
  el.topKVal.textContent = el.topK.value;
  updateParamChip();
});
el.forceLoops.addEventListener("change", updateParamChip);
el.includeHistory.addEventListener("change", updateParamChip);

el.promptInput.addEventListener("input", autoResizePrompt);
el.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    runTurn();
  }
});

el.btnGenerate.addEventListener("click", runTurn);
el.btnStop.addEventListener("click", stopAll);

el.btnEndpoints.addEventListener("click", openModal);
el.btnCloseModal.addEventListener("click", closeModal);
el.modal.addEventListener("click", (e) => {
  if (e.target === el.modal) closeModal();
});
el.btnAddModel.addEventListener("click", () => {
  const current = collectModalRows();
  current.push({
    id: `custom-model-${Date.now()}`,
    name: "New Model",
    provider: "Modal (GPU)",
    modelKey: "custom_model",
    baseUrl: "demo",
    supportsLoops: false,
    description: "",
  });
  renderEndpointModalRows(current);
});
el.btnResetEndpoints.addEventListener("click", () => {
  renderEndpointModalRows(structuredClone(DEFAULT_MODELS));
});
el.btnPingAll.addEventListener("click", pingAllModalRows);
el.btnSaveEndpoints.addEventListener("click", () => {
  saveModels(collectModalRows());
  renderModelSelectors();
  closeModal();
});

// Boot
initTheme();
renderPresets();
renderModelSelectors();
updateParamChip();
setMode("single");
renderChatList();
renderActiveChat();
setSidebarOpen(false);
