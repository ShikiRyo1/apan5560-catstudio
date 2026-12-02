"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("portrait-form");
const promptInput = byId("prompt");
const modelInput = byId("model-choice");
const strengthInput = byId("adapter-scale");
const generateButton = byId("generate-button");
const compareButton = byId("compare-button");
const statusBox = byId("status");
const examples = [...form.querySelectorAll("[data-example]")];
const modelNames = { lora: "Trained LoRA", base: "Original base" };
const modelKeys = { sd15_catstudio_lora: "lora", sd15_base: "base" };
const idleMessage = statusBox.textContent;
let health = null;
let healthRevision = 0;
let generating = false;
let primary = null;
let comparison = null;
let lastRunMessage = "";

function showStatus(message, kind = "") {
  statusBox.textContent = message;
  statusBox.className = "status " + kind;
}

function updatePrompt() {
  const text = promptInput.value;
  promptInput.setCustomValidity(text && text.trim().length < 5 ? "Write at least 5 characters in your description." : "");
  byId("character-count").textContent = text.length + " / 500";
  examples.forEach((button) => button.classList.toggle("matches", button.dataset.example === text));
}

function updateModel() {
  const useAdapter = modelInput.value === "lora";
  strengthInput.disabled = !useAdapter;
  byId("model-help").textContent = useAdapter
    ? "CatStudio uses our trained adapter. The seed sets the starting noise."
    : "Original uses the base model alone. The seed sets the starting noise.";
}

function syncButtons() {
  const available = !generating && health && health.base_files_present && health.status !== "busy";
  generateButton.disabled = !available || (modelInput.value === "lora" && !health.adapter_files_present);
  compareButton.hidden = !primary || Boolean(comparison);
  byId("compare-help").hidden = compareButton.hidden;
  if (!primary || comparison) return;
  const toBase = primary.model === "lora";
  const missingAdapter = !toBase && health && !health.adapter_files_present;
  compareButton.textContent = toBase ? "Compare with Original" : "Compare with CatStudio";
  compareButton.disabled = !available || missingAdapter;
  byId("compare-help").textContent = missingAdapter
    ? "Install the trained adapter to compare with CatStudio. 请先安装 LoRA 权重。"
    : "Use this portrait’s prompt, seed and settings for the other model. 沿用本图参数，比较两个模型。";
}

function healthLabel(text, kind) {
  byId("health-label").textContent = text;
  byId("health-label").className = "health " + kind;
}

async function refreshHealth() {
  if (generating) return;
  const revision = ++healthRevision;
  try {
    const response = await fetch("/health", { cache: "no-store" });
    if (!response.ok) throw new Error("Health request failed");
    const { portrait } = await response.json();
    if (revision !== healthRevision) return;
    health = portrait;
    modelInput.querySelector('[value="lora"]').disabled = !health.adapter_files_present;
    if (!health.adapter_files_present) modelInput.value = "base";
    updateModel();
    let issue = "";
    if (!health.base_files_present) {
      healthLabel("Base model files missing", "error");
      issue = "Install the base model using the README. 请先按 README 安装基础模型。";
    } else if (health.status === "busy") {
      healthLabel("Local model busy", "wait");
      issue = "The server is generating another portrait. 另一个任务正在生成，请稍候。";
    } else if (!health.adapter_files_present) {
      healthLabel("Base available · LoRA missing", "wait");
    } else if (health.model_loaded) {
      healthLabel("Model loaded · " + health.device_loaded, "ready");
    } else {
      healthLabel("Local model files available", "ready");
    }
    if (!lastRunMessage) {
      if (issue) showStatus(issue, health.status === "busy" ? "" : "error");
      else if (health.last_error) showStatus("Last model error: " + health.last_error, "error");
      else showStatus(idleMessage);
    }
  } catch {
    if (revision !== healthRevision) return;
    health = null;
    healthLabel("Local server offline", "error");
    if (!lastRunMessage) showStatus("Cannot reach the local server. Start it using the README. 无法连接本机服务。", "error");
  }
  syncButtons();
}

function readRequest() {
  const strength = strengthInput.valueAsNumber;
  return Object.freeze({
    prompt: promptInput.value.trim(),
    seed: byId("seed").valueAsNumber,
    model_choice: modelInput.value,
    num_steps: byId("num-steps").valueAsNumber,
    guidance_scale: byId("guidance-scale").valueAsNumber,
    adapter_scale: Number.isFinite(strength) && strength >= 0 && strength <= 1.5 ? strength : 1,
  });
}

async function requestPortrait(request) {
  const response = await fetch("/portraits", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request),
  });
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = result?.detail;
    const message = Array.isArray(detail) ? detail.map((item) => item.msg).join(", ") : detail;
    throw new Error("HTTP " + response.status + (message ? " · " + message : " " + response.statusText));
  }
  if (!result?.image_base64 || !modelKeys[result.metadata?.actual_model]) {
    throw new Error("The server returned an incomplete portrait record.");
  }
  const model = modelKeys[result.metadata.actual_model];
  if (model !== request.model_choice) throw new Error("The server returned a different model. Please retry.");
  const bytes = Uint8Array.from(atob(result.image_base64), (character) => character.charCodeAt(0));
  const imageURL = URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
  try {
    const preview = new Image();
    preview.src = imageURL;
    await preview.decode();
  } catch {
    URL.revokeObjectURL(imageURL);
    throw new Error("The server returned an unreadable image. Please retry.");
  }
  return { model, imageURL, record: { request, result: result.metadata } };
}

function renderPortrait(item, second) {
  const image = byId(second ? "comparison-image" : "result-image");
  const download = byId(second ? "download-comparison" : "download");
  const summary = byId(second ? "comparison-summary" : "result-summary");
  const record = byId(second ? "comparison-metadata" : "metadata");
  const panel = byId(second ? "comparison-metadata-panel" : "metadata-panel");
  const { request, result } = item.record;
  image.src = item.imageURL;
  image.alt = modelNames[item.model] + " portrait: " + request.prompt;
  image.hidden = false;
  download.href = item.imageURL;
  download.download = "catstudio-" + item.model + "-seed" + request.seed + ".png";
  download.hidden = false;
  record.textContent = JSON.stringify(item.record, null, 2);
  panel.open = false;
  panel.hidden = false;
  const seconds = Number.isFinite(result.api_elapsed_seconds) ? " · " + result.api_elapsed_seconds.toFixed(1) + "s" : "";
  summary.textContent = modelNames[item.model] + " · seed " + request.seed + seconds;
}

function displayResult(item, second) {
  const grid = byId("output-grid");
  if (second) {
    comparison = item;
    renderPortrait(item, true);
    byId("comparison-card").hidden = false;
    grid.classList.add("paired");
    byId("output-heading").textContent = "Model comparison";
    byId("output-heading-zh").textContent = "模型对照";
  } else {
    const previous = primary;
    primary = item;
    renderPortrait(item, false);
    if (previous) URL.revokeObjectURL(previous.imageURL);
    if (comparison) {
      byId("comparison-card").hidden = true;
      byId("comparison-image").removeAttribute("src");
      byId("download-comparison").removeAttribute("href");
      URL.revokeObjectURL(comparison.imageURL);
      comparison = null;
    }
    grid.classList.remove("paired");
    byId("empty-state").hidden = true;
    byId("sample-caption").hidden = true;
    byId("primary-actions").hidden = false;
    byId("used-prompt-text").textContent = primary.record.request.prompt;
    byId("used-prompt").hidden = false;
    byId("output-heading").textContent = "Your portrait";
    byId("output-heading-zh").textContent = "生成结果";
  }
}

async function generate(request, second) {
  if (generating) return;
  generating = true;
  ++healthRevision;
  syncButtons();
  const progress = second ? "Generating the comparison…" : "Generating your portrait…";
  byId("generate-label").textContent = second ? "Comparing…" : "Generating…";
  byId("busy-overlay").hidden = false;
  byId("busy-title").textContent = progress;
  byId("elapsed").textContent = "0 seconds";
  healthLabel("Generating locally", "wait");
  showStatus(progress + " 首次在 CPU 上生成可能需要几分钟。");
  if (window.matchMedia("(max-width: 760px)").matches) {
    byId("output-heading").scrollIntoView({ block: "start" });
  }
  const started = performance.now();
  const timer = setInterval(() => {
    byId("elapsed").textContent = Math.floor((performance.now() - started) / 1000) + " seconds";
  }, 1000);
  try {
    const item = await requestPortrait(request);
    displayResult(item, second);
    lastRunMessage = second
      ? "Both portraits use the same description and seed. 两张图可以分别下载。"
      : "Portrait ready. Download the image or compare it with the other model. 头像已生成。";
    if (item.record.result.prompt_was_truncated) {
      lastRunMessage += " The model shortened your prompt. Use a shorter description to include every detail. 描述超出模型长度。";
    }
    showStatus(lastRunMessage, "success");
  } catch (error) {
    lastRunMessage = (error.message || "The request failed.") + (primary ? " 之前生成的结果已保留。" : " 请重试。");
    showStatus(lastRunMessage, "error");
  } finally {
    clearInterval(timer);
    generating = false;
    byId("generate-label").textContent = "Generate portrait";
    byId("busy-overlay").hidden = true;
    syncButtons();
    refreshHealth();
  }
}

function downloadRecord(item) {
  if (!item) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(item.record, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "catstudio-record-" + item.model + "-seed" + item.record.request.seed + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

examples.forEach((button) => button.addEventListener("click", () => {
  promptInput.value = button.dataset.example;
  updatePrompt();
  promptInput.focus({ preventScroll: true });
}));
promptInput.addEventListener("input", updatePrompt);
modelInput.addEventListener("change", () => { updateModel(); syncButtons(); });
form.addEventListener("invalid", (event) => {
  const advanced = event.target.closest("details");
  if (advanced) advanced.open = true;
}, true);
form.addEventListener("submit", (event) => {
  event.preventDefault();
  updatePrompt();
  if (!generateButton.disabled && form.reportValidity()) generate(readRequest(), false);
});
compareButton.addEventListener("click", () => {
  if (!primary || compareButton.disabled || comparison) return;
  const model = primary.model === "lora" ? "base" : "lora";
  generate(Object.freeze({ ...primary.record.request, model_choice: model }), true);
});
byId("download-record").addEventListener("click", () => downloadRecord(primary));
byId("download-comparison-record").addEventListener("click", () => downloadRecord(comparison));
updatePrompt();
updateModel();
refreshHealth();
setInterval(refreshHealth, 15000);
