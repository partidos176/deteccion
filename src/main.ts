import "./style.css";
import { createDetector, type ShotEvent } from "./detector";

function getEl<T extends Element>(selector: string): T {
  const el = document.querySelector<T>(selector);
  if (!el) throw new Error(`Elemento no encontrado: ${selector}`);
  return el;
}

const videoInput = getEl<HTMLInputElement>("#video-input");
const video = getEl<HTMLVideoElement>("#video");
const videoEmpty = getEl<HTMLDivElement>("#video-empty");
const videoName = getEl<HTMLParagraphElement>("#video-name");
const shotCountEl = getEl<HTMLParagraphElement>("#shot-count");
const statusEl = getEl<HTMLSpanElement>("#status");
const toggleBtn = getEl<HTMLButtonElement>("#toggle-detection");
const resetBtn = getEl<HTMLButtonElement>("#reset-count");
const manualAddBtn = getEl<HTMLButtonElement>("#manual-add");
const manualSubBtn = getEl<HTMLButtonElement>("#manual-sub");
const eventList = getEl<HTMLUListElement>("#event-list");
const eventCountEl = getEl<HTMLSpanElement>("#event-count");
const sensitivityInput = getEl<HTMLInputElement>("#sensitivity");
const sensitivityValue = getEl<HTMLSpanElement>("#sensitivity-value");
const possAEl = getEl<HTMLSpanElement>("#poss-a");
const possBEl = getEl<HTMLSpanElement>("#poss-b");
const possAColorEl = getEl<HTMLSpanElement>("#poss-a-color");
const possBColorEl = getEl<HTMLSpanElement>("#poss-b-color");
const possBarAEl = getEl<HTMLDivElement>("#poss-bar-a");
const possessionCurrentEl = getEl<HTMLParagraphElement>("#possession-current");

let detector = createDetector({ sensitivity: Number(sensitivityInput.value) });
const analysisCanvas = document.createElement("canvas");
const analysisCtx = analysisCanvas.getContext("2d");

let shotCount = 0;
let detectionEnabled = false;
let rafId: number | null = null;
let lastAnalysisTime = -1;
let lastDetectedAt = -Infinity;
let analyzing = false;
const events: ShotEvent[] = [];

/** Minimum seconds between two counted shots to avoid duplicate detections. */
const DETECTION_COOLDOWN_SECONDS = 2;
/** Analyze roughly every N seconds of video time. */
const ANALYSIS_INTERVAL_SECONDS = 0.25;

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const total = Math.floor(seconds);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function setStatus(text: string, mode: "idle" | "running" | "paused"): void {
  statusEl.textContent = text;
  statusEl.className = `status-pill status-${mode}`;
}

function renderCount(): void {
  shotCountEl.textContent = String(shotCount);
}

function rgbCss(color: [number, number, number] | null): string {
  if (!color) return "#cccccc";
  return `rgb(${Math.round(color[0])}, ${Math.round(color[1])}, ${Math.round(color[2])})`;
}

function renderPossession(): void {
  const poss = detector.getPossession?.();
  if (!poss) return;
  const total = poss.aSeconds + poss.bSeconds;
  const pctA = total > 0 ? Math.round((poss.aSeconds / total) * 100) : 0;
  possAEl.textContent = `${pctA}% (${formatTime(poss.aSeconds)})`;
  possBEl.textContent = `${100 - pctA}% (${formatTime(poss.bSeconds)})`;
  possAColorEl.style.background = rgbCss(poss.colorA);
  possBColorEl.style.background = rgbCss(poss.colorB);
  possBarAEl.style.width = `${total > 0 ? pctA : 50}%`;
  possBarAEl.style.background = rgbCss(poss.colorA);
  possessionCurrentEl.textContent =
    poss.current === 0
      ? "Posesión actual: Equipo 1"
      : poss.current === 1
        ? "Posesión actual: Equipo 2"
        : "Sin posesión asignada";
}

function renderEvents(): void {
  eventCountEl.textContent = `${events.length} ${events.length === 1 ? "evento" : "eventos"}`;
  eventList.innerHTML = "";

  if (events.length === 0) {
    const li = document.createElement("li");
    li.className = "event-empty";
    li.textContent = "Los chutes detectados aparecerán aquí.";
    eventList.appendChild(li);
    return;
  }

  for (const event of [...events].reverse()) {
    const li = document.createElement("li");
    const time = document.createElement("span");
    time.className = "event-time";
    time.textContent = formatTime(event.time);

    const label = document.createElement("span");
    const confidence =
      typeof event.confidence === "number" ? ` (${Math.round(event.confidence * 100)}%)` : "";
    label.textContent = `${event.label}${confidence}`;

    li.append(time, label);
    eventList.appendChild(li);
  }
}

function addShot(event: ShotEvent): void {
  shotCount += 1;
  events.push(event);
  renderCount();
  renderEvents();
}

function removeShot(): void {
  if (shotCount === 0) return;
  shotCount -= 1;
  events.pop();
  renderCount();
  renderEvents();
}

function resetCounter(): void {
  shotCount = 0;
  events.length = 0;
  lastDetectedAt = -Infinity;
  lastAnalysisTime = -1;
  detector.reset();
  renderCount();
  renderEvents();
  renderPossession();
}

function syncStatus(): void {
  renderPossession();
  const extra = detector.getStatus ? ` · ${detector.getStatus()}` : "";
  if (!detectionEnabled) {
    setStatus(`En espera${extra}`, "idle");
    toggleBtn.textContent = "Iniciar detección";
    return;
  }
  if (video.paused) {
    setStatus(`Detección activa (pausado)${extra}`, "paused");
    toggleBtn.textContent = "Detener detección";
    return;
  }
  setStatus(`Detectando${extra}`, "running");
  toggleBtn.textContent = "Detener detección";
}

function stopLoop(): void {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function ensureCanvasSize(): void {
  const width = video.videoWidth || 640;
  const height = video.videoHeight || 360;
  if (analysisCanvas.width !== width || analysisCanvas.height !== height) {
    analysisCanvas.width = width;
    analysisCanvas.height = height;
  }
}

async function analyzeFrame(): Promise<void> {
  if (!detectionEnabled || video.paused || video.ended) return;
  if (!analysisCtx) return;
  if (analyzing) return;

  const now = video.currentTime;
  if (now - lastAnalysisTime < ANALYSIS_INTERVAL_SECONDS) return;
  lastAnalysisTime = now;

  if (now - lastDetectedAt < DETECTION_COOLDOWN_SECONDS) return;

  ensureCanvasSize();
  analysisCtx.drawImage(video, 0, 0, analysisCanvas.width, analysisCanvas.height);

  analyzing = true;
  try {
    const detected = await detector.analyze({
      video,
      canvas: analysisCanvas,
      ctx: analysisCtx,
      currentTime: now,
    });

    if (detected) {
      lastDetectedAt = now;
      addShot(detected);
    }
  } finally {
    analyzing = false;
    syncStatus();
  }
}

function loop(): void {
  void analyzeFrame();
  if (detectionEnabled && !video.paused && !video.ended) {
    rafId = requestAnimationFrame(loop);
  } else {
    rafId = null;
  }
}

function startLoop(): void {
  if (rafId !== null) return;
  if (!detectionEnabled || video.paused || video.ended) return;
  rafId = requestAnimationFrame(loop);
}

function setDetectionEnabled(enabled: boolean): void {
  detectionEnabled = enabled;
  if (!enabled) {
    stopLoop();
  } else {
    if (detector.init) {
      void detector.init().then(() => syncStatus()).catch(() => syncStatus());
    }
    if (!video.paused && !video.ended) {
      startLoop();
    }
  }
  syncStatus();
}

videoInput.addEventListener("change", () => {
  const file = videoInput.files?.[0];
  if (!file) return;

  const url = URL.createObjectURL(file);
  const previousSrc = video.dataset.objectUrl;
  if (previousSrc) URL.revokeObjectURL(previousSrc);

  video.src = url;
  video.dataset.objectUrl = url;
  video.load();
  videoEmpty.classList.add("hidden");
  videoName.textContent = `Archivo: ${file.name}`;
  resetCounter();
  setDetectionEnabled(false);
  setStatus("Video cargado", "idle");
});

video.addEventListener("play", () => {
  syncStatus();
  startLoop();
});

video.addEventListener("pause", () => {
  stopLoop();
  syncStatus();
});

video.addEventListener("ended", () => {
  stopLoop();
  syncStatus();
});

video.addEventListener("loadedmetadata", () => {
  ensureCanvasSize();
});

video.addEventListener("seeked", () => {
  // Restart the analysis loop after a seek/loop wrap: the rAF chain stops
  // when the video reports ended/paused at the wrap point and no 'play'
  // event fires afterwards.
  if (detectionEnabled && !video.paused && !video.ended) {
    lastAnalysisTime = -1;
    startLoop();
  }
  syncStatus();
});

toggleBtn.addEventListener("click", () => {
  setDetectionEnabled(!detectionEnabled);
});

resetBtn.addEventListener("click", () => {
  resetCounter();
  syncStatus();
});

manualAddBtn.addEventListener("click", () => {
  addShot({
    time: video.currentTime || 0,
    label: "Chute a puerta (manual)",
  });
});

manualSubBtn.addEventListener("click", () => {
  removeShot();
});

sensitivityInput.addEventListener("input", () => {
  const value = Number(sensitivityInput.value);
  sensitivityValue.textContent = value.toFixed(1);
  detector = createDetector({ sensitivity: value });
  if (detectionEnabled && detector.init) {
    void detector.init().then(() => syncStatus()).catch(() => syncStatus());
  }
  syncStatus();
});

renderCount();
renderEvents();
syncStatus();
