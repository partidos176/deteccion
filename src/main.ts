import "./style.css";
import {
  DEFAULT_TEAM_A,
  DEFAULT_TEAM_B,
  createDetector,
  type PossessionState,
} from "./detector";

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
const sensitivityInput = getEl<HTMLInputElement>("#sensitivity");
const sensitivityValue = getEl<HTMLSpanElement>("#sensitivity-value");
const possAEl = getEl<HTMLSpanElement>("#poss-a");
const possBEl = getEl<HTMLSpanElement>("#poss-b");
const possNeutralEl = getEl<HTMLParagraphElement>("#poss-neutral");
const possAColorEl = getEl<HTMLSpanElement>("#poss-a-color");
const possBColorEl = getEl<HTMLSpanElement>("#poss-b-color");
const possBarAEl = getEl<HTMLDivElement>("#poss-bar-a");
const possessionCurrentEl = getEl<HTMLParagraphElement>("#possession-current");
const possChangesAEl = getEl<HTMLSpanElement>("#poss-changes-a");
const possChangesBEl = getEl<HTMLSpanElement>("#poss-changes-b");
const possChangesAColorEl = getEl<HTMLSpanElement>("#poss-changes-a-color");
const possChangesBColorEl = getEl<HTMLSpanElement>("#poss-changes-b-color");
const possessionListEl = getEl<HTMLUListElement>("#possession-list");
const possessionListCountEl = getEl<HTMLSpanElement>("#possession-list-count");
const teamAColorInput = getEl<HTMLInputElement>("#team-a-color");
const teamBColorInput = getEl<HTMLInputElement>("#team-b-color");
const teamAutoBtn = getEl<HTMLButtonElement>("#team-auto");
const teamSwapBtn = getEl<HTMLButtonElement>("#team-swap");
const debugEl = getEl<HTMLParagraphElement>("#detector-debug");
const adaptSpeedInput = getEl<HTMLInputElement>("#adapt-speed");

let manualTeamColors: [[number, number, number], [number, number, number]] | null = [
  [...DEFAULT_TEAM_A] as [number, number, number],
  [...DEFAULT_TEAM_B] as [number, number, number],
];

let detector = createDetector({ sensitivity: Number(sensitivityInput.value) });
const analysisCanvas = document.createElement("canvas");
const analysisCtx = analysisCanvas.getContext("2d");

let shotCount = 0;
let detectionEnabled = false;
let rafId: number | null = null;
let lastAnalysisTime = -1;
let analyzing = false;
let lastInferenceMs = 0;
let paceAdapted = false;

/** Analyze roughly every N seconds of video time. */
const ANALYSIS_INTERVAL_SECONDS = 0.25;
/** Video seconds que deben transcurrir como máximo entre muestras del balón. */
const TARGET_SAMPLE_STEP_SECONDS = 0.45;

/**
 * La inferencia WASM tarda ~1-3 s por fotograma: a velocidad 1x el vídeo
 * avanzaría varios segundos entre muestras y se perderían chutes y cambios de
 * posesión. Ralentizar la reproducción al ritmo que el navegador puede analizar
 * mantiene el muestreo denso sin saltarse jugadas.
 */
function applyAnalysisPace(): void {
  const target =
    detectionEnabled && adaptSpeedInput.checked && lastInferenceMs > 300
      ? Math.max(0.08, Math.min(1, TARGET_SAMPLE_STEP_SECONDS / (lastInferenceMs / 1000 + 0.1)))
      : 1;
  if (target < 0.99 && Math.abs(video.playbackRate - target) > 0.02) {
    video.playbackRate = target;
    paceAdapted = true;
  } else if (target === 1 && paceAdapted) {
    video.playbackRate = 1;
    paceAdapted = false;
  }
}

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

function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rgbToHex(color: [number, number, number] | null): string {
  if (!color) return "#cccccc";
  const h = (v: number) => Math.round(v).toString(16).padStart(2, "0");
  return `#${h(color[0])}${h(color[1])}${h(color[2])}`;
}

function applyManualColors(): void {
  const a = hexToRgb(teamAColorInput.value);
  const b = hexToRgb(teamBColorInput.value);
  manualTeamColors = [a, b];
  detector.setTeamColors?.(a, b);
}

function setAutoColors(): void {
  manualTeamColors = null;
  detector.setTeamColors?.(null, null);
}

function renderPossession(): void {
  const poss = detector.getPossession?.();
  if (!poss) return;
  const total = poss.aSeconds + poss.bSeconds + poss.neutralSeconds;
  const pctA = total > 0 ? Math.round((poss.aSeconds / total) * 100) : 0;
  const pctB = total > 0 ? Math.round((poss.bSeconds / total) * 100) : 0;
  const pctN = Math.max(0, 100 - pctA - pctB);
  possAEl.textContent = `${pctA}% (${formatTime(poss.aSeconds)})`;
  possBEl.textContent = `${pctB}% (${formatTime(poss.bSeconds)})`;
  possNeutralEl.textContent = `Neutro: ${pctN}% (${formatTime(poss.neutralSeconds)})`;
  possAColorEl.style.background = rgbCss(poss.colorA);
  possBColorEl.style.background = rgbCss(poss.colorB);
  possBarAEl.style.width = `${total > 0 ? (poss.aSeconds / total) * 100 : 50}%`;
  possBarAEl.style.background = rgbCss(poss.colorA);
  const lastChange =
    poss.lastChangeAt != null ? ` · último cambio ${formatTime(poss.lastChangeAt)}` : "";
  possessionCurrentEl.textContent =
    (poss.current === 0
      ? "Posesión actual: Equipo 1"
      : poss.current === 1
        ? "Posesión actual: Equipo 2"
        : "Sin posesión asignada") + lastChange;
  possChangesAEl.textContent = String(poss.aChanges);
  possChangesBEl.textContent = String(poss.bChanges);
  possChangesAColorEl.style.background = rgbCss(poss.colorA);
  possChangesBColorEl.style.background = rgbCss(poss.colorB);
  renderPossessionList(poss);
}

function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0 s";
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s`;
  return formatTime(seconds);
}

function renderPossessionList(poss: PossessionState): void {
  const segments = poss.segments;
  possessionListCountEl.textContent = `${segments.length} ${
    segments.length === 1 ? "posesión" : "posesiones"
  }`;
  possessionListEl.innerHTML = "";

  if (segments.length === 0) {
    const li = document.createElement("li");
    li.className = "event-empty";
    li.textContent = "Las posesiones detectadas aparecerán aquí.";
    possessionListEl.appendChild(li);
    return;
  }

  for (const seg of [...segments].reverse()) {
    const li = document.createElement("li");
    li.className = "possession-item";

    const time = document.createElement("span");
    time.className = "event-time";
    time.textContent = `${formatTime(seg.start)}–${seg.end == null ? "…" : formatTime(seg.end)}`;

    const swatch = document.createElement("span");
    swatch.className = "possession-swatch possession-item-swatch";
    swatch.style.background = rgbCss(seg.team === 0 ? poss.colorA : poss.colorB);

    const team = document.createElement("span");
    team.className = "possession-item-team";
    team.textContent = seg.team === 0 ? "Equipo 1" : "Equipo 2";

    const duration = document.createElement("span");
    duration.className = "possession-item-duration";
    duration.textContent =
      seg.end == null ? "en curso" : formatDuration(seg.end - seg.start);

    li.append(time, swatch, team, duration);
    possessionListEl.appendChild(li);
  }
}

function addShot(): void {
  shotCount += 1;
  renderCount();
}

function resetCounter(): void {
  shotCount = 0;
  lastAnalysisTime = -1;
  detector.reset();
  renderCount();
  renderPossession();
}

function syncStatus(): void {
  renderPossession();
  const dbg = detector.getDebug?.();
  debugEl.textContent = dbg
    ? `${dbg.version} · Balón ${Math.round(dbg.ballConf * 100)}%${dbg.ballPos ? ` (${dbg.ballPos.x.toFixed(2)},${dbg.ballPos.y.toFixed(2)})` : ""} · ${dbg.players} jugadores · ${dbg.reason}${dbg.nearest ? ` · jugador (${dbg.nearest.x.toFixed(2)},${dbg.nearest.y.toFixed(2)}) rgb(${dbg.nearest.color.map(Math.round).join(",")})` : ""}${dbg.colors ? ` · A ${rgbCss(dbg.colors.a)} / B ${rgbCss(dbg.colors.b)}` : ""}${dbg.sampleDt != null ? ` · Δt ${dbg.sampleDt.toFixed(1)} s` : ""}`
    : "";
  const pace = detectionEnabled && video.playbackRate < 0.99 ? ` · x${video.playbackRate.toFixed(2)}` : "";
  const extra = (detector.getStatus ? ` · ${detector.getStatus()}` : "") + pace;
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

  // No se bloquea el análisis tras un chute: el detector ya aplica su
  // enfriamiento solo al conteo de chutes, sin detener la posesión.
  ensureCanvasSize();
  analysisCtx.drawImage(video, 0, 0, analysisCanvas.width, analysisCanvas.height);

  analyzing = true;
  applyAnalysisPace();
  const startedAt = performance.now();
  try {
    const detected = await detector.analyze({
      video,
      canvas: analysisCanvas,
      ctx: analysisCtx,
      currentTime: now,
    });

    if (detected) {
      addShot();
    }
  } finally {
    lastInferenceMs = performance.now() - startedAt;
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
    if (paceAdapted) {
      video.playbackRate = 1;
      paceAdapted = false;
    }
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
  lastInferenceMs = 0;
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
  detector.onSeek?.(video.currentTime);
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

sensitivityInput.addEventListener("input", () => {
  const value = Number(sensitivityInput.value);
  sensitivityValue.textContent = value.toFixed(1);
  detector.setSensitivity?.(value);
  syncStatus();
});

adaptSpeedInput.addEventListener("change", () => {
  applyAnalysisPace();
  syncStatus();
});

teamAColorInput.addEventListener("input", applyManualColors);
teamBColorInput.addEventListener("input", applyManualColors);
teamAutoBtn.addEventListener("click", () => {
  setAutoColors();
  syncStatus();
});
teamSwapBtn.addEventListener("click", () => {
  detector.swapTeams?.();
  if (manualTeamColors) {
    manualTeamColors = [manualTeamColors[1], manualTeamColors[0]];
    teamAColorInput.value = rgbToHex(manualTeamColors[0]);
    teamBColorInput.value = rgbToHex(manualTeamColors[1]);
  } else {
    const poss = detector.getPossession?.();
    if (poss?.colorA && poss.colorB) {
      teamAColorInput.value = rgbToHex(poss.colorA);
      teamBColorInput.value = rgbToHex(poss.colorB);
    }
  }
  renderPossession();
  syncStatus();
});

renderCount();
syncStatus();
