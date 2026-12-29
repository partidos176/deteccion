// Shared YOLO decoding helpers used by the detection Web Worker
// (src/ball.worker.ts). Kept free of DOM/ORT imports so it can run in a
// worker; it operates on the raw output tensor data.
import ortWasmMjsUrl from "./assets/ort-wasm-simd-threaded.mjs?url";

/** Base URL de Vite (incluye `base` de vite.config.ts, p. ej. /deteccion/). */
const BASE = import.meta.env.BASE_URL;

/** Plausible ball size: reject boxes wider than this fraction of the frame. */
export const MAX_BALL_WIDTH_FRACTION = 0.15;
/**
 * ONNX Runtime WASM servido localmente (sin depender de CDN externo).
 * El ".mjs" se importa como asset de Vite (?url) porque ORT lo carga con
 * import() dinámico y Vite no permite importar módulos desde /public.
 */
export const ORT_WASM_PATHS = {
  mjs: ortWasmMjsUrl,
  wasm: `${BASE}ort-wasm/ort-wasm-simd-threaded.wasm`,
};

export interface Letterbox {
  offsetX: number;
  offsetY: number;
  width: number;
  height: number;
}

export interface Detection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
}

export function computeLetterbox(
  videoW: number,
  videoH: number,
  size: number,
): Letterbox {
  const scale = Math.min(size / videoW, size / videoH);
  return {
    width: Math.round(videoW * scale),
    height: Math.round(videoH * scale),
    offsetX: Math.round((size - videoW * scale) / 2),
    offsetY: Math.round((size - videoH * scale) / 2),
  };
}

function nms(detections: Detection[], iouThreshold: number): Detection[] {
  const sorted = [...detections].sort((a, b) => b.score - a.score);
  const kept: Detection[] = [];
  for (const det of sorted) {
    let overlap = false;
    for (const k of kept) {
      if (iou(det, k) > iouThreshold) {
        overlap = true;
        break;
      }
    }
    if (!overlap) kept.push(det);
  }
  return kept;
}

function iou(a: Detection, b: Detection): number {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.max(a.x2, b.x2);
  const y2 = Math.max(a.y2, b.y2);
  const inter = Math.max(0, Math.min(a.x2, x2) - x1) * Math.max(0, Math.min(a.y2, y2) - y1);
  const areaA = Math.max(0, a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / Math.max(areaA + areaB - inter, 1e-6);
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

// ---------------------------------------------------------------------------
// Ball model: YOLO11n fine-tuned for ball detection (classes 0=Ball, 1=Hole).
// Needs 1088 px because a broadcast soccer ball is only ~4 px in 1080p.
// ---------------------------------------------------------------------------

export const BALL_MODEL_URL = `${BASE}models/ball_yolo11.onnx`;
export const BALL_INPUT_SIZE = 1088;
/** Output channel for the "Ball" class. */
export const BALL_CHANNEL = 4;
/**
 * El worker decodiza desde un umbral muy bajo para poder informar del mejor
 * score cerca del fallo (`maxBallConf`); el filtro real según sensibilidad se
 * aplica en el hilo principal.
 */
export const BALL_DECODE_FLOOR = 0.05;

export function decodeBallOutput(
  data: Float32Array,
  dims: readonly number[],
  confThreshold: number,
  videoW: number,
  videoH: number,
  lb: Letterbox,
): { detections: Detection[]; maxBallConf: number } {
  if (dims.length !== 3) return { detections: [], maxBallConf: 0 };
  const d1 = dims[1]!;
  const d2 = dims[2]!;
  const cf = d1 <= 8 && d2 > d1; // (1,C,N) vs (1,N,C)
  const channels = cf ? d1 : d2;
  const num = cf ? d2 : d1;
  const at = (c: number, i: number) => data[cf ? c * num + i : i * channels + c]!;

  const dets: Detection[] = [];
  let maxBallConf = 0;
  const scaleX = videoW / lb.width;
  const scaleY = videoH / lb.height;

  for (let i = 0; i < num; i++) {
    const score = at(BALL_CHANNEL, i);
    if (score > maxBallConf) maxBallConf = score;
    if (score < confThreshold) continue;

    const x = at(0, i);
    const y = at(1, i);
    const w = at(2, i);
    // Reject implausibly large "ball" boxes (board lettering, logos...).
    if (w * scaleX > MAX_BALL_WIDTH_FRACTION * videoW) continue;
    const h = at(3, i);
    const x1 = (x - lb.offsetX - w / 2) * scaleX;
    const y1 = (y - lb.offsetY - h / 2) * scaleY;
    const x2 = (x - lb.offsetX + w / 2) * scaleX;
    const y2 = (y - lb.offsetY + h / 2) * scaleY;
    dets.push({
      x1: clamp(x1, 0, videoW),
      y1: clamp(y1, 0, videoH),
      x2: clamp(x2, 0, videoW),
      y2: clamp(y2, 0, videoH),
      score,
    });
  }
  return { detections: nms(dets, 0.45), maxBallConf };
}

// ---------------------------------------------------------------------------
// Dedicated football detector (YOLO11l int8) used ONLY for players, so
// goalkeepers and referees are excluded from jersey-colour clustering.
// Classes: 0=ball, 1=goalkeeper, 2=player, 3=referee.
// ---------------------------------------------------------------------------

export const PLAYER_MODEL_URL = `${BASE}models/football_int8.onnx`;
export const PLAYER_INPUT_SIZE = 640;
/** Output channel for the "player" class in the 8-channel football output. */
export const PLAYER_CHANNEL = 6;

export function decodePlayerOutput(
  data: Float32Array,
  dims: readonly number[],
  confThreshold: number,
  videoW: number,
  videoH: number,
  lb: Letterbox,
): Detection[] {
  if (dims.length !== 3) return [];
  const d1 = dims[1]!;
  const d2 = dims[2]!;
  const cf = d1 <= 8 && d2 > d1;
  const channels = cf ? d1 : d2;
  const num = cf ? d2 : d1;
  const at = (c: number, i: number) => data[cf ? c * num + i : i * channels + c]!;

  const dets: Detection[] = [];
  const scaleX = videoW / lb.width;
  const scaleY = videoH / lb.height;
  for (let i = 0; i < num; i++) {
    const score = at(PLAYER_CHANNEL, i);
    if (score < confThreshold) continue;
    const x = at(0, i);
    const y = at(1, i);
    const w = at(2, i);
    const h = at(3, i);
    const x1 = (x - lb.offsetX - w / 2) * scaleX;
    const y1 = (y - lb.offsetY - h / 2) * scaleY;
    const x2 = (x - lb.offsetX + w / 2) * scaleX;
    const y2 = (y - lb.offsetY + h / 2) * scaleY;
    dets.push({
      x1: clamp(x1, 0, videoW),
      y1: clamp(y1, 0, videoH),
      x2: clamp(x2, 0, videoW),
      y2: clamp(y2, 0, videoH),
      score,
    });
  }
  return nms(dets, 0.45);
}
