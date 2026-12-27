// Shared YOLO decoding helpers used by the detection Web Worker
// (src/ball.worker.ts). Kept free of DOM/ORT imports so it can run in a
// worker; it operates on the raw output tensor data.
import ortWasmMjsUrl from "./assets/ort-wasm-simd-threaded.mjs?url";

// YOLO11n fine-tuned for ball detection (classes: 0="Ball", 1="Hole").
// Replaces the previous YOLOv9 soccer-ball ONNX: in on-device tests that
// model never exceeded ~0.11 confidence on real match frames (even with the
// ball clearly visible) and took ~8 s/frame in WASM, while this one detects
// the ball at 0.8-0.9 confidence in ~1.7 s/frame.
export const MODEL_URL = "/models/ball_yolo11.onnx";
export const INPUT_SIZE = 1088;
/** Output channel for the "Ball" class (the other class is "Hole"). */
export const BALL_CHANNEL = 4;
/** Plausible ball size: reject boxes wider than this fraction of the frame. */
export const MAX_BALL_WIDTH_FRACTION = 0.15;
/**
 * ONNX Runtime WASM servido localmente (sin depender de CDN externo).
 * El ".mjs" se importa como asset de Vite (?url) porque ORT lo carga con
 * import() dinámico y Vite no permite importar módulos desde /public.
 */
export const ORT_WASM_PATHS = {
  mjs: ortWasmMjsUrl,
  wasm: "/ort-wasm/ort-wasm-simd-threaded.wasm",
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
  size: number = INPUT_SIZE,
): Letterbox {
  const scale = Math.min(size / videoW, size / videoH);
  return {
    width: Math.round(videoW * scale),
    height: Math.round(videoH * scale),
    offsetX: Math.round((size - videoW * scale) / 2),
    offsetY: Math.round((size - videoH * scale) / 2),
  };
}

export function decodeYoloOutput(
  data: Float32Array,
  dims: readonly number[],
  confThreshold: number,
  videoW: number,
  videoH: number,
  lb: Letterbox,
): { detections: Detection[]; maxBallConf: number } {
  // Expected (1, 4 + nClasses, N): x, y, w, h, then one score per class.
  // Only the "Ball" channel (index 4) is used. Also handle (1, N, C).
  let num = 0;
  let channels = 0;
  let layout: "cf" | "fc" = "cf"; // cf: (1,C,N), fc: (1,N,C)

  if (dims.length === 3) {
    const d1 = dims[1]!;
    const d2 = dims[2]!;
    if (d1 <= 8 && d2 > d1) {
      channels = d1;
      num = d2;
      layout = "cf";
    } else if (d2 <= 8 && d1 > d2) {
      num = d1;
      channels = d2;
      layout = "fc";
    } else {
      channels = d1;
      num = d2;
      layout = "cf";
    }
  } else {
    return { detections: [], maxBallConf: 0 };
  }

  const dets: Detection[] = [];
  let maxBallConf = 0;
  // Map letterboxed model coordinates back to video coordinates.
  const scaleX = videoW / lb.width;
  const scaleY = videoH / lb.height;

  for (let i = 0; i < num; i++) {
    const x = layout === "cf" ? data[0 * num + i]! : data[i * channels + 0]!;
    const y = layout === "cf" ? data[1 * num + i]! : data[i * channels + 1]!;
    const w = layout === "cf" ? data[2 * num + i]! : data[i * channels + 2]!;
    const h = layout === "cf" ? data[3 * num + i]! : data[i * channels + 3]!;
    const score =
      layout === "cf" ? data[BALL_CHANNEL * num + i]! : data[i * channels + BALL_CHANNEL]!;

    if (score > maxBallConf) maxBallConf = score;
    if (score < confThreshold) continue;

    // Reject implausibly large "ball" boxes (board lettering, logos...).
    if (w * scaleX > MAX_BALL_WIDTH_FRACTION * videoW) continue;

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
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  return inter / Math.max(areaA + areaB - inter, 1e-6);
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

// ---------------------------------------------------------------------------
// People (players) model: stock YOLOv8n COCO ONNX, class 0 = "person".
// ---------------------------------------------------------------------------

export const PLAYER_MODEL_URL = "/models/yolov8n.onnx";
export const PLAYER_INPUT_SIZE = 640;
/** COCO class index for "person" in the YOLOv8n output. */
export const PERSON_CHANNEL = 4;

/**
 * Decode a COCO YOLO output (1, 84, N): x, y, w, h + 80 class scores.
 * Keeps only the "person" class, maps letterbox coords back to video px.
 */
export function decodePersonOutput(
  data: Float32Array,
  dims: readonly number[],
  confThreshold: number,
  videoW: number,
  videoH: number,
  lb: Letterbox,
): Detection[] {
  if (dims.length !== 3) return [];
  const channels = dims[1]!;
  const num = dims[2]!;
  if (channels < 5) return [];
  const dets: Detection[] = [];
  const scaleX = videoW / lb.width;
  const scaleY = videoH / lb.height;
  for (let i = 0; i < num; i++) {
    const score = data[PERSON_CHANNEL * num + i]!;
    if (score < confThreshold) continue;
    const x = data[i]!;
    const y = data[num + i]!;
    const w = data[2 * num + i]!;
    const h = data[3 * num + i]!;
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
