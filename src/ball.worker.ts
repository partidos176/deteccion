// Detection Web Worker. One instance runs the ball model, another runs
// the players model: inference then happens off the main thread so playback
// stays fluid, both models run in parallel, and a wedged worker can be
// discarded and recreated without affecting the other.
//
// Protocol (main -> worker):
//   { type: "load", role: "ball" | "players" }
//   { type: "frame", id, bitmap, videoW, videoH, confThreshold }
//     bitmap is the full video frame.
// Protocol (worker -> main):
//   { type: "ready", role }
//   { type: "result", id, detections, maxBallConf, persons? }
//   { type: "error", id?, message }
// Ball detections are normalized to the video frame: { x, y, w, h, score }
// with x/y the box center, all in 0..1. Persons carry normalized boxes
// { x1, y1, x2, y2, score } plus the average jersey (torso) color [r,g,b].
import * as ort from "onnxruntime-web/wasm";
import {
  BALL_INPUT_SIZE,
  BALL_MODEL_URL,
  ORT_WASM_PATHS,
  PLAYER_INPUT_SIZE,
  PLAYER_MODEL_URL,
  computeLetterbox,
  decodeBallOutput,
  decodePlayerOutput,
  type Detection,
  type Letterbox,
} from "./yolo";

interface WorkerScope {
  onmessage: ((event: MessageEvent) => void) | null;
  postMessage: (message: unknown) => void;
}
const scope = self as unknown as WorkerScope;

type Role = "ball" | "players";

let role: Role = "ball";
let session: ort.InferenceSession | null = null;
let inputName = "images";

function toNchwFloat32(rgba: Uint8ClampedArray, width: number, height: number): Float32Array {
  const size = width * height;
  const out = new Float32Array(3 * size);
  for (let i = 0; i < size; i++) {
    out[i] = rgba[i * 4]! / 255;
    out[size + i] = rgba[i * 4 + 1]! / 255;
    out[2 * size + i] = rgba[i * 4 + 2]! / 255;
  }
  return out;
}

const canvasCache = new Map<number, OffscreenCanvas>();

/** Letterbox `bitmap` into a square canvas and return its pixels + transform. */
function letterboxPixels(
  bitmap: ImageBitmap,
  videoW: number,
  videoH: number,
  size: number,
): { rgba: Uint8ClampedArray; lb: Letterbox } {
  // Reuse one canvas per size instead of allocating a new one per frame.
  let canvas = canvasCache.get(size);
  if (!canvas) {
    canvas = new OffscreenCanvas(size, size);
    canvasCache.set(size, canvas);
  }
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("OffscreenCanvas 2d context unavailable");
  ctx.fillStyle = "rgb(114, 114, 114)";
  ctx.fillRect(0, 0, size, size);
  const lb = computeLetterbox(videoW, videoH, size);
  ctx.drawImage(bitmap, lb.offsetX, lb.offsetY, lb.width, lb.height);
  return { rgba: ctx.getImageData(0, 0, size, size).data, lb };
}

/** Average RGB over the torso region of a person box, sampled in canvas px. */
function torsoColor(
  rgba: Uint8ClampedArray,
  canvasSize: number,
  lb: Letterbox,
  videoW: number,
  videoH: number,
  box: Detection,
): [number, number, number] {
  const toCanvasX = (x: number) => lb.offsetX + (x / videoW) * lb.width;
  const toCanvasY = (y: number) => lb.offsetY + (y / videoH) * lb.height;
  const x1 = Math.max(0, Math.floor(toCanvasX(box.x1 + (box.x2 - box.x1) * 0.3)));
  const x2 = Math.min(canvasSize - 1, Math.ceil(toCanvasX(box.x1 + (box.x2 - box.x1) * 0.7)));
  const y1 = Math.max(0, Math.floor(toCanvasY(box.y1 + (box.y2 - box.y1) * 0.28)));
  const y2 = Math.min(canvasSize - 1, Math.ceil(toCanvasY(box.y1 + (box.y2 - box.y1) * 0.58)));
  let r = 0;
  let g = 0;
  let b = 0;
  let n = 0;
  const step = 3;
  for (let y = y1; y <= y2; y += step) {
    for (let x = x1; x <= x2; x += step) {
      const idx = (y * canvasSize + x) * 4;
      r += rgba[idx]!;
      g += rgba[idx + 1]!;
      b += rgba[idx + 2]!;
      n++;
    }
  }
  if (!n) return [0, 0, 0];
  return [Math.round(r / n), Math.round(g / n), Math.round(b / n)];
}

async function runBall(
  bitmap: ImageBitmap,
  videoW: number,
  videoH: number,
  confThreshold: number,
): Promise<{ detections: unknown[]; maxBallConf: number }> {
  if (!session) throw new Error("Ball session not loaded");
  const img = letterboxPixels(bitmap, videoW, videoH, BALL_INPUT_SIZE);
  const tensor = toNchwFloat32(img.rgba, BALL_INPUT_SIZE, BALL_INPUT_SIZE);
  const out = await session.run({
    [inputName]: new ort.Tensor("float32", tensor, [1, 3, BALL_INPUT_SIZE, BALL_INPUT_SIZE]),
  });
  const output = out[session.outputNames[0]!];
  const { detections, maxBallConf } = decodeBallOutput(
    output.data as Float32Array,
    output.dims,
    Math.min(confThreshold, 0.25),
    videoW,
    videoH,
    img.lb,
  );
  return {
    maxBallConf,
    detections: detections.map((d) => ({
      x: ((d.x1 + d.x2) / 2) / videoW,
      y: ((d.y1 + d.y2) / 2) / videoH,
      w: (d.x2 - d.x1) / videoW,
      h: (d.y2 - d.y1) / videoH,
      score: d.score,
    })),
  };
}

async function runPlayers(
  bitmap: ImageBitmap,
  videoW: number,
  videoH: number,
): Promise<unknown[]> {
  if (!session) throw new Error("Player session not loaded");
  const img = letterboxPixels(bitmap, videoW, videoH, PLAYER_INPUT_SIZE);
  const tensor = toNchwFloat32(img.rgba, PLAYER_INPUT_SIZE, PLAYER_INPUT_SIZE);
  const out = await session.run({
    [inputName]: new ort.Tensor("float32", tensor, [1, 3, PLAYER_INPUT_SIZE, PLAYER_INPUT_SIZE]),
  });
  const output = out[session.outputNames[0]!];
  const personBoxes = decodePlayerOutput(
    output.data as Float32Array,
    output.dims,
    0.2,
    videoW,
    videoH,
    img.lb,
  );
  return personBoxes.map((d) => ({
    x1: d.x1 / videoW,
    y1: d.y1 / videoH,
    x2: d.x2 / videoW,
    y2: d.y2 / videoH,
    score: d.score,
    color: torsoColor(img.rgba, PLAYER_INPUT_SIZE, img.lb, videoW, videoH, d),
  }));
}

scope.onmessage = async (event: MessageEvent) => {
  const msg = event.data as {
    type?: string;
    id?: number;
    role?: Role;
    bitmap?: ImageBitmap;
    videoW?: number;
    videoH?: number;
    confThreshold?: number;
  };
  try {
    if (msg.type === "load") {
      role = msg.role ?? "ball";
      // Los archivos WASM y los modelos ONNX se sirven desde public/ en el
      // mismo servidor local: sin depender de CDN/HuggingFace y con nombres
      // exactos (de lo contrario ORT pide el .wasm sin hash y recibe index.html).
      // Single thread: multi-threaded workers can hang/crash the tab.
      ort.env.wasm.wasmPaths = ORT_WASM_PATHS;
      ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create(
        role === "players" ? PLAYER_MODEL_URL : BALL_MODEL_URL,
        { executionProviders: ["wasm"], graphOptimizationLevel: "all" },
      );
      inputName = session.inputNames[0] ?? "images";
      scope.postMessage({ type: "ready", role });
      return;
    }

    if (msg.type === "frame" && msg.bitmap && session) {
      const { bitmap, videoW = 1, videoH = 1, confThreshold = 0.42, id } = msg;
      try {
        if (role === "players") {
          const persons = await runPlayers(bitmap, videoW, videoH);
          scope.postMessage({ type: "result", id, detections: [], maxBallConf: 0, persons });
        } else {
          const { detections, maxBallConf } = await runBall(
            bitmap,
            videoW,
            videoH,
            confThreshold,
          );
          scope.postMessage({ type: "result", id, detections, maxBallConf });
        }
      } finally {
        msg.bitmap.close();
      }
      return;
    }

    throw new Error("Worker session not ready or unknown message");
  } catch (err) {
    scope.postMessage({
      type: "error",
      id: msg.id,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
