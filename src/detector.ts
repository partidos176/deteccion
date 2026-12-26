import { clamp } from "./yolo";

export interface ShotEvent {
  /** Video time in seconds when the shot was detected. */
  time: number;
  /** Confidence score between 0 and 1, when provided by the detector. */
  confidence?: number;
  /** Human-readable label for the event source. */
  label: string;
}

export interface ShotDetector {
  readonly name: string;
  init?(): Promise<void>;
  analyze(context: {
    video: HTMLVideoElement;
    canvas: HTMLCanvasElement;
    ctx: CanvasRenderingContext2D;
    currentTime: number;
  }): Promise<ShotEvent | null> | ShotEvent | null;
  reset(): void;
  getStatus?(): string;
  getPossession?(): PossessionState | null;
}

/** Accumulated ball possession by inferred team (jersey colour clusters). */
export interface PossessionState {
  aSeconds: number;
  bSeconds: number;
  /** Team currently in possession, or null if unknown/contested. */
  current: 0 | 1 | null;
  colorA: [number, number, number] | null;
  colorB: [number, number, number] | null;
}

type BallSample = {
  time: number;
  x: number; // normalized 0..1 (center)
  y: number; // normalized 0..1 (center)
  score: number;
};

type WorkerDetection = {
  x: number; // normalized center 0..1
  y: number;
  w: number; // normalized width 0..1
  h: number;
  score: number;
};

type WorkerPerson = {
  x1: number; // normalized box 0..1
  y1: number;
  x2: number;
  y2: number;
  score: number;
  color: [number, number, number]; // average jersey (torso) colour
};

type FrameResult = {
  detections: WorkerDetection[];
  maxBallConf: number;
  persons?: WorkerPerson[];
};

// ---------------------------------------------------------------------------
// Detection workers. Ball and players run in *separate* workers (same
// script, different roles): inference then happens off the main thread so
// playback stays fluid, both models run in parallel, and a wedged worker
// (observed when both ORT sessions shared one worker) can be discarded
// and recreated without affecting the other.
// ---------------------------------------------------------------------------

type WorkerRole = "ball" | "players";

class WorkerChannel {
  ready = false;
  private worker: Worker | null = null;
  private loading: Promise<void> | null = null;
  private loadWaiter: { resolve: () => void; reject: (err: Error) => void } | null = null;
  private pending: {
    id: number;
    resolve: (r: FrameResult) => void;
    reject: (err: Error) => void;
  } | null = null;
  private nextId = 1;

  constructor(
    private role: WorkerRole,
    private frameTimeoutMs: number = 20000,
  ) {}

  load(): Promise<void> {
    if (this.ready) return Promise.resolve();
    if (this.loading) return this.loading;
    if (!this.worker) {
      this.worker = new Worker(new URL("./ball.worker.ts", import.meta.url), {
        type: "module",
      });
      this.worker.onmessage = (event) => this.handleMessage(event);
      this.worker.onerror = () => {
        const err = new Error("Error en el worker de detección");
        this.loadWaiter?.reject(err);
        this.loadWaiter = null;
        this.pending?.reject(err);
        this.pending = null;
        this.discard();
      };
    }
    const loadPromise = new Promise<void>((resolve, reject) => {
      this.loadWaiter = { resolve, reject };
      this.worker!.postMessage({ type: "load", role: this.role });
    });
    // A hung load must not wedge detection forever.
    const timeout = new Promise<never>((_, reject) => {
      setTimeout(() => reject(new Error("Tiempo de espera cargando el modelo")), 45000);
    });
    this.loading = Promise.race([loadPromise, timeout]).catch((err: unknown) => {
      this.discard();
      throw err instanceof Error ? err : new Error(String(err));
    });
    return this.loading;
  }

  runFrame(
    bitmap: ImageBitmap,
    videoW: number,
    videoH: number,
    confThreshold: number,
  ): Promise<FrameResult> {
    if (!this.worker || !this.ready) {
      bitmap.close();
      return Promise.reject(new Error("Worker no iniciado"));
    }
    if (this.pending) {
      bitmap.close();
      return Promise.reject(new Error("Frame anterior aún en curso"));
    }
    const id = this.nextId++;
    const promise = new Promise<FrameResult>((resolve, reject) => {
      this.pending = { id, resolve, reject };
    });
    this.worker.postMessage({ type: "frame", id, bitmap, videoW, videoH, confThreshold }, [
      bitmap,
    ]);
    // Inference normally takes ~1-3 s. If the worker wedges, time out and
    // discard just this channel so it can be recreated. The timer must be
    // cleared when the frame settles: otherwise a stale timer from an
    // already-completed frame would discard the healthy worker seconds
    // later, mid-flight.
    let timeoutId: ReturnType<typeof setTimeout>;
    const timeout = new Promise<never>((_, reject) => {
      timeoutId = setTimeout(() => {
        if (this.pending?.id === id) {
          this.pending = null;
          this.discard();
          reject(new Error("Tiempo de espera en la inferencia"));
        }
      }, this.frameTimeoutMs);
    });
    return Promise.race([promise, timeout]).finally(() => clearTimeout(timeoutId));
  }

  /** Terminate this worker now (next load() recreates it). */
  recycle(): void {
    this.discard();
  }

  private discard(): void {
    this.worker?.terminate();
    this.worker = null;
    this.ready = false;
    this.loading = null;
  }

  private handleMessage(event: MessageEvent): void {
    const msg = event.data as {
      type?: string;
      id?: number;
      detections?: WorkerDetection[];
      maxBallConf?: number;
      persons?: WorkerPerson[];
      message?: string;
    };
    if (msg.type === "ready") {
      this.ready = true;
      this.loadWaiter?.resolve();
      this.loadWaiter = null;
    } else if (msg.type === "result") {
      if (this.pending && this.pending.id === msg.id) {
        this.pending.resolve({
          detections: msg.detections ?? [],
          maxBallConf: msg.maxBallConf ?? 0,
          persons: msg.persons,
        });
        this.pending = null;
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message ?? "Worker error");
      if (msg.id != null && this.pending && this.pending.id === msg.id) {
        this.pending.reject(err);
        this.pending = null;
      } else if (this.loadWaiter) {
        this.loadWaiter.reject(err);
        this.loadWaiter = null;
      }
    }
  }
}

const ballChannel = new WorkerChannel("ball");

/**
 * Single-use player worker: create, load, run one frame, terminate.
 * A persistent player worker repeatedly wedges after a few inferences
 * in this environment (while its first runs always succeed), and a
 * fresh worker per player analysis avoids that in the background
 * without touching the steady ball worker.
 */
function runPlayersOnce(
  bitmap: ImageBitmap,
  videoW: number,
  videoH: number,
  confThreshold: number,
): Promise<FrameResult> {
  return new Promise<FrameResult>((resolve, reject) => {
    const worker = new Worker(new URL("./ball.worker.ts", import.meta.url), {
      type: "module",
    });
    let settled = false;
    let sent = false;
    const finish = (fn: (v: never) => void, value: never) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (!sent) {
        try {
          bitmap.close();
        } catch {
          // already transferred/closed
        }
      }
      worker.terminate();
      fn(value);
    };
    const timer = setTimeout(
      () => finish(reject, new Error("Tiempo de espera en jugadores") as never),
      20000,
    );
    worker.onmessage = (event: MessageEvent) => {
      const msg = event.data as {
        type?: string;
        detections?: WorkerDetection[];
        maxBallConf?: number;
        persons?: WorkerPerson[];
        message?: string;
      };
      if (msg.type === "ready") {
        sent = true;
        worker.postMessage(
          { type: "frame", id: 1, bitmap, videoW, videoH, confThreshold },
          [bitmap],
        );
      } else if (msg.type === "result") {
        finish(resolve, {
          detections: msg.detections ?? [],
          maxBallConf: msg.maxBallConf ?? 0,
          persons: msg.persons,
        } as never);
      } else if (msg.type === "error") {
        finish(reject, new Error(msg.message ?? "Worker error") as never);
      }
    };
    worker.onerror = () =>
      finish(reject, new Error("Error en el worker de jugadores") as never);
    worker.postMessage({ type: "load", role: "players" });
  });
}

/**
 * Ball detector: YOLO11 (ball) and YOLOv8 (players) ONNX models run in
 * Web Workers (see ball.worker.ts); this class tracks the ball trajectory
 * and team possession on the main thread.
 */
export class BallShotDetector implements ShotDetector {
  readonly name = "yolo11-ball-tracking";
  private loading: Promise<void> | null = null;
  private samples: BallSample[] = [];
  private lastTriggerTime = -Infinity;
  private lastAnalysisAt = -1;
  private inFlight = false;
  private status = "Cargando modelo de balón...";
  private fallbackCanvas: HTMLCanvasElement;
  // Possession tracking (jersey-colour teams).
  private frameCounter = 0;
  private teamSeconds: [number, number] = [0, 0];
  private possessionTeam: 0 | 1 | null = null;
  private pendingTeam: 0 | 1 | null = null;
  private pendingCount = 0;
  private centroidA: [number, number, number] | null = null;
  private centroidB: [number, number, number] | null = null;
  private lastPossessionAt: number | null = null;

  constructor(
    private options: {
      cooldownSeconds: number;
      minSpeed: number; // normalized widths/sec
      confThreshold: number;
    },
  ) {
    this.fallbackCanvas = document.createElement("canvas");
  }

  async init(): Promise<void> {
    if (ballChannel.ready) return;
    if (this.loading) return this.loading;
    this.loading = (async () => {
      try {
        this.status = "Cargando modelo YOLO11 (balón)...";
        await ballChannel.load();
        this.status = "Modelo listo (buscando balón...)";
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Error cargando modelo";
        this.status = `Error modelo: ${msg}`;
        // Allow retrying on the next click instead of returning the same
        // rejected promise forever.
        this.loading = null;
        throw err;
      }
    })();
    return this.loading;
  }

  getStatus(): string {
    return this.status;
  }

  async analyze(context: {
    video: HTMLVideoElement;
    canvas: HTMLCanvasElement;
    ctx: CanvasRenderingContext2D;
    currentTime: number;
  }): Promise<ShotEvent | null> {
    const { video, currentTime } = context;
    if (!ballChannel.ready) {
      void this.init().catch(() => undefined);
      return null;
    }
    if (currentTime - this.lastTriggerTime < this.options.cooldownSeconds) return null;
    // Inference is expensive; throttle and serialize (one frame in flight).
    if (this.inFlight) return null;
    // Backward seek/loop: forget stale timing and samples.
    if (currentTime < this.lastAnalysisAt - 0.5) {
      this.lastAnalysisAt = -1;
      this.samples = [];
      this.lastPossessionAt = null;
    }
    if (currentTime - this.lastAnalysisAt < 0.45) return null;
    if (!video.videoWidth || !video.videoHeight) return null;
    this.lastAnalysisAt = currentTime;
    this.inFlight = true;

    try {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      // Players only every 3rd analysis (possession does not need every
      // frame); runs in parallel in a fresh single-use worker.
      const includePlayers = this.frameCounter++ % 3 === 0;

      // Capture frame(s). Capturing the video twice via createImageBitmap
      // can stall indefinitely, which would wedge the whole analysis, so
      // when both workers need a copy we snapshot the video onto a canvas
      // once and derive both bitmaps from it.
      let ballBitmap: ImageBitmap;
      let playerBitmap: ImageBitmap | null = null;
      if (includePlayers) {
        [ballBitmap, playerBitmap] = await captureFramePair(video, this.fallbackCanvas);
      } else {
        ballBitmap = await captureFrame(video, this.fallbackCanvas);
      }
      const ballPromise = ballChannel.runFrame(ballBitmap, vw, vh, this.options.confThreshold);
      const playerPromise = playerBitmap
        ? runPlayersOnce(playerBitmap, vw, vh, this.options.confThreshold)
        : null;

      const [ballSettled, playerSettled] = await Promise.allSettled([
        ballPromise,
        ...(playerPromise ? [playerPromise] : []),
      ]);

      if (ballSettled.status === "rejected") {
        // Surface inference failures instead of silently looking like
        // "no ball found" forever.
        const msg = ballSettled.reason instanceof Error ? ballSettled.reason.message : String(ballSettled.reason);
        this.status = `Error inferencia: ${msg.slice(0, 90)}`;
        // If the ball worker timed out it has been discarded; reload it so
        // the next analyses can continue instead of staying stuck.
        if (!ballChannel.ready) void this.init().catch(() => undefined);
        return null;
      }
      const result = ballSettled.value;
      const persons =
        playerSettled?.status === "fulfilled" ? playerSettled.value.persons : undefined;

      const best = [...result.detections].sort((a, b) => b.score - a.score)[0];

      if (best && persons && persons.length > 0) {
        this.updatePossession(persons, best, currentTime);
      }

      if (best) {
        const sample: BallSample = {
          time: currentTime,
          x: best.x,
          y: best.y,
          score: best.score,
        };
        this.samples.push(sample);
        if (this.samples.length > 14) this.samples.shift();
        this.status = `Balón detectado (${Math.round(best.score * 100)}%)`;
      } else {
        this.pruneSamples(currentTime);
        if (this.samples.length === 0) {
          // Show the best ball score seen so users can tell a near-miss
          // (raise sensitivity) from a weak/absent detection.
          this.status = `Buscando balón… (máx. ${Math.round(result.maxBallConf * 100)}%)`;
        }
        return null;
      }

      this.pruneSamples(currentTime);
      const shot = this.detectShotTowardGoal();
      if (shot) {
        this.lastTriggerTime = currentTime;
        this.samples = [];
        return shot;
      }
      return null;
    } finally {
      this.inFlight = false;
    }
  }

  getPossession(): PossessionState {
    return {
      aSeconds: this.teamSeconds[0],
      bSeconds: this.teamSeconds[1],
      current: this.possessionTeam,
      colorA: this.centroidA ? [...this.centroidA] as [number, number, number] : null,
      colorB: this.centroidB ? [...this.centroidB] as [number, number, number] : null,
    };
  }

  /**
   * Assign the team of the player nearest the ball and accumulate
   * possession time. Teams are clusters of jersey (torso) colours seeded
   * online from the first dissimilar colours seen near the ball.
   */
  private updatePossession(
    persons: WorkerPerson[],
    ball: WorkerDetection,
    currentTime: number,
  ): void {
    // Accrue elapsed video time to the current team first: possession
    // persists through passes/loose balls until the other team confirms
    // control (hysteresis below).
    if (this.lastPossessionAt != null && this.possessionTeam != null) {
      const dt = clamp(currentTime - this.lastPossessionAt, 0, 5);
      this.teamSeconds[this.possessionTeam] += dt;
    }
    this.lastPossessionAt = currentTime;

    // Only plausible on-pitch players: not tiny specks, not huge foreground
    // figures (staff/photographers near the sideline camera, cut off at the
    // frame edges).
    const onPitch = persons.filter((p) => {
      const h = p.y2 - p.y1;
      const w = p.x2 - p.x1;
      return (
        h >= 0.07 &&
        h <= 0.5 &&
        w > 0 &&
        w <= 0.25 &&
        p.x1 > 0.01 &&
        p.x2 < 0.99 &&
        p.y2 <= 0.98
      );
    });
    if (onPitch.length === 0) return;

    // Player closest to the ball centre. Only that player's colour feeds
    // the team clusters, so centroids are seeded from players actually
    // involved with the ball rather than bystanders.
    let nearest: WorkerPerson | null = null;
    let bestDist = Infinity;
    for (const p of onPitch) {
      const dx = ball.x < p.x1 ? p.x1 - ball.x : ball.x > p.x2 ? ball.x - p.x2 : 0;
      const dy = ball.y < p.y1 ? p.y1 - ball.y : ball.y > p.y2 ? ball.y - p.y2 : 0;
      const dist = Math.hypot(dx, dy);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = p;
      }
    }
    if (!nearest || bestDist > 0.16) {
      this.pendingTeam = null;
      this.pendingCount = 0;
      return;
    }
    const candidate = this.teamOfColor(nearest.color);
    if (candidate === null) {
      this.pendingTeam = null;
      this.pendingCount = 0;
      return;
    }

    // Hysteresis: switching teams requires 2 consecutive candidate
    // analyses, but the first clear candidate assigns possession at once.
    if (this.possessionTeam === null && candidate !== null) {
      this.possessionTeam = candidate;
      this.pendingTeam = null;
      this.pendingCount = 0;
    } else if (candidate === null || candidate === this.possessionTeam) {
      this.pendingTeam = null;
      this.pendingCount = 0;
    } else if (candidate === this.pendingTeam) {
      this.pendingCount++;
      if (this.pendingCount >= 2) {
        this.possessionTeam = candidate;
        this.pendingTeam = null;
        this.pendingCount = 0;
      }
    } else {
      this.pendingTeam = candidate;
      this.pendingCount = 1;
    }
  }

  /** Map a jersey colour to team 0/1, seeding/updating centroids online. */
  private teamOfColor(color: [number, number, number]): 0 | 1 | null {
    if (!this.centroidA) {
      this.centroidA = [...color] as [number, number, number];
      return 0;
    }
    const distA = colorDistance(color, this.centroidA);
    if (!this.centroidB) {
      if (distA > 55) {
        this.centroidB = [...color] as [number, number, number];
        return 1;
      }
      this.updateCentroid("A", color);
      return 0;
    }
    const distB = colorDistance(color, this.centroidB);
    const team: 0 | 1 = distA <= distB ? 0 : 1;
    const best = Math.min(distA, distB);
    // Far from both centroids: referee/goalkeeper/other kit — no team.
    if (best > 90) return null;
    this.updateCentroid(team === 0 ? "A" : "B", color);
    return team;
  }

  private updateCentroid(which: "A" | "B", color: [number, number, number]): void {
    const c = which === "A" ? this.centroidA : this.centroidB;
    if (!c) return;
    const alpha = 0.08;
    c[0] += (color[0] - c[0]) * alpha;
    c[1] += (color[1] - c[1]) * alpha;
    c[2] += (color[2] - c[2]) * alpha;
  }

  private pruneSamples(currentTime: number): void {
    const maxAge = 4.0;
    this.samples = this.samples.filter((s) => currentTime - s.time <= maxAge);
  }

  private detectShotTowardGoal(): ShotEvent | null {
    if (this.samples.length < 2) return null;
    const first = this.samples[0];
    const last = this.samples[this.samples.length - 1];
    const dt = last!.time - first!.time;
    if (dt < 0.12 || dt > 4.0) return null;

    const dx = last!.x - first!.x;
    const dy = last!.y - first!.y;
    const vx = dx / dt; // normalized widths per second
    const vy = dy / dt;
    const speed = Math.sqrt(vx * vx + vy * vy);

    if (speed < this.options.minSpeed) return null;

    // Lateral TV: shots toward goal move strongly toward left or right edge.
    const towardLeftGoal = vx < -this.options.minSpeed * 0.7 && last!.x < 0.38;
    const towardRightGoal = vx > this.options.minSpeed * 0.7 && last!.x > 0.62;
    if (!towardLeftGoal && !towardRightGoal) return null;

    // Goal band vertically.
    const inGoalBand = last!.y > 0.15 && last!.y < 0.85;
    const startedOutsideGoalMouth = first!.x > 0.12 && first!.x < 0.88;
    if (!inGoalBand || !startedOutsideGoalMouth) return null;

    // Require enough horizontal travel to avoid jitter.
    if (Math.abs(dx) < 0.07) return null;
    // Must be predominantly horizontal toward goal.
    if (Math.abs(vx) < Math.abs(vy) * 0.55) return null;

    const confidence = clamp((speed - this.options.minSpeed) / Math.max(this.options.minSpeed, 0.01), 0.25, 0.99);
    const direction = towardLeftGoal ? "izquierda" : "derecha";
    return {
      time: last!.time,
      confidence,
      label: `Chute a puerta (auto, hacia portería ${direction})`,
    };
  }

  reset(): void {
    this.samples = [];
    this.lastTriggerTime = -Infinity;
    this.lastAnalysisAt = -1;
    this.teamSeconds = [0, 0];
    this.possessionTeam = null;
    this.pendingTeam = null;
    this.pendingCount = 0;
    this.centroidA = null;
    this.centroidB = null;
    this.lastPossessionAt = null;
    this.frameCounter = 0;
    if (ballChannel.ready) this.status = "Modelo listo (buscando balón...)";
  }
}

function colorDistance(
  a: [number, number, number],
  b: [number, number, number],
): number {
  const dr = a[0] - b[0];
  const dg = a[1] - b[1];
  const db = a[2] - b[2];
  return Math.sqrt(dr * dr + dg * dg + db * db);
}

/**
 * Snapshot the current video frame onto a canvas and derive two
 * independent ImageBitmaps from it (one per worker).
 */
async function captureFramePair(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
): Promise<[ImageBitmap, ImageBitmap]> {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2d context unavailable");
  ctx.drawImage(video, 0, 0);
  const first = await createImageBitmap(canvas);
  const second = await createImageBitmap(canvas);
  return [first, second];
}

/** Capture the current video frame as an ImageBitmap to send to a worker. */
async function captureFrame(
  video: HTMLVideoElement,
  fallbackCanvas: HTMLCanvasElement,
): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(video);
  } catch {
    fallbackCanvas.width = video.videoWidth;
    fallbackCanvas.height = video.videoHeight;
    const ctx = fallbackCanvas.getContext("2d");
    if (!ctx) throw new Error("Canvas 2d context unavailable");
    ctx.drawImage(video, 0, 0);
    return createImageBitmap(fallbackCanvas);
  }
}

export function createDetector(options?: { sensitivity?: number }): ShotDetector {
  const sensitivity = options?.sensitivity ?? 3.4;
  // Higher sensitivity => lower min speed / lower conf threshold.
  const minSpeed = clamp(1.6 - (sensitivity - 3.4) * 0.2, 0.6, 2.0);
  const confThreshold = clamp(0.42 - (sensitivity - 3.4) * 0.05, 0.15, 0.5);
  return new BallShotDetector({
    cooldownSeconds: 4,
    minSpeed,
    confThreshold,
  });
}
