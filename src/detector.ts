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
  /** Asigna la posesión a un equipo (0 = Equipo 1, 1 = Equipo 2) y cuenta el cambio. */
  setPossession?(team: 0 | 1, currentTime: number): void;
}

/** Accumulated ball possession by inferred team (jersey colour clusters). */
export interface PossessionState {
  aSeconds: number;
  bSeconds: number;
  /** Team currently in possession, or null if unknown/contested. */
  current: 0 | 1 | null;
  colorA: [number, number, number] | null;
  colorB: [number, number, number] | null;
  /** How many times each team gained possession (0 = Equipo 1, 1 = Equipo 2). */
  aChanges: number;
  bChanges: number;
  /** Video time of the last registered possession change, if any. */
  lastChangeAt: number | null;
  /** Listado de posesiones en orden cronológico. */
  segments: PossessionSegment[];
}

/** Un periodo continuo de posesión de un equipo (tiempos de vídeo en segundos). */
export interface PossessionSegment {
  team: 0 | 1;
  start: number;
  /** null mientras la posesión sigue en curso. */
  end: number | null;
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
    // Los modelos (~26 MB) y el WASM (~15 MB) se descargan la primera vez:
    // hay que dar margen a conexiones lentas antes de darlos por fallidos.
    let timeoutId: ReturnType<typeof setTimeout>;
    const timeout = new Promise<never>((_, reject) => {
      timeoutId = setTimeout(
        () => reject(new Error("Tiempo de espera cargando el modelo (>90 s)")),
        90000,
      );
    });
    this.loading = Promise.race([loadPromise, timeout])
      .catch((err: unknown) => {
        this.discard();
        throw err instanceof Error ? err : new Error(String(err));
      })
      .finally(() => clearTimeout(timeoutId));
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
// Persistente: recrear un worker por fotograma obligaba a recargar el modelo
// de jugadores (~13 MB) en cada análisis, dejando la detección bloqueada. Si
// se atasca, runFrame() descarta solo este canal y se recrea en la próxima.
const playerChannel = new WorkerChannel("players", 25000);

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
  private status = "Cargando modelos (balón y jugadores)...";
  private fallbackCanvas: HTMLCanvasElement;
  // Possession tracking (jersey-colour teams).
  private teamSeconds: [number, number] = [0, 0];
  private possessionTeam: 0 | 1 | null = null;
  private pendingTeam: 0 | 1 | null = null;
  private pendingCount = 0;
  /** possessionChanges[0] = veces que el Equipo 1 se quedó con el balón; [1] = Equipo 2. */
  private possessionChanges: [number, number] = [0, 0];
  private centroidA: [number, number, number] | null = null;
  private centroidB: [number, number, number] | null = null;
  private lastPossessionAt: number | null = null;
  private lastChangeAt: number | null = null;
  private badCalibrationFrames = 0;
  /** Última posición conocida del balón, para no perder la posesión en huecos de detección. */
  private lastBallPos: { x: number; y: number; time: number } | null = null;
  private segments: PossessionSegment[] = [];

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
    if (ballChannel.ready && playerChannel.ready) return;
    if (this.loading) return this.loading;
    this.loading = (async () => {
      try {
        this.status = "Cargando modelos locales (balón y jugadores)...";
        await Promise.all([ballChannel.load(), playerChannel.load()]);
        this.status = "Modelos listos (detectando...)";
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Error cargando modelo";
        this.status = `Error modelo: ${msg} · revisa conexión y reintenta`;
        // Permite reintentar al volver a pulsar "Iniciar detección".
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
    // Si el worker de jugadores se descartó tras un bloqueo, se recrea.
    if (!playerChannel.ready) {
      void playerChannel.load().catch(() => undefined);
    }
    // Backward seek/loop: forget stale timing and samples.
    if (currentTime < this.lastAnalysisAt - 0.5) {
      this.lastAnalysisAt = -1;
      this.samples = [];
      this.lastPossessionAt = null;
      this.lastBallPos = null;
      this.segments = this.segments.filter((s) => s.start <= currentTime);
    }
    // El tiempo de posesión avanza con el vídeo incluso durante el
    // enfriamiento de chutes o si un fotograma no se puede analizar.
    this.accruePossessionTime(currentTime);
    // Inference is expensive; throttle and serialize (one frame in flight).
    if (this.inFlight) return null;
    if (currentTime - this.lastAnalysisAt < 0.45) return null;
    if (!video.videoWidth || !video.videoHeight) return null;
    this.lastAnalysisAt = currentTime;
    this.inFlight = true;

    try {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      // Los jugadores se analizan en CADA muestra: el vídeo avanza mientras
      // se infiere, así que saltarse fotogramas deja huecos de varios
      // segundos donde los cambios de posesión pasan sin registrarse.
      const [ballBitmap, playerBitmap] = await captureFramePair(video, this.fallbackCanvas);
      const ballPromise = ballChannel.runFrame(ballBitmap, vw, vh, this.options.confThreshold);
      const playerPromise = playerChannel.ready
        ? playerChannel.runFrame(playerBitmap, vw, vh, 0.35)
        : (playerBitmap.close(), null);

      const [ballSettled, playerSettled] = await Promise.allSettled([
        ballPromise,
        ...(playerPromise ? [playerPromise] : []),
      ]);

      // Aunque falle el modelo del balón, el de jugadores puede habernos
      // dado la posesión: se aprovecha con la última posición conocida.
      const persons =
        playerSettled?.status === "fulfilled" ? playerSettled.value.persons : undefined;
      const result = ballSettled.status === "fulfilled" ? ballSettled.value : null;
      const best = result
        ? [...result.detections].sort((a, b) => b.score - a.score)[0]
        : undefined;

      if (best) {
        this.lastBallPos = { x: best.x, y: best.y, time: currentTime };
      }
      // Si el balón no se detecta, se reutiliza su última posición conocida
      // (hasta 3 s) para no interrumpir el seguimiento de la posesión.
      const ballForPossession =
        best ??
        (this.lastBallPos && currentTime - this.lastBallPos.time <= 3.0
          ? this.lastBallPos
          : null);
      if (ballForPossession && persons && persons.length > 0) {
        this.updatePossession(persons, ballForPossession, currentTime);
      }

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
          this.status = `Buscando balón… (máx. ${Math.round((result?.maxBallConf ?? 0) * 100)}%)`;
        }
        return null;
      }

      this.pruneSamples(currentTime);
      // El enfriamiento evita contar el mismo chute dos veces, pero no
      // detiene el seguimiento automático de la posesión.
      if (currentTime - this.lastTriggerTime < this.options.cooldownSeconds) return null;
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
      aChanges: this.possessionChanges[0],
      bChanges: this.possessionChanges[1],
      lastChangeAt: this.lastChangeAt,
      segments: this.segments.map((s) => ({ ...s })),
    };
  }

  /** Acumula el tiempo transcurrido al equipo que tenía la posesión. */
  private accruePossessionTime(currentTime: number): void {
    if (this.lastPossessionAt != null && this.possessionTeam != null) {
      const dt = clamp(currentTime - this.lastPossessionAt, 0, 15);
      this.teamSeconds[this.possessionTeam] += dt;
      const current = this.segments[this.segments.length - 1];
      if (current && current.end === null) current.end = currentTime;
    }
    this.lastPossessionAt = currentTime;
  }

  /** Abre un nuevo tramo de posesión, cerrando el anterior si estaba abierto. */
  private startPossessionSegment(team: 0 | 1, startTime: number): void {
    const current = this.segments[this.segments.length - 1];
    if (current && current.end === null) current.end = Math.max(startTime, current.start);
    this.segments.push({ team, start: startTime, end: null });
  }

  /**
   * Corrección manual opcional: asigna la posesión a un equipo y cuenta el
   * cambio solo cuando el equipo realmente cambia.
   */
  setPossession(team: 0 | 1, currentTime: number): void {
    this.accruePossessionTime(currentTime);
    if (this.possessionTeam !== null && this.possessionTeam !== team) {
      this.commitPossessionChange(team, currentTime);
    } else if (this.possessionTeam === null) {
      this.possessionTeam = team;
      this.startPossessionSegment(team, currentTime);
    }
    this.pendingTeam = null;
    this.pendingCount = 0;
  }

  /** Registra un cambio de equipo en el contador y en el listado. */
  private commitPossessionChange(team: 0 | 1, currentTime: number): void {
    this.possessionChanges[team] += 1;
    this.possessionTeam = team;
    this.lastChangeAt = currentTime;
    this.startPossessionSegment(team, currentTime);
    this.pendingTeam = null;
    this.pendingCount = 0;
  }

  /**
   * Detecta automáticamente la posesión en cada muestra: calibra los dos
   * colores de equipo con todos los jugadores visibles, toma al jugador más
   * cercano al balón y registra el cambio de equipo con anti-parpadeo.
   */
  private updatePossession(
    persons: WorkerPerson[],
    ball: { x: number; y: number },
    currentTime: number,
  ): void {
    // Filtro permisivo para planos generales: jugadores pequeños o cerca de
    // los bordes también cuentan.
    const onPitch = persons.filter((p) => {
      const h = p.y2 - p.y1;
      const w = p.x2 - p.x1;
      return (
        h >= 0.035 &&
        h <= 0.65 &&
        w > 0 &&
        w <= 0.32 &&
        p.x1 > -0.02 &&
        p.x2 < 1.02 &&
        p.y2 <= 1.02
      );
    });
    if (onPitch.length === 0) return;

    this.calibrateTeams(onPitch.map((p) => p.color));

    // Distancia al jugador más cercano: se mide al rectángulo y al centro,
    // porque el balón a los pies suele caer justo fuera de la caja.
    let nearest: WorkerPerson | null = null;
    let bestDist = Infinity;
    for (const p of onPitch) {
      const dx = ball.x < p.x1 ? p.x1 - ball.x : ball.x > p.x2 ? ball.x - p.x2 : 0;
      const dy = ball.y < p.y1 ? p.y1 - ball.y : ball.y > p.y2 ? ball.y - p.y2 : 0;
      const boxDist = Math.hypot(dx, dy);
      const centerDist = Math.hypot(
        ball.x - (p.x1 + p.x2) / 2,
        ball.y - (p.y1 + p.y2) / 2,
      );
      const dist = Math.min(boxDist, centerDist * 0.7);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = p;
      }
    }
    if (!nearest || bestDist > 0.25) return;
    const candidate = this.teamOfColor(nearest.color);
    if (candidate === null) return;

    // Anti-parpadeo por tiempo de vídeo (no por número de muestras):
    // fuera de la ventana de rebote, la primera muestra fiable registra el
    // cambio enseguida para no perder posesiones cortas; justo después de un
    // cambio se piden 2 muestras del mismo equipo para evitar falsos cambios.
    if (this.possessionTeam === null) {
      this.possessionTeam = candidate;
      this.startPossessionSegment(candidate, currentTime);
      this.pendingTeam = null;
      this.pendingCount = 0;
      return;
    }
    if (candidate === this.possessionTeam) {
      this.pendingTeam = null;
      this.pendingCount = 0;
      return;
    }
    if (this.lastChangeAt === null || currentTime - this.lastChangeAt >= 1.5) {
      this.commitPossessionChange(candidate, currentTime);
      return;
    }
    if (candidate === this.pendingTeam) {
      this.pendingCount++;
      if (this.pendingCount >= 2) {
        this.commitPossessionChange(candidate, currentTime);
      }
    } else {
      this.pendingTeam = candidate;
      this.pendingCount = 1;
    }
  }

  /**
   * Calibra los dos colores de camiseta a partir de todos los jugadores
   * visibles: siembra con el par más distante, refina con k-means y
   * re-siembra si los centroides quedaron mal situados.
   */
  private calibrateTeams(colors: [number, number, number][]): void {
    if (colors.length === 0) return;
    if (!this.centroidA || !this.centroidB) {
      this.reseedTeams(colors);
      return;
    }

    let sumA: [number, number, number] = [0, 0, 0];
    let sumB: [number, number, number] = [0, 0, 0];
    let nA = 0;
    let nB = 0;
    for (const c of colors) {
      const dA = colorDistance(c, this.centroidA);
      const dB = colorDistance(c, this.centroidB);
      if (Math.min(dA, dB) > 115) continue; // árbitro / portero / otro kit
      if (dA <= dB) {
        sumA[0] += c[0];
        sumA[1] += c[1];
        sumA[2] += c[2];
        nA++;
      } else {
        sumB[0] += c[0];
        sumB[1] += c[1];
        sumB[2] += c[2];
        nB++;
      }
    }
    // Solo si durante varios análisis seguidos casi todos los jugadores
    // caen en un solo grupo se considera que la calibración era errónea:
    // en planos cerrados puede verse temporalmente un solo equipo y no
    // conviene borrar la posesión por un fotograma aislado.
    if (colors.length >= 6 && Math.min(nA, nB) < colors.length * 0.08) {
      this.badCalibrationFrames++;
      if (this.badCalibrationFrames >= 4) {
        this.reseedTeams(colors);
        this.possessionTeam = null;
        this.pendingTeam = null;
        this.pendingCount = 0;
        this.badCalibrationFrames = 0;
        return;
      }
    } else {
      this.badCalibrationFrames = 0;
    }
    if (nA > 0) this.updateCentroid("A", [sumA[0] / nA, sumA[1] / nA, sumA[2] / nA]);
    if (nB > 0) this.updateCentroid("B", [sumB[0] / nB, sumB[1] / nB, sumB[2] / nB]);
  }

  /**
   * Siembra los dos equipos con k-means sobre todos los jugadores visibles:
   * parte del par más separado y converge a los dos grupos mayoritarios,
   * evitando que un árbitro o portero de color atípico ocupe un centroide.
   */
  private reseedTeams(colors: [number, number, number][]): void {
    let bestPair: [[number, number, number], [number, number, number]] | null = null;
    let maxDist = 0;
    for (let i = 0; i < colors.length; i++) {
      for (let j = i + 1; j < colors.length; j++) {
        const d = colorDistance(colors[i]!, colors[j]!);
        if (d > maxDist) {
          maxDist = d;
          bestPair = [colors[i]!, colors[j]!];
        }
      }
    }
    if (!bestPair) return;
    let a: [number, number, number] = [...bestPair[0]] as [number, number, number];
    let b: [number, number, number] = [...bestPair[1]] as [number, number, number];
    for (let iter = 0; iter < 4; iter++) {
      let sumA: [number, number, number] = [0, 0, 0];
      let sumB: [number, number, number] = [0, 0, 0];
      let nA = 0;
      let nB = 0;
      for (const c of colors) {
        if (colorDistance(c, a) <= colorDistance(c, b)) {
          sumA[0] += c[0];
          sumA[1] += c[1];
          sumA[2] += c[2];
          nA++;
        } else {
          sumB[0] += c[0];
          sumB[1] += c[1];
          sumB[2] += c[2];
          nB++;
        }
      }
      if (nA === 0 || nB === 0) break;
      a = [sumA[0] / nA, sumA[1] / nA, sumA[2] / nA];
      b = [sumB[0] / nB, sumB[1] / nB, sumB[2] / nB];
    }
    // Aún no hay dos kits suficientemente diferenciados en pantalla.
    if (colorDistance(a, b) < 30) return;
    this.centroidA = a;
    this.centroidB = b;
  }

  /** Asigna un color de camiseta a uno de los dos equipos calibrados. */
  private teamOfColor(color: [number, number, number]): 0 | 1 | null {
    if (!this.centroidA || !this.centroidB) return null;
    const distA = colorDistance(color, this.centroidA);
    const distB = colorDistance(color, this.centroidB);
    if (Math.min(distA, distB) > 115) return null;
    return distA <= distB ? 0 : 1;
  }

  private updateCentroid(which: "A" | "B", color: [number, number, number]): void {
    const c = which === "A" ? this.centroidA : this.centroidB;
    if (!c) return;
    const alpha = 0.15;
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
    this.possessionChanges = [0, 0];
    this.possessionTeam = null;
    this.pendingTeam = null;
    this.pendingCount = 0;
    this.centroidA = null;
    this.centroidB = null;
    this.lastPossessionAt = null;
    this.lastChangeAt = null;
    this.badCalibrationFrames = 0;
    this.lastBallPos = null;
    this.segments = [];
    if (ballChannel.ready && playerChannel.ready) {
      this.status = "Modelos listos (detectando...)";
    }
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
