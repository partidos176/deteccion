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
  /**
   * Fija los colores de camiseta de cada equipo (RGB 0..255). Con `null` en
   * ambos vuelve a la calibración automática.
   */
  setTeamColors?(a: [number, number, number] | null, b: [number, number, number] | null): void;
  /** Intercambia las etiquetas Equipo 1 y Equipo 2 (colores y estadísticas). */
  swapTeams?(): void;
  /** Último diagnóstico de detección, para ajustar colores y umbrales. */
  getDebug?(): DetectorDebug;
  /** Actualiza la sensibilidad sin reiniciar el seguimiento ni las estadísticas. */
  setSensitivity?(sensitivity: number): void;
  /** Notifica un salto en el vídeo para no acreditar tiempo de posesión ficticio. */
  onSeek?(currentTime: number): void;
}

/** Accumulated ball possession by inferred team (jersey colour clusters). */
export interface PossessionState {
  aSeconds: number;
  bSeconds: number;
  /** Tiempo de balón neutro (sin equipo en posesión). */
  neutralSeconds: number;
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

/** Marca de versión visible en el diagnóstico para confirmar qué build se está ejecutando. */
export const DETECTOR_VERSION = "v8";

export interface DetectorDebug {
  version: string;
  ballConf: number;
  players: number;
  nearestDist: number | null;
  candidate: 0 | 1 | null;
  reason: string;
  ballPos: { x: number; y: number } | null;
  nearest: { x: number; y: number; w: number; h: number; color: [number, number, number] } | null;
  /** Separación en segundos de vídeo entre las dos últimas muestras del balón. */
  sampleDt: number | null;
  /** Colores de camiseta calibrados para cada equipo, si los hay. */
  colors: { a: [number, number, number]; b: [number, number, number] } | null;
}

// ---------------------------------------------------------------------------
// Possession tuning
// ---------------------------------------------------------------------------
/** Distancia máxima (normalizada) del balón al jugador, proporcional a su altura en pantalla. */
const POSSESSION_DIST_FACTOR = 1.7;
const POSSESSION_MIN_DIST = 0.055;
const POSSESSION_MAX_DIST = 0.25;
/** Margen sobre el rectángulo de los jugadores para considerar que el balón sigue en el terreno. */
const PITCH_MARGIN_X = 0.06;
const PITCH_MARGIN_Y = 0.15;
/** Antigüedad máxima de la última posición del balón para seguir evaluando posesión. */
const POSSESSION_BALL_MAX_AGE = 0.9;
/** Tiempo mínimo de evidencia antes de confirmar un cambio de estado. */
const POSSESSION_CONFIRM_SECONDS = 1.4;
/** Distancia máxima de color de camiseta (cromática + luminancia). */
const TEAM_COLOR_MAX_DIST = 140;
/** Colores fijos de este partido (Equipo 1 blanco, Equipo 2 azul marino). */
export const DEFAULT_TEAM_A: [number, number, number] = [255, 255, 255];
export const DEFAULT_TEAM_B: [number, number, number] = [14, 3, 94];
/** Ventana reciente (s de vídeo) usada para medir la velocidad del disparo. */
const SHOT_WINDOW_SECONDS = 1.2;
/** Máximo salto de tiempo de vídeo acreditado entre dos análisis consecutivos. */
const MAX_TIME_STEP_SECONDS = 6;

// ---------------------------------------------------------------------------
// Detection workers: ball (1088 px) and players (640 px) run in separate
// workers with specialised models, so inference happens off the main thread
// and both run in parallel. A wedged worker can be discarded and recreated.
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
    private frameTimeoutMs: number = 25000,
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
    // Los modelos y el WASM (~15 MB) se descargan la primera vez:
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

  runFrame(bitmap: ImageBitmap, videoW: number, videoH: number): Promise<FrameResult> {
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
    this.worker.postMessage({ type: "frame", id, bitmap, videoW, videoH }, [bitmap]);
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
const playerChannel = new WorkerChannel("players", 25000);

/**
 * Ball detector: specialised YOLO11 ball (1088 px) and football player
 * (640 px) ONNX models run in Web Workers (see ball.worker.ts); this class
 * tracks the ball trajectory and team possession on the main thread.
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
  // Possession tracking (jersey-colour teams; null = balón neutro).
  private teamSeconds: [number, number] = [0, 0];
  private totalAccrued = 0;
  private possessionTeam: 0 | 1 | null = null;
  /** Evidencia reciente de estado (ventana deslizante, tolera huecos de balón). */
  private evidence: { time: number; candidate: 0 | 1 | null }[] = [];
  /** possessionChanges[0] = veces que el Equipo 1 se quedó con el balón; [1] = Equipo 2. */
  private possessionChanges: [number, number] = [0, 0];
  private centroidA: [number, number, number] | null = [...DEFAULT_TEAM_A] as [number, number, number];
  private centroidB: [number, number, number] | null = [...DEFAULT_TEAM_B] as [number, number, number];
  /** Historial reciente de colores de camiseta para recalibrar los dos equipos. */
  private colorHistory: [number, number, number][] = [];
  private lastCalibrationAt = -Infinity;
  private manualColors = true;
  private lastPossessionAt: number | null = null;
  private lastChangeAt: number | null = null;
  private badCalibrationFrames = 0;
  /** Última posición conocida del balón, para no perder la posesión en huecos de detección. */
  private lastBallPos: { x: number; y: number; time: number } | null = null;
  /** Posiciones fijas detectadas repetidamente (logos/marcas de agua del vídeo). */
  private staticSpots: {
    x: number;
    y: number;
    firstSeen: number;
    lastSeen: number;
    samples: number;
  }[] = [];
  private ignoredSpots: { x: number; y: number }[] = [];

  /** Umbral de tolerancia para considerar que dos posiciones de balón son la misma (norma euclidiana normalizada). */
  private SPOT_MATCH_DIST = 0.06;
  /** Muestras en el mismo lugar, repartidas en el tiempo, para considerarlo un punto estático. */
  private SPOT_SAMPLES_THRESHOLD = 4;
  private SPOT_MIN_SPAN_SECONDS = 2.5;
  private SPOT_MAX_AGE_SECONDS = 8;
  private SPOT_MAX_IGNORED = 12;
  /** Posición conocida del logo "SP" en la esquina superior derecha del vídeo (normalizada). */
  private SPOT_LOGO_POS = { x: 0.96, y: 0.05 };
  /** Tolerancia para coincidir con el logo SP (radio normalizado). */
  private SPOT_LOGO_RADIUS = 0.03;
  private segments: PossessionSegment[] = [];
  private debug: DetectorDebug = {
    version: DETECTOR_VERSION,
    ballConf: 0,
    players: 0,
    nearestDist: null,
    candidate: null,
    reason: "sin analizar",
    ballPos: null,
    nearest: null,
    sampleDt: null,
    colors: null,
  };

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

  getDebug(): DetectorDebug {
    return { ...this.debug };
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
      this.staticSpots = [];
      this.lastChangeAt = null;
      this.clearPending();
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
      this.fallbackCanvas.width = vw;
      this.fallbackCanvas.height = vh;
      const fallbackCtx = this.fallbackCanvas.getContext("2d");
      if (!fallbackCtx) throw new Error("Canvas 2d context unavailable");
      fallbackCtx.drawImage(video, 0, 0);
      const ballBitmap = await createImageBitmap(this.fallbackCanvas);
      let result: FrameResult | null = null;
      let ballError: string | null = null;
      try {
        result = await ballChannel.runFrame(ballBitmap, vw, vh);
      } catch (err) {
        ballError = err instanceof Error ? err.message : String(err);
      }
      // Umbral de confianza y filtro de logos/marcas de agua.
      const candidates = (result?.detections ?? []).filter(
        (d) => d.score >= this.options.confThreshold && !this.isIgnoredSpot(d.x, d.y),
      );
      const rawBest = [...candidates].sort((a, b) => b.score - a.score)[0];

      // Una sola inferencia de jugadores: cuando hay balón, se recorta un
      // 40 % del fotograma a su alrededor (jugadores ~2,5× más grandes en la
      // entrada de 640 px), lo que rescata al portador en planos abiertos.
      let persons: WorkerPerson[] | undefined;
      if (playerChannel.ready) {
        try {
          const frame =
            rawBest != null
              ? await captureBallCrop(video, rawBest.x, rawBest.y, vw, vh)
              : await captureFullFrame(video);
          const playerResult = await playerChannel.runFrame(
            frame.bitmap,
            frame.sw,
            frame.sh,
          );
          persons = mapCropPersons(playerResult.persons ?? [], frame, vw, vh);
        } catch {
          persons = undefined;
        }
      }
      // Descarta detecciones fuera del terreno (gradas/publicidad) usando
      // como referencia los jugadores visibles.
      const freshDetections = candidates.filter((d) =>
        this.ballOnPitch(d.x, d.y, persons),
      );
      const best = [...freshDetections].sort((a, b) => b.score - a.score)[0];

      if (best) {
        this.lastBallPos = { x: best.x, y: best.y, time: currentTime };
      }
      // Si el balón no se detecta, se tolera una posición reciente (pocos
      // ms) pero no se inventa posesión cuando el balón lleva tiempo fuera
      // de detección: eso dejaría el balón asignado al equipo anterior.
      const ballForPossession =
        best ??
        (this.lastBallPos && currentTime - this.lastBallPos.time <= POSSESSION_BALL_MAX_AGE
          ? this.lastBallPos
          : null);
      // Aprende posiciones estáticas de todas las candidatas, salvo las que
      // están junto a un jugador (podría ser el balón parado a sus pies).
      for (const d of freshDetections) {
        this.trackStaticSpots(d.x, d.y, currentTime, this.hasPlayerNear(persons, d.x, d.y));
      }

      const nearest =
        ballForPossession && persons && persons.length > 0
          ? this.nearestPlayer(persons, ballForPossession, currentTime)
          : null;
      const playerH = nearest ? nearest.person.y2 - nearest.person.y1 : 0;
      const maxDist = nearest ? this.possessionRadius(nearest.person) : 0;
      let candidate: 0 | 1 | null = null;
      let reason = "balón fuera de detección";
      if (ballForPossession && persons && persons.length > 0) {
        if (!nearest) reason = "sin jugadores en el campo";
        else if (nearest.dist > maxDist) reason = `balón lejos (${nearest.dist.toFixed(3)} > ${maxDist.toFixed(3)})`;
        else if (nearest.team === null) {
          reason = `color no coincide (${nearest.person.color.map(Math.round).join(",")})`;
        } else {
          candidate = nearest.team;
          reason = `jugador Equipo ${candidate === 0 ? 1 : 2}`;
        }
      } else if (ballForPossession) {
        reason = "sin jugadores detectados";
      }
      this.debug = {
        version: DETECTOR_VERSION,
        ballConf: result?.maxBallConf ?? 0,
        players: this.pitchPlayers(persons).length,
        nearestDist: nearest ? nearest.dist : null,
        candidate,
        reason,
        ballPos: ballForPossession ? { x: ballForPossession.x, y: ballForPossession.y } : null,
        nearest: nearest
          ? {
              x: (nearest.person.x1 + nearest.person.x2) / 2,
              y: (nearest.person.y1 + nearest.person.y2) / 2,
              w: nearest.person.x2 - nearest.person.x1,
              h: playerH,
              color: nearest.person.color,
            }
          : null,
        sampleDt:
          this.samples.length >= 2
            ? this.samples[this.samples.length - 1]!.time - this.samples[0]!.time
            : null,
        colors:
          this.centroidA && this.centroidB
            ? { a: [...this.centroidA], b: [...this.centroidB] }
            : null,
      };
      this.updatePossession(candidate, currentTime);

      if (ballError !== null) {
        this.status = `Error inferencia: ${ballError.slice(0, 90)}`;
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
      neutralSeconds: Math.max(0, this.totalAccrued - this.teamSeconds[0] - this.teamSeconds[1]),
      current: this.possessionTeam,
      colorA: this.centroidA ? [...this.centroidA] as [number, number, number] : null,
      colorB: this.centroidB ? [...this.centroidB] as [number, number, number] : null,
      aChanges: this.possessionChanges[0],
      bChanges: this.possessionChanges[1],
      lastChangeAt: this.lastChangeAt,
      segments: this.segments.map((s) => ({ ...s })),
    };
  }

  /** Acumula el tiempo transcurrido al equipo que tenía la posesión (o a neutro). */
  private accruePossessionTime(currentTime: number): void {
    if (this.lastPossessionAt != null) {
      const dt = clamp(currentTime - this.lastPossessionAt, 0, MAX_TIME_STEP_SECONDS);
      this.totalAccrued += dt;
      if (this.possessionTeam != null) {
        this.teamSeconds[this.possessionTeam] += dt;
        const current = this.segments[this.segments.length - 1];
        if (current && current.end === null) current.end = currentTime;
      }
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
    this.clearPending();
  }

  /** Fija los colores de los equipos o vuelve a la calibración automática. */
  setTeamColors(
    a: [number, number, number] | null,
    b: [number, number, number] | null,
  ): void {
    if (a && b) {
      this.manualColors = true;
      this.centroidA = [...a] as [number, number, number];
      this.centroidB = [...b] as [number, number, number];
      this.colorHistory = [];
      this.badCalibrationFrames = 0;
      this.clearPending();
    } else {
      this.manualColors = false;
      this.centroidA = null;
      this.centroidB = null;
      this.colorHistory = [];
      this.lastCalibrationAt = -Infinity;
      this.possessionTeam = null;
      this.badCalibrationFrames = 0;
      this.clearPending();
    }
  }

  /** Intercambia Equipo 1 y Equipo 2 (colores definidos, tiempos, cambios y tramos). */
  swapTeams(): void {
    const swapColor = (c: [number, number, number] | null) =>
      c ? ([...c] as [number, number, number]) : null;
    const oldA = swapColor(this.centroidA);
    this.centroidA = swapColor(this.centroidB);
    this.centroidB = oldA;

    const s = this.teamSeconds;
    this.teamSeconds = [s[1], s[0]];
    const ch = this.possessionChanges;
    this.possessionChanges = [ch[1], ch[0]];
    if (this.possessionTeam !== null) this.possessionTeam = this.possessionTeam === 0 ? 1 : 0;
    for (const e of this.evidence) {
      if (e.candidate !== null) e.candidate = e.candidate === 0 ? 1 : 0;
    }
    for (const seg of this.segments) seg.team = seg.team === 0 ? 1 : 0;
  }

  /** Registra un cambio de equipo en el contador y en el listado. */
  private commitPossessionChange(team: 0 | 1, currentTime: number): void {
    this.possessionChanges[team] += 1;
    this.possessionTeam = team;
    this.lastChangeAt = currentTime;
    this.startPossessionSegment(team, currentTime);
    this.clearPending();
  }

  private clearPending(): void {
    this.evidence = [];
  }

  /**
   * Deshace el tiempo acreditado al equipo anterior desde `until` en adelante,
   * para que los cambios de estado se registren en el momento en que empezó
   * la evidencia y no al final de la ventana de confirmación.
   */
  private revertPossessionTime(until: number): void {
    if (this.lastPossessionAt == null || this.possessionTeam == null) return;
    const dt = clamp(this.lastPossessionAt - until, 0, MAX_TIME_STEP_SECONDS);
    this.teamSeconds[this.possessionTeam] = Math.max(
      0,
      this.teamSeconds[this.possessionTeam] - dt,
    );
    const current = this.segments[this.segments.length - 1];
    if (current && current.end !== null) {
      current.end = Math.max(until, current.start);
    }
    this.lastPossessionAt = until;
  }

  /** Filtro permisivo para planos generales: jugadores pequeños o cerca de los bordes también cuentan. */
  private pitchPlayers(persons: WorkerPerson[] | undefined): WorkerPerson[] {
    return (persons ?? []).filter((p) => {
      const h = p.y2 - p.y1;
      const w = p.x2 - p.x1;
      return (
        h >= 0.025 &&
        h <= 0.65 &&
        w > 0 &&
        w <= 0.32 &&
        p.x1 > -0.02 &&
        p.x2 < 1.02 &&
        p.y2 <= 1.02
      );
    });
  }

  /** Indica si una detección cae sobre (o junto a) un jugador en el campo. */
  private hasPlayerNear(persons: WorkerPerson[] | undefined, x: number, y: number): boolean {
    const margin = 0.04;
    return this.pitchPlayers(persons).some(
      (p) => x >= p.x1 - margin && x <= p.x2 + margin && y >= p.y1 - margin && y <= p.y2 + margin,
    );
  }

  /** Radio de control de posesión, proporcional a la altura del jugador en pantalla. */
  private possessionRadius(p: WorkerPerson): number {
    return clamp((p.y2 - p.y1) * POSSESSION_DIST_FACTOR, POSSESSION_MIN_DIST, POSSESSION_MAX_DIST);
  }

  /**
   * Comprueba si una detección del balón cae dentro del entorno de los
   * jugadores en el campo; rechaza falsos positivos en gradas o publicidad.
   * Sin suficientes jugadores de referencia no se descarta nada.
   */
  private ballOnPitch(
    x: number,
    y: number,
    persons: WorkerPerson[] | undefined,
  ): boolean {
    const onPitch = this.pitchPlayers(persons);
    if (onPitch.length < 3) return true;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const p of onPitch) {
      minX = Math.min(minX, p.x1);
      maxX = Math.max(maxX, p.x2);
      minY = Math.min(minY, p.y1);
      maxY = Math.max(maxY, p.y2);
    }
    return (
      x >= minX - PITCH_MARGIN_X &&
      x <= maxX + PITCH_MARGIN_X &&
      y >= minY - PITCH_MARGIN_Y &&
      y <= maxY + PITCH_MARGIN_Y
    );
  }

  /**
   * Devuelve el jugador más cercano al balón y su equipo. Si el más cercano
   * no viste ninguno de los dos colores calibrados (árbitro, portero, sombra),
   * se prefiere el jugador de equipo más cercano siempre que no esté
   * claramente más lejos.
   */
  private nearestPlayer(
    persons: WorkerPerson[],
    ball: { x: number; y: number },
    currentTime: number,
  ): { person: WorkerPerson; dist: number; team: 0 | 1 | null } | null {
    const onPitch = this.pitchPlayers(persons);
    if (onPitch.length === 0) return null;

    this.calibrateTeams(onPitch.map((p) => p.color), currentTime);

    // Se combina distancia a los pies (parte baja de la caja) y al
    // rectángulo. Un defensor que solapa el balón en 2D sin tenerlo no debe
    // ganar por distancia 0 al rectángulo: el peso de los pies decide.
    // Además se da una pequeña inercia al equipo que ya tenía la posesión para
    // que un marcador pegado no le robe el balón al portador en cada muestra.
    const ranked = onPitch
      .map((person) => {
        const dx = ball.x < person.x1 ? person.x1 - ball.x : ball.x > person.x2 ? ball.x - person.x2 : 0;
        const dy = ball.y < person.y1 ? person.y1 - ball.y : ball.y > person.y2 ? ball.y - person.y2 : 0;
        const boxDist = Math.hypot(dx, dy);
        const h = person.y2 - person.y1;
        const feetDist = Math.hypot(
          ball.x - (person.x1 + person.x2) / 2,
          ball.y - (person.y2 - h * 0.12),
        );
        const baseDist = feetDist * 0.7 + boxDist * 0.3;
        const team = this.teamOfColor(person.color);
        const bias =
          team !== null && this.possessionTeam !== null && team !== this.possessionTeam
            ? 0.015
            : 0;
        return { person, baseDist, score: baseDist + bias, team };
      })
      .sort((a, b) => a.score - b.score);

    const closest = ranked[0]!;
    for (const candidate of ranked) {
      if (candidate.baseDist > this.possessionRadius(candidate.person)) break;
      if (candidate.score > closest.score + 0.03) break;
      if (candidate.team !== null) {
        return { person: candidate.person, dist: candidate.baseDist, team: candidate.team };
      }
    }
    return { person: closest.person, dist: closest.baseDist, team: closest.team };
  }

  /**
   * Actualiza el estado de posesión a partir de la muestra actual.
   * `candidate` es 0/1 si un jugador tiene el balón, o null si el balón está
   * suelto / no es de ningún equipo (estado neutro, que no suma tiempo a nadie).
   */
  private updatePossession(candidate: 0 | 1 | null, currentTime: number): void {
    this.evidence.push({ time: currentTime, candidate });
    this.evidence = this.evidence.filter((e) => currentTime - e.time <= 2.5);
    if (candidate === this.possessionTeam) {
      this.clearPending();
      return;
    }
    const votes = this.evidence.filter((e) => e.candidate === candidate);
    const firstAt = votes[0]?.time;
    const span = firstAt !== undefined ? currentTime - firstAt : 0;

    // Anti-parpadeo con evidencia en ventana deslizante: no exige muestras
    // consecutivas, así que un cambio de equipo con huecos de detección del
    // balón (p. ej. Equipo 2 → sin balón → Equipo 1) sí se confirma.
    const firstPossession =
      this.possessionTeam === null && this.lastChangeAt === null && candidate !== null;
    const confirmed =
      firstPossession ||
      (votes.length >= 2 &&
        (votes.length >= this.evidence.length * 0.6 ||
          span >= POSSESSION_CONFIRM_SECONDS));
    if (!confirmed) return;

    // Se backdatea al inicio de la evidencia para no acreditar de más al
    // equipo anterior mientras se confirmaba el cambio.
    const effectiveTime = firstAt ?? currentTime;
    this.revertPossessionTime(effectiveTime);
    if (candidate === null) {
      this.possessionTeam = null;
      this.lastChangeAt = effectiveTime;
    } else {
      this.commitPossessionChange(candidate, effectiveTime);
    }
  }

  /**
   * Calibra los dos colores de camiseta con un historial reciente de jugadores
   * visibles: si al principio solo aparecía un equipo, la recalibración
   * descubre el segundo en cuanto entra en pantalla.
   */
  private calibrateTeams(
    colors: [number, number, number][],
    currentTime: number,
  ): void {
    if (colors.length === 0 || this.manualColors) return;
    this.colorHistory.push(...colors);
    if (this.colorHistory.length > 160) {
      this.colorHistory.splice(0, this.colorHistory.length - 160);
    }
    if (!this.centroidA || !this.centroidB) {
      this.reseedTeams(this.colorHistory);
      this.lastCalibrationAt = currentTime;
      return;
    }

    // Los dos centroides casi idénticos significan que se fijaron en dos
    // tonos del mismo kit: se re-siembra de inmediato con el historial.
    if (colorDistance(this.centroidA, this.centroidB) < 25) {
      this.reseedTeams(this.colorHistory);
      this.lastCalibrationAt = currentTime;
      return;
    }

    // Cada ~2 s se comprueba si otro par de centroides explica mejor todos
    // los colores vistos (p. ej. aparece el segundo equipo). Se alinean con
    // los actuales para no intercambiar Equipo 1 y Equipo 2.
    if (currentTime - this.lastCalibrationAt >= 2.0 && this.colorHistory.length >= 6) {
      this.lastCalibrationAt = currentTime;
      const currentCoverage = this.coverage(this.centroidA, this.centroidB);
      const candidate = this.computeTeamCentroids(this.colorHistory);
      if (candidate) {
        const [a, b] = this.alignCentroids(candidate[0], candidate[1]);
        if (this.coverage(a, b) > currentCoverage + 0.08) {
          this.centroidA = a;
          this.centroidB = b;
          this.possessionTeam = null;
          this.clearPending();
          this.badCalibrationFrames = 0;
          return;
        }
      }
    }

    const groupA: [number, number, number][] = [];
    const groupB: [number, number, number][] = [];
    for (const c of colors) {
      const dA = colorDistance(c, this.centroidA);
      const dB = colorDistance(c, this.centroidB);
      if (Math.min(dA, dB) > 115) continue; // árbitro / portero / otro kit
      (dA <= dB ? groupA : groupB).push(c);
    }
    const nA = groupA.length;
    const nB = groupB.length;
    // Si muchos jugadores visibles no encajan con ningún centroide durante
    // varios análisis, la calibración era errónea: se re-siembra.
    const unmatched = colors.length - nA - nB;
    if (colors.length >= 4 && (unmatched >= colors.length * 0.35 || Math.min(nA, nB) < colors.length * 0.08)) {
      this.badCalibrationFrames++;
      if (this.badCalibrationFrames >= 3) {
        this.reseedTeams(this.colorHistory);
        this.possessionTeam = null;
        this.clearPending();
        this.badCalibrationFrames = 0;
        return;
      }
    } else {
      this.badCalibrationFrames = 0;
    }
    // La mediana resiste mejor que la media un jugador mal recortado o iluminado.
    if (nA > 0) this.updateCentroid("A", channelMedian(groupA));
    if (nB > 0) this.updateCentroid("B", channelMedian(groupB));
  }

  /** Fracción del historial que coincide con alguno de los dos centroides. */
  private coverage(
    a: [number, number, number],
    b: [number, number, number],
  ): number {
    if (this.colorHistory.length === 0) return 0;
    let covered = 0;
    for (const c of this.colorHistory) {
      if (Math.min(colorDistance(c, a, 0.45), colorDistance(c, b, 0.45)) <= TEAM_COLOR_MAX_DIST) covered++;
    }
    return covered / this.colorHistory.length;
  }

  /** Mantiene la etiqueta Equipo 1/2 al adoptar un par de centroides nuevo. */
  private alignCentroids(
    a: [number, number, number],
    b: [number, number, number],
  ): [[number, number, number], [number, number, number]] {
    const refA = this.centroidA;
    const refB = this.centroidB;
    if (!refA || !refB) return [a, b];
    const same = colorDistance(a, refA) + colorDistance(b, refB);
    const swapped = colorDistance(a, refB) + colorDistance(b, refA);
    return swapped < same ? [b, a] : [a, b];
  }

  /** Siembra los dos equipos con k-means sobre el historial de colores. */
  private reseedTeams(colors: [number, number, number][]): void {
    const pair = this.computeTeamCentroids(colors);
    if (!pair) return;
    const [a, b] = this.alignCentroids(pair[0], pair[1]);
    this.centroidA = a;
    this.centroidB = b;
  }

  /**
   * Par de centroides más separados tras descartar colores aislados y aplicar
   * k-means con medianas. Primero prioriza cromaticidad (invariante a sombras);
   * si los dos kits son poco saturados (blanco/gris/negro) reintenta dando más
   * peso a la luminancia. Devuelve null si no hay dos grupos diferenciados.
   */
  private computeTeamCentroids(
    colors: [number, number, number][],
  ): [[number, number, number], [number, number, number]] | null {
    return (
      this.clusterCentroids(colors, 0.25, 40) ?? this.clusterCentroids(colors, 0.9, 45)
    );
  }

  private clusterCentroids(
    colors: [number, number, number][],
    lumWeight: number,
    minSeparation: number,
  ): [[number, number, number], [number, number, number]] | null {
    const dist = (x: [number, number, number], y: [number, number, number]) =>
      colorDistance(x, y, lumWeight);
    const minNeighbors = Math.min(2, Math.max(0, colors.length - 1));
    const pool = colors.filter(
      (c) => colors.filter((o) => dist(c, o) < 70).length >= minNeighbors,
    );
    const seeds = pool.length >= 2 ? pool : colors;
    let bestPair: [[number, number, number], [number, number, number]] | null = null;
    let maxDist = 0;
    for (let i = 0; i < seeds.length; i++) {
      for (let j = i + 1; j < seeds.length; j++) {
        const d = dist(seeds[i]!, seeds[j]!);
        if (d > maxDist) {
          maxDist = d;
          bestPair = [seeds[i]!, seeds[j]!];
        }
      }
    }
    if (!bestPair) return null;
    let a: [number, number, number] = [...bestPair[0]] as [number, number, number];
    let b: [number, number, number] = [...bestPair[1]] as [number, number, number];
    let groupA: [number, number, number][] = [];
    let groupB: [number, number, number][] = [];
    for (let iter = 0; iter < 5; iter++) {
      groupA = [];
      groupB = [];
      for (const c of colors) {
        (dist(c, a) <= dist(c, b) ? groupA : groupB).push(c);
      }
      if (groupA.length === 0 || groupB.length === 0) break;
      a = channelMedian(groupA);
      b = channelMedian(groupB);
    }
    // Exigen dos grupos populationes y suficientemente separados: evita
    // dividir un único kit en dos tonos por sombras o recortes.
    const minGroupSize = Math.max(2, Math.floor(colors.length * 0.12));
    if (
      Math.min(groupA.length, groupB.length) < minGroupSize ||
      dist(a, b) < minSeparation
    ) {
      return null;
    }
    return [a, b];
  }

  /** Asigna un color de camiseta a uno de los dos equipos calibrados. */
  private teamOfColor(color: [number, number, number]): 0 | 1 | null {
    if (!this.centroidA || !this.centroidB) return null;
    const distA = colorDistance(color, this.centroidA, 0.45);
    const distB = colorDistance(color, this.centroidB, 0.45);
    const best = Math.min(distA, distB);
    if (best > TEAM_COLOR_MAX_DIST) return null;
    // Si ambos están lejos y casi igual de cerca, es un color ambiguo
    // (árbitro, sombra, recorte), no la camiseta de un equipo.
    if (best > TEAM_COLOR_MAX_DIST * 0.65 && Math.max(distA, distB) / Math.max(best, 1) < 1.4) {
      return null;
    }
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

  /**
   * Devuelve true si la posición (x,y) coincide con una marca de agua o logo
   * conocida que aparece repetidamente en el mismo sitio del vídeo.
   */
  private isIgnoredSpot(x: number, y: number): boolean {
    // Siempre ignora el logo "SP" en la esquina superior derecha del vídeo
    const dxLogo = x - this.SPOT_LOGO_POS.x;
    const dyLogo = y - this.SPOT_LOGO_POS.y;
    if (dxLogo * dxLogo + dyLogo * dyLogo <= this.SPOT_LOGO_RADIUS * this.SPOT_LOGO_RADIUS) {
      return true;
    }
    for (const spot of this.ignoredSpots) {
      const dx = x - spot.x;
      const dy = y - spot.y;
      if (dx * dx + dy * dy <= this.SPOT_MATCH_DIST * this.SPOT_MATCH_DIST) {
        return true;
      }
    }
    return false;
  }

  /**
   * Registra una posición de balón candidata para detectar marcas estáticas.
   * Se ignora de forma persistente solo si aparece repetidamente en el mismo
   * lugar a lo largo de al menos SPOT_MIN_SPAN_SECONDS, y nunca si coincide con
   * un jugador (sería el balón quieto a sus pies).
   */
  private trackStaticSpots(
    x: number,
    y: number,
    currentTime: number,
    nearPlayer: boolean,
  ): void {
    if (nearPlayer) return;
    this.staticSpots = this.staticSpots.filter(
      (spot) => currentTime - spot.lastSeen <= this.SPOT_MAX_AGE_SECONDS,
    );
    const matchDistSq = this.SPOT_MATCH_DIST * this.SPOT_MATCH_DIST;
    let matched: (typeof this.staticSpots)[number] | undefined;
    for (const spot of this.staticSpots) {
      const dx = x - spot.x;
      const dy = y - spot.y;
      if (dx * dx + dy * dy <= matchDistSq) {
        matched = spot;
        break;
      }
    }
    if (matched) {
      // Media móvil para tolerar un par de píxeles de temblor del logo.
      matched.x = (matched.x * matched.samples + x) / (matched.samples + 1);
      matched.y = (matched.y * matched.samples + y) / (matched.samples + 1);
      matched.samples++;
      matched.lastSeen = currentTime;
    } else if (this.staticSpots.length < 10) {
      this.staticSpots.push({ x, y, firstSeen: currentTime, lastSeen: currentTime, samples: 1 });
    }
    // Consolidar puntos estáticos: ignoredSpots se conserva entre fotogramas.
    this.staticSpots = this.staticSpots.filter((spot) => {
      if (
        spot.samples >= this.SPOT_SAMPLES_THRESHOLD &&
        spot.lastSeen - spot.firstSeen >= this.SPOT_MIN_SPAN_SECONDS
      ) {
        const alreadyIgnored = this.ignoredSpots.some((ig) => {
          const dx = ig.x - spot.x;
          const dy = ig.y - spot.y;
          return dx * dx + dy * dy <= matchDistSq;
        });
        if (!alreadyIgnored && this.ignoredSpots.length < this.SPOT_MAX_IGNORED) {
          this.ignoredSpots.push({ x: spot.x, y: spot.y });
        }
        return false;
      }
      return true;
    });
  }

  /**
   * Busca el par de muestras reciente (<= SHOT_WINDOW_SECONDS) que mejor
   * encaje con un disparo hacia portería. Evaluar pares en lugar de todo el
   * búfer evita que la construcción lenta previa diluya la velocidad del chute.
   */
  private detectShotTowardGoal(): ShotEvent | null {
    if (this.samples.length < 2) return null;
    const lastTime = this.samples[this.samples.length - 1]!.time;
    let best: { time: number; speed: number; confidence: number; direction: string } | null = null;

    for (let i = 0; i < this.samples.length; i++) {
      const a = this.samples[i]!;
      if (lastTime - a.time > SHOT_WINDOW_SECONDS) continue;
      for (let j = i + 1; j < this.samples.length; j++) {
        const b = this.samples[j]!;
        const dt = b.time - a.time;
        if (dt < 0.12 || dt > SHOT_WINDOW_SECONDS) continue;

        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const vx = dx / dt; // normalized widths per second
        const vy = dy / dt;
        const speed = Math.hypot(vx, vy);
        if (speed < this.options.minSpeed) continue;

        // En cámara lateral, el chute se acerca rápidamente a la portería.
        const towardLeftGoal = vx < -this.options.minSpeed * 0.55 && b.x < 0.40;
        const towardRightGoal = vx > this.options.minSpeed * 0.55 && b.x > 0.60;
        if (!towardLeftGoal && !towardRightGoal) continue;
        // La portería está en la franja central del terreno; balones muy
        // arriba/abajo suelen ser falsos positivos o centros altos.
        if (b.y <= 0.20 || b.y >= 0.80) continue;
        if (a.x <= 0.04 || a.x >= 0.96) continue;
        if (Math.abs(dx) < 0.05) continue;
        if (Math.abs(vx) < Math.abs(vy) * 0.5) continue;

        const confidence = clamp(
          (speed - this.options.minSpeed) / Math.max(this.options.minSpeed, 0.01),
          0.25,
          0.99,
        );
        if (!best || speed > best.speed) {
          best = {
            time: b.time,
            speed,
            confidence,
            direction: towardLeftGoal ? "izquierda" : "derecha",
          };
        }
      }
    }
    return best
      ? {
          time: best.time,
          confidence: best.confidence,
          label: `Chute a puerta (auto, hacia portería ${best.direction})`,
        }
      : null;
  }

  setSensitivity(sensitivity: number): void {
    const { minSpeed, confThreshold } = sensitivityToOptions(sensitivity);
    this.options.minSpeed = minSpeed;
    this.options.confThreshold = confThreshold;
  }

  /** Cierra el tramo anterior y evita acreditar el tiempo saltado en un seek. */
  onSeek(currentTime: number): void {
    const current = this.segments[this.segments.length - 1];
    if (current && current.end === null) {
      current.end = Math.max(current.start, this.lastPossessionAt ?? currentTime);
    }
    this.lastPossessionAt = currentTime;
    this.lastCalibrationAt = currentTime;
    this.samples = [];
    this.lastBallPos = null;
    this.staticSpots = [];
    this.clearPending();
  }

  reset(): void {
    this.samples = [];
    this.lastTriggerTime = -Infinity;
    this.lastAnalysisAt = -1;
    this.teamSeconds = [0, 0];
    this.totalAccrued = 0;
    this.possessionChanges = [0, 0];
    this.possessionTeam = null;
    this.clearPending();
    if (!this.manualColors) {
      this.centroidA = null;
      this.centroidB = null;
    }
    this.colorHistory = [];
    this.lastCalibrationAt = -Infinity;
    this.lastPossessionAt = null;
    this.lastChangeAt = null;
    this.badCalibrationFrames = 0;
    this.lastBallPos = null;
    this.staticSpots = [];
    this.ignoredSpots = [];
    this.segments = [];
    this.debug = {
      version: DETECTOR_VERSION,
      ballConf: 0,
      players: 0,
      nearestDist: null,
      candidate: null,
      reason: "sin analizar",
      ballPos: null,
      nearest: null,
      sampleDt: null,
      colors: null,
    };
    if (ballChannel.ready && playerChannel.ready) {
      this.status = "Modelos listos (detectando...)";
    }
  }
}

/** Mediana por canal de un grupo de colores, robusta ante valores atípicos. */
function channelMedian(colors: [number, number, number][]): [number, number, number] {
  const median = (channel: 0 | 1 | 2): number => {
    const values = colors.map((c) => c[channel]).sort((a, b) => a - b);
    const mid = Math.floor(values.length / 2);
    return values.length % 2 === 1
      ? values[mid]!
      : (values[mid - 1]! + values[mid]!) / 2;
  };
  return [median(0), median(1), median(2)];
}

/**
 * Distancia de color tolerante a sombras y cambios de iluminación: compara
 * principalmente la cromaticidad (tono/saturación, invariante al brillo) y
 * da poco peso a la luminancia.
 */
function colorDistance(
  a: [number, number, number],
  b: [number, number, number],
  lumWeight = 0.25,
): number {
  const sumA = a[0] + a[1] + a[2] || 1;
  const sumB = b[0] + b[1] + b[2] || 1;
  const dr = a[0] / sumA - b[0] / sumB;
  const dg = a[1] / sumA - b[1] / sumB;
  const db = a[2] / sumA - b[2] / sumB;
  const chroma = Math.hypot(dr, dg, db) * 255;
  const lum = Math.abs(sumA - sumB) / 3;
  // La cromaticidad ignora sombras en colores claros, pero amplifica ruido en
  // colores oscuros saturados (azul/negro). Se toma la menor de la distancia
  // cromática y una distancia RGB escalada para cubrir ambos casos.
  return Math.min(chroma + lum * lumWeight, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * 0.6);
}

/**
 * Snapshot the current video frame onto a canvas and derive two
 * independent ImageBitmaps from it (one per worker).
 */
/** Recorta un 40 % del fotograma centrado en el balón para inferir jugadores a más resolución. */
async function captureBallCrop(
  video: HTMLVideoElement,
  x: number,
  y: number,
  videoW: number,
  videoH: number,
): Promise<{ bitmap: ImageBitmap; sx: number; sy: number; sw: number; sh: number }> {
  const sw = Math.max(1, Math.round(videoW * 0.4));
  const sh = Math.max(1, Math.round(videoH * 0.4));
  const sx = clamp(Math.round(x * videoW - sw / 2), 0, Math.max(0, videoW - sw));
  const sy = clamp(Math.round(y * videoH - sh / 2), 0, Math.max(0, videoH - sh));
  const bitmap = await createImageBitmap(video, sx, sy, sw, sh);
  return { bitmap, sx, sy, sw, sh };
}

/** Traslada cajas normalizadas al recorte de vuelta a coordenadas del fotograma completo. */
function mapCropPersons(
  persons: WorkerPerson[],
  crop: { sx: number; sy: number; sw: number; sh: number },
  videoW: number,
  videoH: number,
): WorkerPerson[] {
  return persons.map((p) => ({
    ...p,
    x1: (crop.sx + p.x1 * crop.sw) / videoW,
    y1: (crop.sy + p.y1 * crop.sh) / videoH,
    x2: (crop.sx + p.x2 * crop.sw) / videoW,
    y2: (crop.sy + p.y2 * crop.sh) / videoH,
  }));
}

/** Captura el fotograma completo del vídeo como ImageBitmap. */
async function captureFullFrame(
  video: HTMLVideoElement,
): Promise<{ bitmap: ImageBitmap; sx: number; sy: number; sw: number; sh: number }> {
  return {
    bitmap: await createImageBitmap(video),
    sx: 0,
    sy: 0,
    sw: video.videoWidth,
    sh: video.videoHeight,
  };
}

/** Más sensibilidad => menor velocidad mínima y menor umbral de confianza. */
function sensitivityToOptions(sensitivity: number): {
  minSpeed: number;
  confThreshold: number;
} {
  return {
    minSpeed: clamp(0.24 - (sensitivity - 3.4) * 0.06, 0.12, 0.55),
    confThreshold: clamp(0.42 - (sensitivity - 3.4) * 0.05, 0.15, 0.5),
  };
}

export function createDetector(options?: { sensitivity?: number }): ShotDetector {
  const { minSpeed, confThreshold } = sensitivityToOptions(options?.sensitivity ?? 3.4);
  return new BallShotDetector({
    cooldownSeconds: 4,
    minSpeed,
    confThreshold,
  });
}
