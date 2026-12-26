# i-a

Aplicación web (Node.js + TypeScript + Vite) para cargar un video de un partido y contar chutes a puerta durante la reproducción.

## Objetivo

- Cargar un video local de un partido.
- Reproducir el video en el navegador.
- Contar automáticamente los chutes a puerta mientras se reproduce.
- Permitir ajuste manual del contador.

## Estado actual

El proyecto incluye la interfaz y el flujo completo de conteo:

- Carga y reproducción de video local.
- Contador de chutes a puerta.
- Registro de eventos con marca de tiempo.
- Ajuste manual (+1 / -1).
- Control de sensibilidad (umbral de velocidad del balón).
- Bucle de análisis por fotogramas mientras el video está en reproducción.

La detección automática está conectada mediante un módulo intercambiable en `src/detector.ts`.

- **Detector por defecto (v3):** `BallShotDetector` (ONNX Runtime Web + modelo YOLOv9 específico de balón de fútbol: `acatorcini/yolov9-soccer-ball`). Detecta el balón pequeño en tomas de fútbol, sigue su trayectoria y cuenta cuando se desplaza rápido hacia una portería (optimizado para cámara TV lateral). Esto apunta al criterio “chute hacia portería”.
- **Limitaciones:** requiere internet para descargar modelo/WASM la primera vez; el balón puede perderse por oclusión/blur; no confirma gol ni “a puerta” con semántica perfecta (usa trayectoria + zona). Se puede ajustar sensibilidad y corregir con +1/-1.

## Requisitos

- Node.js 18+ (recomendado 20+)
- npm

## Instalación

```bash
npm install
```

## Uso

```bash
npm run dev
```

Luego abre la URL que muestra Vite (normalmente `http://localhost:5173`).

1. Haz clic en **Cargar video** y selecciona un archivo.
2. Pulsa **Iniciar detección**.
3. Reproduce el video: el sistema analizará fotogramas mientras se reproduce.
4. Usa **+1 / -1** para corregir el conteo manualmente si lo necesitas.

## Scripts

- `npm run dev`: inicia el servidor de desarrollo.
- `npm run build`: compila TypeScript y genera el build de producción.
- `npm run preview`: sirve el build de producción localmente.

## Estructura

```text
.
├── index.html
├── package.json
├── tsconfig.json
├── README.md
└── src
    ├── main.ts      # UI, carga de video, bucle de reproducción/análisis
    ├── detector.ts  # Interfaz y punto de integración del detector automático
    └── style.css    # Estilos
```

## Integrar detección real

El punto de integración es `createDetector()` en `src/detector.ts`. Un detector debe implementar:

```ts
analyze({ video, canvas, ctx, currentTime }) => ShotEvent | null
```

Recomendaciones:

- Devolver un evento solo cuando haya suficiente confianza.
- Aplicar un enfriamiento (cooldown) para no contar el mismo chute varias veces.
- Considerar señales de dominio: balón hacia portería, zona de arco, gesto de disparo, etc.
