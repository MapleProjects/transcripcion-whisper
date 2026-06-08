# Transcripción Whisper 🎙️

Herramienta de transcripción de audio/video usando **faster-whisper** con aceleración GPU (CUDA).

## Características

- 🔥 **GPU CUDA** — Aprovecha NVIDIA RTX para transcripción rápida
- 📊 **Dashboard web** — Monitoreo en tiempo real del progreso
- 🔄 **Reanudación** — Continúa desde donde se quedó si se interrumpe
- 🎯 **Modelos flexibles** — tiny, base, small, medium, large-v2, large-v3
- 🌐 **Multi-formato** — mp3, mp4, ogg, wav, m4a, flac, aac

## Instalación

```bash
# Dependencias
pip install faster-whisper

# Asegurar CUDA toolkit (Arch Linux)
# /opt/cuda debe estar en el sistema
```

## Uso

### CLI directo (recomendado para scripts y agentes)
```bash
# Transcribir un archivo (guarda en ~/Documentos/Transcripciones/)
python3 transcribir.py reunion.mp3

# Con opciones
python3 transcribir.py video.mp4 --output mi_transcripcion.txt --modelo medium --idioma es

# Resultado como JSON (para integración con agentes)
python3 transcribir.py clase.ogg --json
```

### Interactivo (con selector de archivos)
```bash
python3 run.py
```

### Monitor web
El dashboard se levanta automáticamente con `run.py` en http://localhost:8765

## Modelos

| Modelo    | VRAM   | Velocidad  | Calidad |
|-----------|--------|------------|---------|
| tiny      | ~1 GB  | Muy rápida | Baja    |
| base      | ~1 GB  | Rápida     | Media   |
| small     | ~2 GB  | Buena      | Buena   |
| medium    | ~2.5 GB| Media      | Muy buena |
| large-v3  | ~2 GB* | Lenta      | Excelente |

*large-v3 con int8_float16: ~2GB VRAM (cabe en RTX 3050 4GB)

## Estructura

```
transcripcion-whisper/
├── transcribir.py   # Módulo principal CLI (importable)
├── run.py           # Modo interactivo con selector de archivos
├── monitor.py       # Dashboard web de progreso
├── README.md
└── .gitignore
```

## Licencia

Uso personal / académico.
