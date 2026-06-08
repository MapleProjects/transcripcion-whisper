#!/usr/bin/env python3
"""
run.py — Transcripción de reunión (todo en uno)
Uso: python3 run.py
  • Configura CUDA automáticamente (no requiere variables de entorno)
  • Lanza el monitor web en http://localhost:8765
  • Reanuda desde donde se quedó si ya hay progreso previo
"""

import os, sys, glob

# ══════════════════════════════════════════════════════════════════════════════
#  PASO 1: Auto-fix de CUDA — debe ir ANTES de cualquier import de ctranslate2
#  Usamos os.execve para re-lanzar el propio script con LD_LIBRARY_PATH correcto
# ══════════════════════════════════════════════════════════════════════════════
def _find_lib(name_glob, search_roots):
    for root in search_roots:
        for match in glob.glob(os.path.join(root, name_glob)):
            return os.path.dirname(match)
    return None

_CUBLAS_DIR = _find_lib(
    "libcublas.so.12",
    [
        os.path.expanduser("~/.local/lib/python3*/site-packages/nvidia/cublas/lib"),
        os.path.expanduser("~/.local/lib/python*/site-packages/nvidia/cublas/lib"),
        "/usr/local/lib/python3*/dist-packages/nvidia/cublas/lib",
    ],
)
_CUDA_DIRS = "/opt/cuda/lib64:/opt/cuda/targets/x86_64-linux/lib"

_NEED = ":".join(filter(None, [_CUBLAS_DIR, _CUDA_DIRS]))
_CUR  = os.environ.get("LD_LIBRARY_PATH", "")

if _CUBLAS_DIR and _CUBLAS_DIR not in _CUR:
    # Re-ejecutar este mismo script con el LD_LIBRARY_PATH correcto
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = _NEED + (":" + _CUR if _CUR else "")
    os.execve(sys.executable, [sys.executable] + sys.argv, env)
    # (nunca llega acá — execve reemplaza el proceso)

# ══════════════════════════════════════════════════════════════════════════════
#  SELECCIÓN INTERACTIVA DE AUDIO
# ══════════════════════════════════════════════════════════════════════════════
def select_audio_file():
    import tkinter as tk
    from tkinter import filedialog
    
    # Intentar GUI primero
    try:
        root = tk.Tk()
        root.withdraw()  # Ocultar ventana principal
        root.attributes("-topmost", True)  # Poner encima de otras ventanas
        
        descargas = os.path.expanduser("~/Descargas")
        if not os.path.exists(descargas):
            descargas = os.path.expanduser("~/Downloads")
        if not os.path.exists(descargas):
            descargas = os.path.expanduser("~")
            
        print("💡 Abriendo selector de archivos...")
        file_path = filedialog.askopenfilename(
            parent=root,
            initialdir=descargas,
            title="Selecciona el audio a transcribir",
            filetypes=[
                ("Audios (*.ogg, *.mp3, *.wav, *.m4a, *.mp4)", "*.ogg *.mp3 *.wav *.m4a *.mp4 *.flac *.aac *.wma"),
                ("Todos los archivos", "*.*")
            ]
        )
        root.destroy()
        if file_path:
            return file_path
    except Exception as e:
        print(f"⚠️ No se pudo abrir la interfaz gráfica: {e}")

    # Fallback: consola / menú interactivo en terminal
    print("\n" + "=" * 55)
    print("        SELECCIÓN DE AUDIO (MODO TERMINAL)")
    print("=" * 55)
    descargas = os.path.expanduser("~/Descargas")
    if not os.path.exists(descargas):
        descargas = os.path.expanduser("~/Downloads")
        
    audios = []
    if os.path.exists(descargas):
        for ext in ("*.ogg", "*.mp3", "*.wav", "*.m4a", "*.mp4", "*.flac"):
            audios.extend(glob.glob(os.path.join(descargas, ext)))
            
    # Ordenar por fecha de modificación (más nuevos primero)
    audios.sort(key=os.path.getmtime, reverse=True)
    audios = audios[:8]
    
    if audios:
        print("\nAudios recientes detectados en tu carpeta de Descargas:")
        for idx, path in enumerate(audios, 1):
            size_mb = os.path.getsize(path) / 1024 / 1024
            print(f"  [{idx}] {os.path.basename(path)} ({size_mb:.1f} MB)")
        print(f"  [{len(audios)+1}] Ingresar una ruta manual de archivo")
        print(f"  [{len(audios)+2}] Cancelar y salir")
        
        try:
            opc = input(f"\nSelecciona una opción (1-{len(audios)+2}): ").strip()
            idx = int(opc)
            if 1 <= idx <= len(audios):
                return audios[idx - 1]
            elif idx == len(audios) + 1:
                path = input("Ingresa la ruta completa del archivo: ").strip().strip('"\'')
                if os.path.exists(path):
                    return path
                else:
                    print("❌ El archivo especificado no existe.")
            else:
                print("❌ Operación cancelada.")
        except ValueError:
            print("❌ Entrada no válida.")
    else:
        print("\nNo se encontraron archivos de audio recientes en Descargas.")
        path = input("Por favor, ingresa la ruta completa del archivo de audio a transcribir: ").strip().strip('"\'')
        if os.path.exists(path):
            return path
        else:
            print("❌ El archivo especificado no existe.")
            
    return None

# Seleccionar audio interactivo
SELECTED_AUDIO = select_audio_file()
if not SELECTED_AUDIO:
    print("\n👋 No se seleccionó ningún archivo de audio. Saliendo.")
    sys.exit(0)

# Obtener duración y configurar rutas dinámicas
def setup_transcription_config(audio_path):
    import json
    from pathlib import Path
    
    duration_sec = 0.0
    try:
        import subprocess
        cmd = [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        duration_sec = float(result.stdout.strip())
    except Exception as e:
        print(f"⚠️ No se pudo obtener la duración exacta con ffprobe: {e}")
        
    duration_min = round(duration_sec / 60, 2) if duration_sec > 0 else 10.0
    
    # Carpeta del audio
    audio_dir = os.path.dirname(audio_path)
    audio_base = os.path.splitext(os.path.basename(audio_path))[0]
    output_path = os.path.join(audio_dir, f"{audio_base}_transcripcion.txt")
    
    config = {
        "audio_path": audio_path,
        "audio_name": os.path.basename(audio_path),
        "transcripcion_path": output_path,
        "duration_min": duration_min
    }
    
    config_file = Path(__file__).parent / "current_run.json"
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        
    return config

RUN_CONFIG = setup_transcription_config(SELECTED_AUDIO)

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURACIÓN FINAL
# ══════════════════════════════════════════════════════════════════════════════
AUDIO   = RUN_CONFIG["audio_path"]
OUTPUT  = RUN_CONFIG["transcripcion_path"]
MONITOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitor.py")

MODEL         = "medium"    # medium ~1.5 GB VRAM — cabe bien en RTX 3050 4GB
DEVICE        = "cuda"
COMPUTE_TYPE  = "float16"   # float16 funciona en RTX 3050
LANGUAGE      = "es"
BEAM_SIZE     = 5
AUDIO_TOTAL_MIN = RUN_CONFIG["duration_min"]

# ══════════════════════════════════════════════════════════════════════════════
#  IMPORTS (después del fix de CUDA)
# ══════════════════════════════════════════════════════════════════════════════
import re, subprocess, time
from faster_whisper import WhisperModel

# ══════════════════════════════════════════════════════════════════════════════
#  FUNCIONES
# ══════════════════════════════════════════════════════════════════════════════
def get_resume_point():
    """Lee transcripcion.txt y devuelve (último_segundo, nº_segmentos)."""
    if not os.path.exists(OUTPUT):
        return 0.0, 0
    with open(OUTPUT, encoding="utf-8") as f:
        lines = f.readlines()
    segs = [l for l in lines if re.match(r'\[\d+:\d+ --> \d+:\d+\]', l)]
    if not segs:
        return 0.0, 0
    m = re.search(r'\[(\d+):(\d+) --> (\d+):(\d+)\]', segs[-1])
    if m:
        end_sec = int(m.group(3)) * 60 + int(m.group(4))
        return float(end_sec), len(segs)
    return 0.0, 0

def start_monitor():
    """Mata instancias previas del monitor y lanza una nueva."""
    subprocess.run(["pkill", "-f", "monitor.py"], capture_output=True)
    time.sleep(0.5)
    subprocess.Popen(
        [sys.executable, MONITOR],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 55)
print("  TRANSCRIPTOR DE REUNIÓN — run.py")
print("=" * 55)

# Monitor web
start_monitor()
print("📊 Monitor web  →  http://localhost:8765")

# Detectar progreso previo
resume_sec, prev_n = get_resume_point()
if resume_sec > 0:
    rm  = int(resume_sec // 60)
    rs  = int(resume_sec % 60)
    pct = resume_sec / 60 / AUDIO_TOTAL_MIN * 100
    print(f"🔄 Reanudando desde {rm:02d}:{rs:02d}  ({pct:.1f}% — {prev_n} segmentos previos)")
else:
    print("🆕 Iniciando desde el principio")

print(f"   Audio  : {os.path.basename(AUDIO)}")
print(f"   Modelo : {MODEL}  |  {DEVICE.upper()}  |  {COMPUTE_TYPE}")
print(f"   Salida : transcripcion.txt\n")

# Cargar modelo
print(f"⏳ Cargando modelo {MODEL} en GPU...")
t0 = time.time()
model = WhisperModel(
    MODEL,
    device=DEVICE,
    compute_type=COMPUTE_TYPE,
    num_workers=2,
)
print(f"✓  Modelo listo en {time.time() - t0:.1f}s\n")

# Transcribir audio completo
segments, info = model.transcribe(
    AUDIO,
    language=LANGUAGE,
    beam_size=BEAM_SIZE,
    vad_filter=True,
    vad_parameters=dict(min_silence_duration_ms=500),
)

print(f"🎙️  Idioma: {info.language} ({info.language_probability:.0%})  "
      f"Duración: {info.duration / 60:.1f} min\n")

# Escribir en archivo (append si hay progreso, write si es nuevo)
mode    = "a" if resume_sec > 0 else "w"
t_start = time.time()
written = 0

with open(OUTPUT, mode, encoding="utf-8") as f:
    if mode == "w":
        f.write(f"TRANSCRIPCIÓN — {os.path.basename(AUDIO)}\n")
        import datetime
        f.write(f"Fecha   : {datetime.date.today().isoformat()}\n")
        f.write(f"Duración: {info.duration / 60:.1f} minutos\n")
        f.write("=" * 55 + "\n\n")
    else:
        rm, rs = int(resume_sec // 60), int(resume_sec % 60)
        f.write(f"\n--- REANUDADO DESDE {rm:02d}:{rs:02d} ---\n\n")

    for segment in segments:
        # Saltar segmentos ya guardados
        if segment.end <= resume_sec:
            continue

        t_s   = f"{int(segment.start // 60):02d}:{int(segment.start % 60):02d}"
        t_e   = f"{int(segment.end   // 60):02d}:{int(segment.end   % 60):02d}"
        linea = f"[{t_s} --> {t_e}] {segment.text.strip()}"

        print(linea)
        f.write(linea + "\n")
        f.flush()   # guardar en disco en tiempo real (el monitor lo lee)
        written += 1

elapsed = time.time() - t_start
m_e, s_e = int(elapsed // 60), int(elapsed % 60)
print(f"\n✅ ¡Completado en {m_e}m {s_e}s!  ({written} segmentos nuevos)")
print(f"📄 Transcripción en: {OUTPUT}")
