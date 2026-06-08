#!/usr/bin/env python3
"""
transcribir.py — Transcripción de audio/video con faster-whisper (GPU CUDA)

Uso:
    python3 transcribir.py <archivo_audio> [--output <ruta>] [--modelo <modelo>] [--idioma <lang>]

Si no se especifica --output, la transcripción se guarda en:
    ~/Documentos/Transcripciones/<nombre>_transcripcion.txt

Modelos disponibles: tiny, base, small, medium, large-v3 (default: large-v3)
Requiere: faster-whisper, ctranslate2, CUDA
"""

import os
import sys
import glob
import time
import json
import argparse
import datetime
import subprocess
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
#  CUDA auto-fix — debe ir ANTES de cualquier import de ctranslate2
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
_CUR = os.environ.get("LD_LIBRARY_PATH", "")

if _CUBLAS_DIR and _CUBLAS_DIR not in _CUR:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = _NEED + (":" + _CUR if _CUR else "")
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


# ══════════════════════════════════════════════════════════════════════════════
#  Funciones auxiliares
# ══════════════════════════════════════════════════════════════════════════════
def get_audio_duration(audio_path: str) -> float:
    """Obtiene duración del audio en segundos usando ffprobe."""
    try:
        cmd = [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return float(result.stdout.strip())
    except Exception as e:
        print(f"⚠️ No se pudo obtener duración con ffprobe: {e}")
        return 0.0


def format_time(seconds: float) -> str:
    """Formatea segundos a MM:SS."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def transcribe(audio_path: str, output_path: str = None, model_name: str = "large-v3",
               language: str = "es", beam_size: int = 5) -> dict:
    """
    Transcribe un archivo de audio usando faster-whisper.

    Returns:
        dict con keys: output_path, duration_min, segments_count, elapsed_sec
    """
    from faster_whisper import WhisperModel

    audio_path = os.path.abspath(audio_path)
    if not os.path.exists(audio_path):
        print(f"❌ Archivo no encontrado: {audio_path}")
        sys.exit(1)

    # Determinar ruta de salida
    if not output_path:
        output_dir = os.path.expanduser("~/Documentos/Transcripciones")
        os.makedirs(output_dir, exist_ok=True)
        audio_base = os.path.splitext(os.path.basename(audio_path))[0]
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"{audio_base}_{timestamp}_transcripcion.txt")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    duration_sec = get_audio_duration(audio_path)
    duration_min = duration_sec / 60 if duration_sec > 0 else 0

    # Determinar modelo y compute_type según VRAM disponible
    device = "cuda"
    if model_name in ("large-v3", "large-v2"):
        compute_type = "int8_float16"  # ~2GB VRAM, funciona en RTX 3050
    elif model_name == "medium":
        compute_type = "float16"
    else:
        compute_type = "float16"

    print("=" * 60)
    print("  🎙️  TRANSCRIPTOR DE AUDIO/VIDEO — faster-whisper")
    print("=" * 60)
    print(f"  Archivo : {os.path.basename(audio_path)}")
    print(f"  Modelo  : {model_name}  |  GPU  |  {compute_type}")
    print(f"  Idioma  : {language}")
    print(f"  Salida  : {output_path}")
    if duration_min > 0:
        print(f"  Duración: {duration_min:.1f} minutos")
    print("=" * 60)
    print()

    # Cargar modelo
    print(f"⏳ Cargando modelo {model_name} en GPU...")
    t0 = time.time()
    model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        num_workers=2,
    )
    print(f"✓ Modelo listo en {time.time() - t0:.1f}s\n")

    # Transcribir
    segments, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=beam_size,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    print(f"🎙️  Idioma detectado: {info.language} ({info.language_probability:.0%})")
    print(f"   Duración real: {info.duration / 60:.1f} min\n")

    # Guardar transcripción
    start_time = time.time()
    segment_count = 0

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"TRANSCRIPCIÓN — {os.path.basename(audio_path)}\n")
        f.write(f"Fecha      : {datetime.date.today().isoformat()}\n")
        f.write(f"Modelo     : {model_name} ({compute_type})\n")
        f.write(f"Duración   : {info.duration / 60:.1f} minutos\n")
        f.write("=" * 60 + "\n\n")

        for segment in segments:
            t_s = format_time(segment.start)
            t_e = format_time(segment.end)
            linea = f"[{t_s} --> {t_e}] {segment.text.strip()}"
            print(linea)
            f.write(linea + "\n")
            f.flush()
            segment_count += 1

    elapsed = time.time() - start_time
    m_e, s_e = int(elapsed // 60), int(elapsed % 60)

    print(f"\n✅ ¡Completado en {m_e}m {s_e}s!  ({segment_count} segmentos)")
    print(f"📄 Guardado en: {output_path}")

    return {
        "output_path": output_path,
        "duration_min": round(info.duration / 60, 2),
        "segments_count": segment_count,
        "elapsed_sec": round(elapsed, 1),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Transcribir audio/video con faster-whisper (GPU CUDA)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python3 transcribir.py reunion.mp3
  python3 transcribir.py video.mp4 --output ~/Documentos/mi_transcripcion.txt
  python3 transcribir.py clase.ogg --modelo medium --idioma es
        """
    )
    parser.add_argument("audio", help="Ruta al archivo de audio o video")
    parser.add_argument("--output", "-o", help="Ruta de salida (default: ~/Documentos/Transcripciones/)")
    parser.add_argument("--modelo", "-m", default="large-v3",
                        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
                        help="Modelo Whisper (default: large-v3)")
    parser.add_argument("--idioma", "-l", default="es", help="Código de idioma (default: es)")
    parser.add_argument("--beam-size", "-b", type=int, default=5, help="Beam size (default: 5)")
    parser.add_argument("--json", action="store_true", help="Imprimir resultado como JSON al final")

    args = parser.parse_args()

    result = transcribe(
        audio_path=args.audio,
        output_path=args.output,
        model_name=args.modelo,
        language=args.idioma,
        beam_size=args.beam_size,
    )

    if args.json:
        print("\n" + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
