#!/usr/bin/env python3
"""
Dashboard web para monitorear el progreso de transcripción
Accede en: http://localhost:8765
"""

import os, re, json, subprocess
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

MODEL_CACHE = Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-large-v3"
MODEL_TOTAL_MB = 3100
CONFIG_PATH = Path(__file__).parent / "current_run.json"

def get_current_config():
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            pass
    return {
        "audio_path": "/home/rick/Escritorio/Clase Emprendimiento/reunion_directorio.mp3",
        "audio_name": "reunion_directorio.mp3",
        "transcripcion_path": "/home/rick/Escritorio/Clase Emprendimiento/transcripcion.txt",
        "duration_min": 104.58
    }

def get_model_downloaded_mb():
    try:
        result = subprocess.run(["du", "-sm", str(MODEL_CACHE)], capture_output=True, text=True)
        return int(result.stdout.split()[0])
    except:
        return 0

def get_transcription_progress(config):
    transcripcion_file = Path(config["transcripcion_path"])
    duration_min = config["duration_min"]
    if not transcripcion_file.exists():
        return 0, 0, []
    try:
        lines = transcripcion_file.read_text(encoding="utf-8").splitlines()
        segments = [l for l in lines if re.match(r'\[\d+:\d+ --> \d+:\d+\]', l)]
        if not segments:
            return 0, 0, []
        last = segments[-1]
        m = re.search(r'\[(\d+):(\d+) --> (\d+):(\d+)\]', last)
        if m:
            end_min = int(m.group(3)) + int(m.group(4)) / 60
            pct = min(100, (end_min / duration_min) * 100)
            return round(pct, 1), end_min, segments[-6:]
        return 0, 0, segments[-6:]
    except:
        return 0, 0, []

def get_status():
    config = get_current_config()
    model_mb = get_model_downloaded_mb()
    model_pct = min(100, round((model_mb / MODEL_TOTAL_MB) * 100, 1))
    trans_pct, trans_min, last_lines = get_transcription_progress(config)

    transcripcion_file = Path(config["transcripcion_path"])
    if transcripcion_file.exists() and trans_pct >= 99:
        phase = "done"
        phase_label = "✅ ¡Transcripción completada!"
    elif transcripcion_file.exists() and trans_pct > 0:
        phase = "transcribing"
        phase_label = "🎙️ Transcribiendo con GPU..."
    elif model_pct >= 100:
        phase = "loading"
        phase_label = "⚙️ Cargando modelo en GPU..."
    else:
        phase = "downloading"
        phase_label = "📥 Descargando modelo large-v3..."

    return {
        "phase": phase,
        "phase_label": phase_label,
        "model_pct": model_pct,
        "model_mb": model_mb,
        "model_total_mb": MODEL_TOTAL_MB,
        "trans_pct": trans_pct,
        "trans_min": round(trans_min, 2),
        "audio_duration_min": config["duration_min"],
        "audio_name": config["audio_name"],
        "last_lines": last_lines,
    }

HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Transcripción en Progreso</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: 'Inter', sans-serif;
    background: #0a0a0f;
    color: #e2e8f0;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }
  .bg-glow {
    position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background:
      radial-gradient(ellipse 60% 40% at 20% 20%, rgba(99,102,241,0.12) 0%, transparent 70%),
      radial-gradient(ellipse 50% 50% at 80% 80%, rgba(139,92,246,0.10) 0%, transparent 70%);
  }
  .card {
    position: relative; z-index: 1;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 24px;
    padding: 40px;
    width: 100%; max-width: 700px;
    backdrop-filter: blur(20px);
    box-shadow: 0 25px 60px rgba(0,0,0,0.5);
  }
  .header { text-align: center; margin-bottom: 28px; }
  .icon { font-size: 48px; margin-bottom: 10px; }
  h1 { font-size: 1.6rem; font-weight: 700; color: #f1f5f9; }
  .subtitle { color: #94a3b8; font-size: 0.88rem; margin-top: 5px; }

  /* Live clock bar */
  .live-bar {
    display: flex; align-items: center; justify-content: space-between;
    background: rgba(0,0,0,0.25);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 8px 16px;
    margin-bottom: 24px;
    font-size: 0.8rem;
  }
  .live-indicator { display: flex; align-items: center; gap: 7px; color: #4ade80; font-weight: 600; }
  .live-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #4ade80;
    animation: livepulse 1s infinite;
  }
  @keyframes livepulse {
    0%,100% { opacity: 1; box-shadow: 0 0 0 0 rgba(74,222,128,0.5); }
    50% { opacity: 0.7; box-shadow: 0 0 0 5px rgba(74,222,128,0); }
  }
  .clock { color: #64748b; font-variant-numeric: tabular-nums; }
  .update-counter { color: #475569; }

  .phase-badge {
    display: flex; align-items: center; gap: 8px;
    width: fit-content; margin: 0 auto 28px;
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 100px;
    padding: 8px 18px;
    font-size: 0.9rem; font-weight: 500; color: #a5b4fc;
  }
  .phase-badge.done { background: rgba(34,197,94,0.15); border-color: rgba(34,197,94,0.3); color: #86efac; }

  .progress-section { margin-bottom: 22px; }
  .progress-label {
    display: flex; justify-content: space-between;
    font-size: 0.85rem; margin-bottom: 8px;
  }
  .progress-label .name { color: #94a3b8; font-weight: 500; }
  .progress-label .pct { color: #e2e8f0; font-weight: 700; font-variant-numeric: tabular-nums; }
  .progress-detail { font-size: 0.76rem; color: #475569; margin-top: 5px; font-variant-numeric: tabular-nums; }

  .bar-track {
    width: 100%; height: 12px;
    background: rgba(255,255,255,0.07);
    border-radius: 100px; overflow: hidden;
  }
  .bar-fill {
    height: 100%; border-radius: 100px;
    transition: width 0.8s cubic-bezier(0.4,0,0.2,1);
    position: relative; overflow: hidden;
  }
  .bar-fill.dl  { background: linear-gradient(90deg, #6366f1, #8b5cf6); }
  .bar-fill.tr  { background: linear-gradient(90deg, #06b6d4, #3b82f6); }
  .bar-fill.ok  { background: linear-gradient(90deg, #22c55e, #16a34a); }
  /* moving shine */
  .bar-fill::after {
    content: '';
    position: absolute; top: 0; left: -100%; width: 60%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.25), transparent);
    animation: shine 2s infinite;
  }
  .bar-fill.ok::after { display: none; }
  @keyframes shine { to { left: 200%; } }

  .stats-grid {
    display: grid; grid-template-columns: repeat(3, 1fr);
    gap: 12px; margin: 24px 0;
  }
  .stat {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 16px; text-align: center;
    transition: border-color 0.3s;
  }
  .stat:hover { border-color: rgba(99,102,241,0.3); }
  .stat .val {
    font-size: 1.3rem; font-weight: 700; color: #f1f5f9;
    font-variant-numeric: tabular-nums;
    transition: color 0.3s;
  }
  .stat .val.changed { color: #a5b4fc; }
  .stat .lbl { font-size: 0.72rem; color: #64748b; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.04em; }

  .log-section {
    background: rgba(0,0,0,0.3);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 16px; margin-top: 8px;
  }
  .log-title { font-size: 0.75rem; color: #64748b; margin-bottom: 10px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; }
  .log-line { font-family: 'Courier New', monospace; font-size: 0.77rem; color: #94a3b8; line-height: 1.75; white-space: pre-wrap; word-break: break-word; }
  .log-line.latest { color: #c7d2fe; font-weight: 500; }
  .log-empty { color: #475569; font-style: italic; font-size: 0.82rem; }
</style>
</head>
<body>
<div class="bg-glow"></div>
<div class="card">
  <div class="header">
    <div class="icon">🎙️</div>
    <h1>Transcripción en Curso</h1>
    <p class="subtitle" id="audio-subtitle">Cargando archivo...</p>
  </div>

  <div class="live-bar">
    <div class="live-indicator"><div class="live-dot"></div> EN VIVO</div>
    <div class="clock" id="clock">--:--:--</div>
    <div class="update-counter">actualización #<span id="tick">0</span></div>
  </div>

  <div id="phase-badge" class="phase-badge">...</div>

  <!-- Descarga -->
  <div class="progress-section">
    <div class="progress-label">
      <span class="name">📥 Descarga del modelo</span>
      <span class="pct" id="model-pct">0%</span>
    </div>
    <div class="bar-track"><div class="bar-fill dl" id="model-bar" style="width:0%"></div></div>
    <div class="progress-detail" id="model-detail">— MB de 3,100 MB</div>
  </div>

  <!-- Transcripción -->
  <div class="progress-section">
    <div class="progress-label">
      <span class="name">🔄 Transcripción con GPU</span>
      <span class="pct" id="trans-pct">0%</span>
    </div>
    <div class="bar-track"><div class="bar-fill tr" id="trans-bar" style="width:0%"></div></div>
    <div class="progress-detail" id="trans-detail">— min de -- min</div>
  </div>

  <div class="stats-grid">
    <div class="stat"><div class="val" id="s-mb">— MB</div><div class="lbl">Descargado</div></div>
    <div class="stat"><div class="val" id="s-min">0:00</div><div class="lbl">Audio transcrito</div></div>
    <div class="stat"><div class="val" id="s-total">--:--</div><div class="lbl">Duración total</div></div>
  </div>

  <div class="log-section">
    <div class="log-title">📝 Últimas líneas transcritas</div>
    <div id="log-content"><span class="log-empty">Esperando inicio de transcripción...</span></div>
  </div>
</div>

<script>
let tick = 0;
let prevMb = 0;

// Reloj que siempre corre cada segundo
function tickClock() {
  document.getElementById('clock').textContent = new Date().toLocaleTimeString('es-MX');
}
tickClock();
setInterval(tickClock, 1000);

function flash(id) {
  const el = document.getElementById(id);
  if (!el) return;
  el.classList.add('changed');
  setTimeout(() => el.classList.remove('changed'), 600);
}

async function update() {
  try {
    const r = await fetch('/api/status?t=' + Date.now());
    const d = await r.json();
    tick++;
    document.getElementById('tick').textContent = tick;

    // Archivo y Subtítulo
    document.getElementById('audio-subtitle').textContent = d.audio_name;

    // Fase
    const badge = document.getElementById('phase-badge');
    badge.textContent = d.phase_label;
    badge.className = 'phase-badge' + (d.phase === 'done' ? ' done' : '');

    // Modelo
    document.getElementById('model-pct').textContent = d.model_pct + '%';
    document.getElementById('model-bar').style.width = d.model_pct + '%';
    document.getElementById('model-bar').className = 'bar-fill ' + (d.phase === 'done' ? 'ok' : 'dl');
    document.getElementById('model-detail').textContent =
      d.model_mb.toLocaleString() + ' MB de ' + d.model_total_mb.toLocaleString() + ' MB descargados';

    // Flash si cambió
    if (d.model_mb !== prevMb) { flash('s-mb'); prevMb = d.model_mb; }
    document.getElementById('s-mb').textContent = d.model_mb + ' MB';

    // Transcripción
    document.getElementById('trans-pct').textContent = d.trans_pct + '%';
    document.getElementById('trans-bar').style.width = d.trans_pct + '%';
    document.getElementById('trans-bar').className = 'bar-fill ' + (d.phase === 'done' ? 'ok' : 'tr');
    document.getElementById('trans-detail').textContent =
      d.trans_min.toFixed(1) + ' min de ' + d.audio_duration_min.toFixed(1) + ' min';

    const m = Math.floor(d.trans_min);
    const s = Math.round((d.trans_min - m) * 60);
    document.getElementById('s-min').textContent = m + ':' + String(s).padStart(2,'0');

    // Duración total
    const tm = Math.floor(d.audio_duration_min);
    const ts = Math.round((d.audio_duration_min - tm) * 60);
    document.getElementById('s-total').textContent = tm + ':' + String(ts).padStart(2,'0');

    // Log
    const log = document.getElementById('log-content');
    if (d.last_lines && d.last_lines.length > 0) {
      log.innerHTML = d.last_lines.map((l, i, arr) =>
        `<div class="log-line${i === arr.length-1 ? ' latest' : ''}">${l}</div>`
      ).join('');
    }
  } catch(e) {}
}

// Poll cada 1.5s para datos del servidor (reloj ya corre independiente)
update();
setInterval(update, 1500);
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args): pass

    def do_GET(self):
        if self.path.startswith('/api/status'):
            data = json.dumps(get_status())
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data.encode())
        else:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML.encode())

if __name__ == "__main__":
    port = 8765
    server = HTTPServer(('0.0.0.0', port), Handler)
    print(f"✅ Dashboard → http://localhost:{port}")
    server.serve_forever()
