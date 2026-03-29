"""
TEXT READER - Railway Deployment
=================================
Renders text to AAC audio using edge-tts (Microsoft Edge voices).
Runs on Railway (Linux). Access from phone or any browser.
"""

import sys
import os
import re
import io
import wave
import time
import json
import shutil
import subprocess
import tempfile
import logging
import threading
import uuid
import asyncio
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import edge_tts

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    "host": "0.0.0.0",
    "port": int(os.environ.get("PORT", 5000)),
    "speech_rate": "+0%",           # edge-tts format: "+20%", "-10%", etc.
    "voice": "en-US-AndrewNeural",  # Natural male voice. See /api/voices for all options.
    "chunk_size": 3500,
    "max_input_chars": 500_000,
    "output_dir": "/tmp/tts_output",
    "pause_between_chunks_ms": 400,
}

# Rate mapping: WPM slider value to edge-tts rate string
def wpm_to_edge_rate(wpm):
    """Convert WPM (80-350) to edge-tts rate string like '+20%' or '-10%'."""
    # 185 WPM = baseline (0%), scale linearly
    pct = int(((wpm - 185) / 185) * 100)
    return f"+{pct}%" if pct >= 0 else f"{pct}%"

# ============================================================
# LOGGING
# ============================================================

def setup_logging():
    logger = logging.getLogger("TRWeb")
    logger.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(ch)
    return logger

log = setup_logging()

# ============================================================
# TEXT CHUNKER
# ============================================================

def chunk_text(text, chunk_size=None):
    chunk_size = chunk_size or CONFIG["chunk_size"]
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    sentence_end = re.compile(r'(?<=[.!?])\s+')
    chunks = []
    remaining = text
    while remaining:
        if len(remaining) <= chunk_size:
            chunks.append(remaining)
            break
        window = remaining[:chunk_size]
        boundaries = list(sentence_end.finditer(window))
        if boundaries:
            split_pos = boundaries[-1].end()
        else:
            para = window.rfind("\n\n")
            if para > chunk_size // 3:
                split_pos = para
            else:
                nl = window.rfind("\n")
                if nl > chunk_size // 2:
                    split_pos = nl
                else:
                    sp = window.rfind(" ")
                    split_pos = sp if sp > chunk_size // 2 else chunk_size
        chunk = remaining[:split_pos].strip()
        remaining = remaining[split_pos:].strip()
        if chunk:
            chunks.append(chunk)
    log.info(f"Chunked {len(text)} chars into {len(chunks)} chunks")
    return chunks

# ============================================================
# VOICE LISTING (cached)
# ============================================================

VOICES_CACHE = []

async def fetch_voices():
    global VOICES_CACHE
    try:
        voices = await edge_tts.list_voices()
        # Filter to English voices for simplicity, include all in API
        VOICES_CACHE = [
            {
                "short_name": v["ShortName"],
                "name": v["FriendlyName"],
                "gender": v["Gender"],
                "locale": v["Locale"],
            }
            for v in voices
        ]
        log.info(f"Loaded {len(VOICES_CACHE)} voices")
    except Exception as e:
        log.error(f"Voice fetch failed: {e}")

# ============================================================
# RENDER ENGINE - edge-tts to MP3, then concat
# ============================================================

class RenderJob:
    def __init__(self, job_id, text, total_chars):
        self.id = job_id
        self.text = text
        self.total_chars = total_chars
        self.state = "queued"
        self.progress = 0
        self.current_chunk = 0
        self.total_chunks = 0
        self.audio_path = None
        self.audio_filename = None
        self.error = None
        self.started_at = None
        self.finished_at = None
        self.duration_sec = None

jobs = {}
jobs_lock = threading.Lock()


def render_text_to_audio(job_id, voice, rate_str):
    """Render text to audio using edge-tts. Runs in background thread."""
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return

    job.state = "rendering"
    job.started_at = datetime.now().isoformat()
    log.info(f"Job {job_id}: started ({job.total_chars} chars, voice={voice}, rate={rate_str})")

    temp_dir = tempfile.mkdtemp(prefix="tts_render_")
    chunks = chunk_text(job.text)
    job.total_chunks = len(chunks)
    mp3_files = []

    try:
        # edge-tts is async, so we need an event loop for this thread
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        for i, chunk in enumerate(chunks):
            job.current_chunk = i + 1
            job.progress = int(((i) / len(chunks)) * 85)

            mp3_path = os.path.join(temp_dir, f"chunk_{i:04d}.mp3")
            log.info(f"Job {job_id}: chunk {i+1}/{len(chunks)} ({len(chunk)} chars)")

            success = False
            for attempt in range(3):
                try:
                    communicate = edge_tts.Communicate(chunk, voice, rate=rate_str)
                    loop.run_until_complete(communicate.save(mp3_path))

                    if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 500:
                        success = True
                        mp3_files.append(mp3_path)
                        log.info(f"  chunk {i+1} OK ({os.path.getsize(mp3_path)} bytes, attempt {attempt+1})")
                        break
                    else:
                        size = os.path.getsize(mp3_path) if os.path.exists(mp3_path) else 0
                        log.warning(f"  chunk {i+1} attempt {attempt+1}: small file ({size} bytes)")
                except Exception as e:
                    log.warning(f"  chunk {i+1} attempt {attempt+1} error: {e}")
                time.sleep(0.5)

            if not success:
                log.error(f"  chunk {i+1} FAILED after 3 attempts")

        loop.close()

        if not mp3_files:
            job.state = "error"
            job.error = "No chunks rendered"
            return

        # Concatenate with ffmpeg
        log.info(f"Job {job_id}: concatenating {len(mp3_files)} chunks")
        job.progress = 88

        # Build ffmpeg concat file
        concat_list = os.path.join(temp_dir, "concat.txt")
        silence_path = os.path.join(temp_dir, "silence.mp3")

        # Generate silence file for gaps between chunks
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi",
                    "-i", f"anullsrc=r=24000:cl=mono",
                    "-t", str(CONFIG["pause_between_chunks_ms"] / 1000),
                    "-b:a", "48k",
                    silence_path,
                ],
                capture_output=True, timeout=30,
            )
        except Exception as e:
            log.warning(f"Silence generation failed: {e}")
            silence_path = None

        with open(concat_list, 'w') as f:
            for i, mp3 in enumerate(mp3_files):
                f.write(f"file '{mp3}'\n")
                if i < len(mp3_files) - 1 and silence_path and os.path.exists(silence_path):
                    f.write(f"file '{silence_path}'\n")

        # Output as M4A (AAC) for AirPods compatibility
        os.makedirs(CONFIG["output_dir"], exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_filename = f"reading_{timestamp}_{job_id[:8]}.m4a"
        audio_path = os.path.join(CONFIG["output_dir"], audio_filename)

        job.progress = 93
        log.info(f"Job {job_id}: encoding to AAC/M4A")

        result = subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0",
                "-i", concat_list,
                "-c:a", "aac",
                "-b:a", "128k",
                "-movflags", "+faststart",
                audio_path,
            ],
            capture_output=True, text=True, timeout=300,
        )

        if result.returncode != 0:
            job.state = "error"
            job.error = f"ffmpeg concat failed: {result.stderr[:300]}"
            log.error(f"Job {job_id}: {job.error}")
            return

        if not os.path.exists(audio_path) or os.path.getsize(audio_path) < 100:
            job.state = "error"
            job.error = "ffmpeg produced empty output"
            return

        # Get duration
        try:
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "csv=p=0",
                    audio_path,
                ],
                capture_output=True, text=True, timeout=30,
            )
            duration_sec = round(float(probe.stdout.strip()), 1)
        except Exception:
            duration_sec = 0

        job.audio_path = audio_path
        job.audio_filename = audio_filename
        job.duration_sec = duration_sec
        job.progress = 100
        job.state = "done"
        job.finished_at = datetime.now().isoformat()
        log.info(f"Job {job_id}: DONE. {audio_filename}, {duration_sec}s, {os.path.getsize(audio_path)} bytes")

    except Exception as e:
        job.state = "error"
        job.error = str(e)
        log.error(f"Job {job_id}: fatal: {e}")
    finally:
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass

# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(title="Text Reader")

@app.on_event("startup")
async def startup():
    await fetch_voices()

@app.get("/api/voices")
async def get_voices(locale: str = "en"):
    filtered = [v for v in VOICES_CACHE if v["locale"].lower().startswith(locale.lower())]
    return JSONResponse({"voices": filtered or VOICES_CACHE})

@app.post("/api/generate")
async def generate(request: Request):
    try:
        body = await request.json()
        text = body.get("text", "").strip()
        rate_wpm = int(body.get("rate", 185))
        voice = body.get("voice", CONFIG["voice"])
    except Exception:
        return JSONResponse({"error": "Invalid request"}, status_code=400)
    if not text:
        return JSONResponse({"error": "No text"}, status_code=400)
    if len(text) > CONFIG["max_input_chars"]:
        text = text[:CONFIG["max_input_chars"]]

    rate_str = wpm_to_edge_rate(rate_wpm)
    job_id = str(uuid.uuid4())
    job = RenderJob(job_id, text, len(text))
    with jobs_lock:
        jobs[job_id] = job
    threading.Thread(target=render_text_to_audio, args=(job_id, voice, rate_str), daemon=True).start()
    return JSONResponse({"job_id": job_id, "chars": len(text)})

@app.post("/api/upload_generate")
async def upload_generate(file: UploadFile = File(...)):
    try:
        raw = await file.read()
    except Exception as e:
        return JSONResponse({"error": f"Read failed: {e}"}, status_code=500)
    text = None
    for enc in ["utf-8", "utf-8-sig", "latin-1"]:
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not text or not text.strip():
        return JSONResponse({"error": "Empty or unreadable"}, status_code=400)
    text = text.strip()
    if len(text) > CONFIG["max_input_chars"]:
        text = text[:CONFIG["max_input_chars"]]
    job_id = str(uuid.uuid4())
    job = RenderJob(job_id, text, len(text))
    with jobs_lock:
        jobs[job_id] = job
    rate_str = wpm_to_edge_rate(185)
    threading.Thread(target=render_text_to_audio, args=(job_id, CONFIG["voice"], rate_str), daemon=True).start()
    return JSONResponse({"job_id": job_id, "chars": len(text), "filename": file.filename})

@app.get("/api/job/{job_id}")
async def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "Not found"}, status_code=404)
    return JSONResponse({
        "id": job.id, "state": job.state, "progress": job.progress,
        "current_chunk": job.current_chunk, "total_chunks": job.total_chunks,
        "total_chars": job.total_chars, "audio_filename": job.audio_filename,
        "duration_sec": job.duration_sec, "error": job.error,
    })

@app.get("/api/audio/{job_id}")
async def get_audio(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job or not job.audio_path or not os.path.exists(job.audio_path):
        return JSONResponse({"error": "Audio not found"}, status_code=404)
    return FileResponse(job.audio_path, media_type="audio/mp4", filename=job.audio_filename)

# ============================================================
# FRONTEND
# ============================================================

FRONTEND_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Text Reader</title>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=DM+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root{--bg:#0a0a0f;--sf:#12121a;--sf2:#1a1a26;--sf3:#222233;--bd:#2a2a3d;--bda:#4a4a6a;--tx:#e8e8f0;--txd:#8888a8;--txm:#555570;--ac:#6ee7b7;--acd:#34d399;--acg:rgba(110,231,183,0.15);--dn:#f87171;--wn:#fbbf24;--r:10px;--mono:'JetBrains Mono',monospace;--sans:'DM Sans',sans-serif;}
  *{margin:0;padding:0;box-sizing:border-box;}
  body{font-family:var(--sans);background:var(--bg);color:var(--tx);min-height:100vh;}
  body::before{content:'';position:fixed;inset:0;background-image:linear-gradient(rgba(110,231,183,0.03) 1px,transparent 1px),linear-gradient(90deg,rgba(110,231,183,0.03) 1px,transparent 1px);background-size:60px 60px;pointer-events:none;z-index:0;}
  .app{position:relative;z-index:1;max-width:720px;margin:0 auto;padding:32px 20px 80px;}
  .hdr{margin-bottom:36px;}
  .hdr h1{font-family:var(--mono);font-size:28px;font-weight:700;color:var(--ac);}
  .hdr .sub{font-size:14px;color:var(--txd);margin-top:6px;}
  .hdr .tag{display:inline-block;margin-top:8px;padding:3px 10px;border:1px solid rgba(110,231,183,0.3);border-radius:20px;font-family:var(--mono);font-size:11px;color:var(--acd);}
  .sbar{display:flex;align-items:center;gap:10px;padding:12px 16px;background:var(--sf);border:1px solid var(--bd);border-radius:var(--r);margin-bottom:24px;font-family:var(--mono);font-size:13px;}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--txm);flex-shrink:0;transition:all 0.3s;}
  .dot.rendering{background:#818cf8;animation:p 1s ease-in-out infinite;}
  .dot.done{background:var(--ac);box-shadow:0 0 8px var(--acg);}
  .dot.error{background:var(--dn);}
  @keyframes p{0%,100%{opacity:1}50%{opacity:0.5}}
  .st{color:var(--txd);flex:1;}.sr{color:var(--txm);font-size:12px;}
  .prog{margin-bottom:24px;}
  .pbar{width:100%;height:6px;background:var(--sf3);border-radius:3px;overflow:hidden;margin-bottom:10px;}
  .pfill{height:100%;background:linear-gradient(90deg,var(--acd),var(--ac));border-radius:3px;width:0%;transition:width 0.4s;}
  .pinf{display:flex;justify-content:space-between;font-family:var(--mono);font-size:12px;color:var(--txm);}
  .player-wrap{margin-bottom:24px;padding:20px;background:var(--sf);border:1px solid var(--bd);border-radius:var(--r);}
  .player-wrap.hidden{display:none;}
  .player-label{font-size:11px;font-weight:600;color:var(--txm);text-transform:uppercase;letter-spacing:0.5px;margin-bottom:10px;}
  .player-info{font-family:var(--mono);font-size:12px;color:var(--txd);margin-bottom:12px;}
  audio{width:100%;outline:none;border-radius:8px;}
  .dl-link{display:inline-block;margin-top:10px;font-family:var(--mono);font-size:12px;color:var(--acd);text-decoration:none;border-bottom:1px dashed var(--acd);}
  .dl-link:hover{color:var(--ac);}
  .ctrls{display:flex;gap:8px;margin-bottom:24px;flex-wrap:wrap;}
  .btn{padding:10px 20px;border:1px solid var(--bd);border-radius:var(--r);background:var(--sf);color:var(--tx);font-family:var(--sans);font-size:14px;font-weight:600;cursor:pointer;transition:all 0.15s;display:flex;align-items:center;gap:6px;}
  .btn:hover{background:var(--sf2);border-color:var(--bda);}
  .btn:active{transform:scale(0.97);}
  .btn.pri{background:var(--ac);color:var(--bg);border-color:var(--ac);}
  .btn.pri:hover{background:var(--acd);}
  .btn:disabled{opacity:0.4;cursor:not-allowed;transform:none;}
  .spd{display:flex;align-items:center;gap:10px;margin-bottom:24px;padding:14px 16px;background:var(--sf);border:1px solid var(--bd);border-radius:var(--r);}
  .spd-l{font-size:13px;font-weight:600;color:var(--txd);min-width:50px;}
  input[type=range]{flex:1;-webkit-appearance:none;height:4px;background:var(--sf3);border-radius:2px;outline:none;}
  input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:16px;height:16px;border-radius:50%;background:var(--ac);cursor:pointer;}
  .spd-v{font-family:var(--mono);font-size:13px;color:var(--ac);min-width:55px;text-align:right;}
  .vsel{margin-bottom:24px;}
  .vsel label{display:block;font-size:13px;font-weight:600;color:var(--txd);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.5px;}
  select{width:100%;padding:10px 14px;background:var(--sf);border:1px solid var(--bd);border-radius:var(--r);color:var(--tx);font-family:var(--mono);font-size:13px;}
  select:focus{outline:none;border-color:var(--ac);}
  .isec{margin-bottom:24px;}
  .isec label{display:block;font-size:13px;font-weight:600;color:var(--txd);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.5px;}
  .taw{position:relative;}
  textarea{width:100%;min-height:220px;padding:16px;background:var(--sf);border:1px solid var(--bd);border-radius:var(--r);color:var(--tx);font-family:var(--mono);font-size:13px;line-height:1.7;resize:vertical;}
  textarea:focus{outline:none;border-color:var(--ac);box-shadow:0 0 0 3px var(--acg);}
  textarea::placeholder{color:var(--txm);}
  .cc{position:absolute;bottom:10px;right:14px;font-family:var(--mono);font-size:11px;color:var(--txm);pointer-events:none;}
  .uz{margin-bottom:24px;padding:20px;border:2px dashed var(--bd);border-radius:var(--r);text-align:center;color:var(--txd);font-size:14px;cursor:pointer;transition:border-color 0.2s,background 0.2s;}
  .uz:hover{border-color:var(--acd);background:var(--acg);}
  .uz.dg{border-color:var(--ac);background:var(--acg);}
  .uz input{display:none;}
  details.ls{margin-top:8px;}
  details.ls summary{font-size:13px;font-weight:600;color:var(--txd);cursor:pointer;padding:8px 0;text-transform:uppercase;letter-spacing:0.5px;}
  .lb{max-height:200px;overflow-y:auto;padding:12px;background:var(--sf);border:1px solid var(--bd);border-radius:var(--r);font-family:var(--mono);font-size:11px;line-height:1.8;color:var(--txd);}
  .le .ts{color:var(--txm);}.le.error{color:var(--dn);}.le.success{color:var(--ac);}.le.warn{color:var(--wn);}
  ::-webkit-scrollbar{width:6px;}::-webkit-scrollbar-track{background:var(--sf);}::-webkit-scrollbar-thumb{background:var(--bd);border-radius:3px;}
  @media(max-width:600px){.app{padding:20px 14px 60px;}.hdr h1{font-size:22px;}.btn{padding:8px 14px;font-size:13px;}}
</style>
</head>
<body>
<div class="app">
  <div class="hdr">
    <h1>// text_reader</h1>
    <p class="sub">Paste text. Generate audio. Listen anywhere.</p>
    <span class="tag">cloud TTS (edge neural voices)</span>
  </div>
  <div class="sbar">
    <div class="dot" id="sDot"></div>
    <div class="st" id="sTxt">Ready. Paste text and hit Generate.</div>
    <div class="sr" id="sRate">185 wpm</div>
  </div>
  <div class="prog" id="progSec" style="display:none;">
    <div class="pbar"><div class="pfill" id="pFill"></div></div>
    <div class="pinf"><span id="pInfo">Rendering...</span><span id="pPct">0%</span></div>
  </div>
  <div class="player-wrap hidden" id="playerWrap">
    <div class="player-label">Your audio</div>
    <div class="player-info" id="playerInfo"></div>
    <audio id="audioPlayer" controls preload="auto"></audio>
    <br>
    <a class="dl-link" id="dlLink" href="#" download>Download M4A</a>
  </div>
  <div class="ctrls">
    <button class="btn pri" id="bGen" onclick="doGenerate()">&#9654; Generate Audio</button>
  </div>
  <div class="spd">
    <span class="spd-l">Speed</span>
    <input type="range" id="rSlider" min="80" max="350" value="185" oninput="$('rVal').textContent=this.value+' wpm';$('sRate').textContent=this.value+' wpm';">
    <span class="spd-v" id="rVal">185 wpm</span>
  </div>
  <div class="vsel">
    <label>Voice</label>
    <select id="vSel"></select>
  </div>
  <div class="isec">
    <label>Paste text</label>
    <div class="taw">
      <textarea id="tIn" placeholder="Paste up to 500k characters..."></textarea>
      <div class="cc" id="cCnt">0</div>
    </div>
  </div>
  <div class="uz" id="uZone" onclick="document.getElementById('fIn').click()">
    Drop a .txt file here or click to browse
    <input type="file" id="fIn" accept=".txt,.md,.py,.js,.html,.css,.json,.csv,.log,.xml,.yaml,.yml" onchange="doUploadGen(this.files[0])">
  </div>
  <details class="ls">
    <summary>Activity Log</summary>
    <div class="lb" id="lBox"></div>
  </details>
</div>
<script>
const $=id=>document.getElementById(id);
let pollTimer=null;

async function doGenerate(){
  const t=$('tIn').value.trim();
  if(!t){addLog('No text','warn');return;}
  $('bGen').disabled=true;addLog(`Sending ${t.length.toLocaleString()} chars...`);setStatus('rendering','Sending...');
  try{
    const r=await(await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
      text:t,
      rate:parseInt($('rSlider').value),
      voice:$('vSel').value
    })})).json();
    if(r.error){addLog('Error: '+r.error,'error');$('bGen').disabled=false;setStatus('idle','Error');return;}
    addLog(`Job started: ${r.chars.toLocaleString()} chars`,'success');
    $('progSec').style.display='block';$('playerWrap').classList.add('hidden');
    startPolling(r.job_id);
  }catch(e){addLog('Failed: '+e.message,'error');$('bGen').disabled=false;setStatus('idle','Error');}
}

async function doUploadGen(f){
  if(!f)return;$('bGen').disabled=true;addLog(`Uploading ${f.name}...`);setStatus('rendering','Uploading...');
  const fd=new FormData();fd.append('file',f);
  try{
    const r=await(await fetch('/api/upload_generate',{method:'POST',body:fd})).json();
    if(r.error){addLog('Error: '+r.error,'error');$('bGen').disabled=false;setStatus('idle','Error');return;}
    addLog(`Job started from ${r.filename}`,'success');
    $('progSec').style.display='block';$('playerWrap').classList.add('hidden');
    startPolling(r.job_id);
  }catch(e){addLog('Failed: '+e.message,'error');$('bGen').disabled=false;setStatus('idle','Error');}
}

function startPolling(id){if(pollTimer)clearInterval(pollTimer);pollTimer=setInterval(()=>pollJob(id),500);}

async function pollJob(id){
  try{
    const r=await(await fetch(`/api/job/${id}`)).json();
    if(r.state==='rendering'){
      $('pFill').style.width=r.progress+'%';$('pPct').textContent=r.progress+'%';
      $('pInfo').textContent=`Rendering chunk ${r.current_chunk}/${r.total_chunks}`;
      setStatus('rendering',`Rendering ${r.current_chunk}/${r.total_chunks}...`);
    } else if(r.state==='done'){
      clearInterval(pollTimer);
      $('pFill').style.width='100%';$('pPct').textContent='100%';$('pInfo').textContent='Done!';
      setStatus('done',`Ready. ${r.duration_sec}s of audio.`);$('bGen').disabled=false;
      const url=`/api/audio/${id}`;
      $('audioPlayer').src=url;$('dlLink').href=url;$('dlLink').download=r.audio_filename||'reading.m4a';
      $('playerInfo').textContent=`${r.duration_sec}s | ${r.total_chars.toLocaleString()} chars | ${r.total_chunks} chunks | AAC`;
      $('playerWrap').classList.remove('hidden');
      addLog(`Done! ${r.duration_sec}s audio ready.`,'success');
    } else if(r.state==='error'){
      clearInterval(pollTimer);setStatus('error','Failed: '+r.error);
      $('bGen').disabled=false;addLog('Failed: '+r.error,'error');
    }
  }catch(e){}
}

function setStatus(s,t){$('sDot').className='dot '+(s==='rendering'?'rendering':s==='done'?'done':s==='error'?'error':'');$('sTxt').textContent=t;}
function addLog(m,c=''){const b=$('lBox'),d=document.createElement('div');d.className='le '+c;d.innerHTML=`<span class="ts">${new Date().toLocaleTimeString()}</span> ${m}`;b.appendChild(d);b.scrollTop=b.scrollHeight;}

$('tIn').addEventListener('input',function(){$('cCnt').textContent=this.value.length.toLocaleString();});
const uz=$('uZone');
uz.addEventListener('dragover',e=>{e.preventDefault();uz.classList.add('dg');});
uz.addEventListener('dragleave',()=>uz.classList.remove('dg'));
uz.addEventListener('drop',e=>{e.preventDefault();uz.classList.remove('dg');if(e.dataTransfer.files.length)doUploadGen(e.dataTransfer.files[0]);});

// Load voices
(async()=>{
  try{
    const d=await(await fetch('/api/voices?locale=en')).json();
    const s=$('vSel');s.innerHTML='';
    // Sort: Neural voices first, then by name
    const sorted=d.voices.sort((a,b)=>{
      const aN=a.short_name.includes('Neural');
      const bN=b.short_name.includes('Neural');
      if(aN&&!bN)return -1;if(!aN&&bN)return 1;
      return a.name.localeCompare(b.name);
    });
    sorted.forEach(v=>{
      const o=document.createElement('option');
      o.value=v.short_name;
      o.textContent=`${v.name} (${v.gender})`;
      if(v.short_name==='en-US-AndrewNeural')o.selected=true;
      s.appendChild(o);
    });
    addLog(`Loaded ${sorted.length} voices`);
  }catch(e){addLog('Voice load failed','error');}
})();

addLog('Text Reader ready. Cloud rendering with neural voices.','success');
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def index():
    return FRONTEND_HTML

if __name__ == "__main__":
    log.info(f"Starting on {CONFIG['host']}:{CONFIG['port']}")
    uvicorn.run(app, host=CONFIG["host"], port=CONFIG["port"], log_level="warning")
