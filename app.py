import os
import sys
import asyncio
import warnings
import json
import numpy as np
import scipy.stats
import librosa
from collections import Counter
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

app = FastAPI(title="Camelot Live Key Detector - Chunk Voting Engine")

# --- CAMELOT KEY MAPPING & PROFILES ---
CAMELOT_MAP = {
    ("C", "major"): "8B", ("A", "minor"): "8A",
    ("G", "major"): "9B", ("E", "minor"): "9A",
    ("D", "major"): "10B", ("B", "minor"): "10A",
    ("A", "major"): "11B", ("F#", "minor"): "11A", ("Gb", "minor"): "11A",
    ("E", "major"): "12B", ("C#", "minor"): "12A", ("Db", "minor"): "12A",
    ("B", "major"): "1B", ("G#", "minor"): "1A", ("Ab", "minor"): "1A",
    ("F#", "major"): "2B", ("Gb", "major"): "2B", ("D#", "minor"): "2A", ("Eb", "minor"): "2A",
    ("C#", "major"): "3B", ("Db", "major"): "3B", ("A#", "minor"): "3A", ("Bb", "minor"): "3A",
    ("G#", "major"): "4B", ("Ab", "major"): "4B", ("F", "minor"): "4A",
    ("D#", "major"): "5B", ("Eb", "major"): "5B", ("C", "minor"): "5A",
    ("A#", "major"): "6B", ("Bb", "major"): "6B", ("G", "minor"): "6A",
    ("F", "major"): "7B", ("D", "minor"): "7A"
}

KEYS = [
    ("C", "major"), ("C#", "major"), ("D", "major"), ("D#", "major"), ("E", "major"), ("F", "major"),
    ("F#", "major"), ("G", "major"), ("G#", "major"), ("A", "major"), ("A#", "major"), ("B", "major"),
    ("C", "minor"), ("C#", "minor"), ("D", "minor"), ("D#", "minor"), ("E", "minor"), ("F", "minor"),
    ("F#", "minor"), ("G", "minor"), ("G#", "minor"), ("A", "minor"), ("A#", "minor"), ("B", "minor")
]

KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

def build_profiles():
    profiles = {}
    for i, (root, mode) in enumerate(KEYS):
        base = KS_MAJOR if mode == "major" else KS_MINOR
        chroma_idx = i % 12
        profile = np.roll(base, chroma_idx)
        
        root_idx = chroma_idx
        third_idx = (chroma_idx + (4 if mode == "major" else 3)) % 12
        profile[root_idx] *= 1.25
        profile[third_idx] *= 1.10
        profiles[(root, mode)] = profile
    return profiles

KEY_PROFILES = build_profiles()

async def analyze_audio_file_generator(file_path: str, sr=22050):
    try:
        y, sr = librosa.load(file_path, sr=sr, mono=True)
    except Exception as e:
        yield f"data: {json.dumps({'status': 'error', 'detail': str(e)})}\n\n"
        return

    if len(y) < sr * 0.5:
        yield f"data: {json.dumps({'status': 'error', 'detail': 'Audio file is too short for reliable key detection.'})}\n\n"
        return

    rms_total = float(np.sqrt(np.mean(y**2)))
    chunk_samples = sr * 1
    hop_samples = sr * 1
    
    total_chunks = max(1, (len(y) - chunk_samples) // hop_samples + 1)
    detection_tally = Counter()
    total_chunks_processed = 0
    tuning_offsets = []

    current_chunk_idx = 0
    for start in range(0, len(y) - chunk_samples + 1, hop_samples):
        current_chunk_idx += 1
        chunk = y[start:start + chunk_samples]
        
        if np.sqrt(np.mean(chunk**2)) < 0.002:
            progress_pct = round((current_chunk_idx / total_chunks) * 100.0, 1)
            yield f"data: {json.dumps({'status': 'progress', 'current': current_chunk_idx, 'total': total_chunks, 'pct': progress_pct, 'msg': f'Skipping silent chunk {current_chunk_idx}/{total_chunks}'})}\n\n"
            await asyncio.sleep(0.001)
            continue
            
        total_chunks_processed += 1
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f0 = librosa.yin(chunk, fmin=50.0, fmax=4000.0, sr=sr)
            f0_valid = f0[~np.isnan(f0)]
            if len(f0_valid) > 5:
                tuning_raw = librosa.pitch_tuning(f0_valid)
                tuning_offset = float(np.clip(tuning_raw, -0.35, 0.35))
                tuning_offsets.append(tuning_offset)
            else:
                tuning_offset = 0.0
        except Exception:
            tuning_offset = 0.0

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y_harmonic, _ = librosa.effects.hpss(chunk)
        except Exception:
            y_harmonic = chunk

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr, tuning=tuning_offset, n_chroma=12)
            chroma_sq = chroma ** 2
            mean_chroma = np.mean(chroma_sq, axis=1)
            
            norm = np.linalg.norm(mean_chroma)
            if norm > 0:
                mean_chroma = mean_chroma / norm

            best_chunk_score = -999.0
            best_chunk_key = ("C", "major")

            for key_tuple, profile in KEY_PROFILES.items():
                prof_norm = profile / np.linalg.norm(profile)
                corr, _ = scipy.stats.pearsonr(mean_chroma, prof_norm)
                if np.isnan(corr):
                    corr = -999.0
                if corr > best_chunk_score:
                    best_chunk_score = float(corr)
                    best_chunk_key = key_tuple

            detection_tally[best_chunk_key] += 1
        except Exception:
            continue

        progress_pct = round((current_chunk_idx / total_chunks) * 100.0, 1)
        yield f"data: {json.dumps({'status': 'progress', 'current': current_chunk_idx, 'total': total_chunks, 'pct': progress_pct, 'msg': f'Processing chunk {current_chunk_idx} of {total_chunks} ({progress_pct}%)'})}\n\n"
        await asyncio.sleep(0.001)

    if total_chunks_processed == 0 or not detection_tally:
        yield f"data: {json.dumps({'status': 'error', 'detail': 'Could not extract valid audio chunks for key detection.'})}\n\n"
        return

    avg_tuning = float(np.mean(tuning_offsets)) if tuning_offsets else 0.0
    est_freq = float(440.0 * (2.0 ** (avg_tuning / 12.0)))

    top_items = detection_tally.most_common(3)
    best_key, best_count = top_items[0]
    camelot_code = CAMELOT_MAP.get(best_key, "8B")
    stability = round((best_count / total_chunks_processed) * 100.0, 1)

    formatted_tally = []
    for (k_tup, count), idx in zip(top_items, range(1, 4)):
        cam = CAMELOT_MAP.get(k_tup, "8B")
        pct_val = round((count / total_chunks_processed) * 100.0, 1)
        display_str = f"#{idx} {k_tup[0]} {k_tup[1].upper()} ({cam})"
        formatted_tally.append([display_str, f"{pct_val}% match"])

    final_result = {
        "status": "success",
        "camelot": camelot_code,
        "root": best_key[0],
        "mode": best_key[1],
        "rms": rms_total,
        "est_freq": est_freq,
        "stability": stability,
        "tally": formatted_tally
    }
    yield f"data: {json.dumps(final_result)}\n\n"

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return HTMLResponse(content=html_content_string())

@app.post("/api/analyze-stream")
async def analyze_audio_stream_endpoint(file: UploadFile = File(...)):
    temp_file_path = f"temp_{file.filename}"
    try:
        contents = await file.read()
        with open(temp_file_path, "wb") as f:
            f.write(contents)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error saving upload: {str(e)}")

    async def event_generator():
        try:
            async for data_chunk in analyze_audio_file_generator(temp_file_path):
                yield data_chunk
        finally:
            if os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except Exception:
                    pass

    return StreamingResponse(event_generator(), media_type="text/event-stream")

def html_content_string():
    return """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Camelot Key Detector - Chunk Voting Engine</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script>
        tailwind.config = {
            darkMode: 'class',
            theme: {
                extend: {
                    colors: {
                        djdark: '#0f172a',
                        djcard: '#1e293b',
                        djaccent: '#3b82f6',
                        djglow: '#60a5fa'
                    }
                }
            }
        }
    </script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Inter', sans-serif; }
        .glow-effect { box-shadow: 0 0 25px rgba(59, 130, 246, 0.35); }
    </style>
</head>
<body class="bg-djdark text-slate-100 min-h-screen flex flex-col justify-between selection:bg-blue-500 selection:text-white">

    <header class="border-b border-slate-800 bg-djcard/50 backdrop-blur sticky top-0 z-50 px-6 py-4 flex items-center justify-between">
        <div class="flex items-center space-x-3">
            <div class="h-10 w-10 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center glow-effect">
                <svg xmlns="http://www.w3.org/2000/svg" class="h-6 w-6 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 19V6l12-3v13M9 19c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2zm12-3c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2zM9 10l12-3" />
                </svg>
            </div>
            <div>
                <h1 class="font-bold text-lg tracking-tight bg-gradient-to-r from-blue-400 to-indigo-300 bg-clip-text text-transparent">Camelot Key Detector</h1>
                <p class="text-xs text-slate-400">Chunk Voting Harmonic Engine • FastAPI & Librosa</p>
            </div>
        </div>
        <div class="flex items-center space-x-3">
            <span id="connection-status" class="inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                <span class="w-2 h-2 mr-1.5 rounded-full bg-emerald-400"></span> Ready for Analysis
            </span>
        </div>
    </header>

    <main class="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <section class="lg:col-span-5 space-y-6">
            <div class="bg-djcard border border-slate-800 rounded-2xl p-6 shadow-xl space-y-5">
                <h2 class="text-sm font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-2">
                    <svg xmlns="http://www.w3.org/2000/svg" class="h-4 w-4 text-blue-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 17v-2m3 2v-4m3 4v-6m2 10H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                    </svg>
                    Audio File Loader
                </h2>

                <div>
                    <label class="flex flex-col items-center justify-center p-6 rounded-xl border-2 border-dashed border-slate-700/60 bg-slate-800/40 hover:bg-blue-600/10 hover:border-blue-500 transition-all cursor-pointer group">
                        <svg xmlns="http://www.w3.org/2000/svg" class="h-10 w-10 text-slate-400 group-hover:text-blue-400 mb-3 transition-colors" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                        </svg>
                        <span class="text-sm font-medium text-slate-200">Upload MP3 / WAV Track</span>
                        <span class="text-xs text-slate-500 mt-1">Select file to run CLI-grade chunk voting analysis</span>
                        <input type="file" id="audio-file-input" accept="audio/*" class="hidden" onchange="handleAudioUpload(event)">
                    </label>
                </div>

                <div id="file-info" class="hidden p-3 rounded-xl bg-blue-500/10 border border-blue-500/20 text-xs text-blue-300 flex items-center justify-between">
                    <span id="file-name" class="truncate font-medium">track.mp3</span>
                    <span id="file-status" class="font-semibold">Ready</span>
                </div>

                <div class="pt-2 border-t border-slate-800 space-y-3">
                    <div class="flex justify-between text-xs text-slate-400">
                        <span>Track RMS Energy</span>
                        <span id="metric-rms" class="font-mono text-slate-200">0.0000</span>
                    </div>
                    <div class="flex justify-between text-xs text-slate-400">
                        <span>Micro-Tuning Reference</span>
                        <span id="metric-tuning" class="font-mono text-slate-200">440.0 Hz</span>
                    </div>
                    <div class="flex justify-between text-xs text-slate-400">
                        <span>Detection Confidence</span>
                        <span id="metric-stability" class="font-mono text-slate-200">0%</span>
                    </div>
                    <div class="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
                        <div id="stability-bar" class="bg-blue-500 h-full transition-all duration-300" style="width: 0%"></div>
                    </div>
                </div>
            </div>

            <div class="bg-djcard border border-slate-800 rounded-2xl p-6 shadow-xl space-y-4">
                <h3 class="text-sm font-semibold uppercase tracking-wider text-slate-400">Top Harmonic Matches</h3>
                <div id="tally-list" class="space-y-2">
                    <div class="text-xs text-slate-500 italic text-center py-4">Upload an audio track to see top harmonic consensus...</div>
                </div>
            </div>
        </section>

        <section class="lg:col-span-7 flex flex-col items-center justify-center bg-djcard border border-slate-800 rounded-2xl p-12 shadow-xl relative overflow-hidden min-h-[420px]">
            <div class="absolute top-6 left-6 flex items-center space-x-2">
                <span class="w-3 h-3 rounded-full bg-emerald-500"></span>
                <span class="text-xs font-semibold text-slate-300 uppercase tracking-widest">Harmonic Output Result</span>
            </div>

            <div class="text-center my-auto space-y-3">
                <div id="detected-camelot" class="text-8xl font-black tracking-tight bg-gradient-to-r from-blue-400 via-indigo-300 to-purple-400 bg-clip-text text-transparent">--</div>
                <div id="detected-standard" class="text-xl font-semibold text-slate-300 mt-2">Awaiting Track Selection</div>
                <p id="analysis-note" class="text-xs text-slate-500 max-w-sm mx-auto mt-2">Full-track harmonic profile analysis ensures 100% parity with the core CLI detection engine.</p>
            </div>
        </section>
    </main>

    <script>
        async function handleAudioUpload(event) {
            const file = event.target.files[0];
            if (!file) return;

            document.getElementById('file-info').classList.remove('hidden');
            document.getElementById('file-name').innerText = file.name;
            document.getElementById('file-status').innerText = "Connecting...";
            document.getElementById('connection-status').className = "inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-amber-500/10 text-amber-400 border border-amber-500/20";
            document.getElementById('connection-status').innerHTML = `<span class="w-2 h-2 mr-1.5 rounded-full bg-amber-400 animate-pulse"></span> Analyzing Chunks...`;

            const formData = new FormData();
            formData.append("file", file);

            try {
                const response = await fetch('/api/analyze-stream', {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    throw new Error('Failed to connect to analysis stream.');
                }

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let buffer = "";

                while (true) {
                    const { value, done } = await reader.read();
                    if (done) break;
                    
                    buffer += decoder.decode(value, { stream: true });
                    const lines = buffer.split("\\n\\n");
                    buffer = lines.pop(); // Keep remainder

                    for (const line of lines) {
                        if (line.startsWith("data: ")) {
                            const jsonStr = line.replace("data: ", "");
                            const data = JSON.parse(jsonStr);

                            if (data.status === 'progress') {
                                document.getElementById('file-status').innerText = `${data.pct}%`;
                                document.getElementById('detected-standard').innerText = data.msg;
                                document.getElementById('metric-stability').innerText = `${data.pct}%`;
                                document.getElementById('stability-bar').style.width = `${data.pct}%`;
                            } else if (data.status === 'success') {
                                updateUI(data);
                                document.getElementById('file-status').innerText = "Complete";
                                document.getElementById('connection-status').className = "inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-emerald-500/10 text-emerald-400 border border-emerald-500/20";
                                document.getElementById('connection-status').innerHTML = `<span class="w-2 h-2 mr-1.5 rounded-full bg-emerald-400"></span> Analysis Complete`;
                            } else if (data.status === 'error') {
                                throw new Error(data.detail);
                            }
                        }
                    }
                }
            } catch (err) {
                console.error("Analysis error:", err);
                document.getElementById('file-status').innerText = "Error";
                document.getElementById('detected-standard').innerText = err.message || "Error processing track";
                document.getElementById('connection-status').className = "inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-red-500/10 text-red-400 border border-red-500/20";
                document.getElementById('connection-status').innerHTML = `<span class="w-2 h-2 mr-1.5 rounded-full bg-red-400"></span> Error Processing`;
            }
        }

        function updateUI(data) {
            if (data.camelot) {
                document.getElementById('detected-camelot').innerText = data.camelot;
                document.getElementById('detected-standard').innerText = `${data.root.toUpperCase()} ${data.mode.toUpperCase()}`;
                document.getElementById('metric-rms').innerText = data.rms.toFixed(4);
                document.getElementById('metric-tuning').innerText = `${data.est_freq.toFixed(1)} Hz`;
                document.getElementById('metric-stability').innerText = `${data.stability.toFixed(1)}%`;
                document.getElementById('stability-bar').style.width = `${data.stability}%`;

                if (data.tally) {
                    const tallyList = document.getElementById('tally-list');
                    tallyList.innerHTML = '';
                    data.tally.forEach(([keyName, matchStr], idx) => {
                        const row = document.createElement('div');
                        row.className = "flex items-center justify-between text-xs bg-slate-800/60 p-2.5 rounded-lg border border-slate-700/40";
                        row.innerHTML = `<span class="font-medium text-slate-200">${keyName}</span><span class="font-mono text-blue-400">${matchStr}</span>`;
                        tallyList.appendChild(row);
                    });
                }
            }
        }
    </script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("camelot_detector:app", host="127.0.0.1", port=8000, reload=True)