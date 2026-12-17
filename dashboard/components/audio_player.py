"""Interactive HTML5 Audio Player & Waveform Scrubber for Audio Lab (in-memory only)."""

from __future__ import annotations

import base64
import json

import streamlit.components.v1 as components

from backend.models.schemas import AudioSegment

MIME_BY_EXT = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
    "webm": "audio/webm",
}


def render_waveform_audio_player(
    file_bytes: bytes,
    filename: str,
    waveform_preview: list[dict[str, float]],
    segments: list[AudioSegment],
    duration_ms: float,
    seek_to_ms: float | None = None,
) -> None:
    """Render an interactive dark-themed audio player with Play/Pause, Seek, Speed, Volume, and Waveform."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"
    mime = MIME_BY_EXT.get(ext, "audio/wav")
    b64_audio = base64.b64encode(file_bytes).decode("ascii")
    wf_json = json.dumps(waveform_preview)
    seg_json = json.dumps(
        [
            {
                "start_ms": s.start_ms,
                "end_ms": s.end_ms,
                "kind": s.kind,
                "speaker_slot": s.speaker_slot,
                "duration_ms": s.duration_ms,
            }
            for s in segments
        ]
    )
    initial_seek_sec = (seek_to_ms / 1000.0) if seek_to_ms is not None else 0.0

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }}
      body {{
        margin: 0; padding: 0; background: transparent; color: #EDF2FC;
      }}
      .player-shell {{
        background: #151F32;
        border: 1px solid #26334A;
        border-radius: 12px;
        padding: 14px 16px;
      }}
      .wave-wrap {{
        position: relative;
        width: 100%;
        height: 84px;
        background: #101729;
        border: 1px solid #26334A;
        border-radius: 8px;
        overflow: hidden;
        cursor: pointer;
        margin-bottom: 12px;
      }}
      canvas {{
        display: block;
        width: 100%;
        height: 100%;
      }}
      .controls-row {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 12px;
      }}
      .btn-play {{
        background: #6485FF;
        color: #EDF2FC;
        border: none;
        border-radius: 8px;
        padding: 7px 14px;
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        min-width: 84px;
      }}
      .btn-play:hover {{ background: #7794FF; }}
      .time-display {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        color: #9AAAC2;
        min-width: 112px;
      }}
      .seek-slider {{
        flex: 1 1 180px;
        accent-color: #35D5D0;
        cursor: pointer;
      }}
      .ctrl-group {{
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 12px;
        color: #9AAAC2;
      }}
      select {{
        background: #101729;
        color: #EDF2FC;
        border: 1px solid #26334A;
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 12px;
        font-family: 'JetBrains Mono', monospace;
      }}
      .vol-slider {{
        width: 76px;
        accent-color: #6485FF;
      }}
      .legend {{
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        margin-top: 10px;
        font-size: 11px;
        color: #9AAAC2;
      }}
      .dot {{
        display: inline-block;
        width: 8px; height: 8px;
        border-radius: 2px;
        margin-right: 4px;
      }}
    </style>
    </head>
    <body>
      <div class="player-shell">
        <div class="wave-wrap" id="waveWrap" title="Click anywhere on waveform to seek">
          <canvas id="waveCanvas"></canvas>
        </div>
        <div class="controls-row">
          <button class="btn-play" id="playBtn">▶ Play</button>
          <span class="time-display" id="timeDisplay">00:00.0 / 00:00.0</span>
          <input type="range" class="seek-slider" id="seekSlider" min="0" max="1000" value="0" />
          <div class="ctrl-group">
            <span>Speed</span>
            <select id="speedSel" aria-label="Playback speed">
              <option value="0.5">0.5x</option>
              <option value="0.75">0.75x</option>
              <option value="1" selected>1.0x</option>
              <option value="1.25">1.25x</option>
              <option value="1.5">1.5x</option>
              <option value="2">2.0x</option>
            </select>
          </div>
          <div class="ctrl-group">
            <span>Vol</span>
            <input type="range" class="vol-slider" id="volSlider" min="0" max="1" step="0.05" value="1" aria-label="Volume" />
          </div>
        </div>
        <div class="legend">
          <span><span class="dot" style="background:rgba(50,201,151,0.5);"></span>Speech Turn A (Energy Slot)</span>
          <span><span class="dot" style="background:rgba(100,133,255,0.5);"></span>Speech Turn B (Energy Slot)</span>
          <span><span class="dot" style="background:rgba(245,184,75,0.5);"></span>Dead Air (&ge;2.0s)</span>
          <span><span class="dot" style="background:rgba(241,109,120,0.6);"></span>Short Burst / Barge-in</span>
        </div>
        <audio id="audioEl" preload="metadata" src="data:{mime};base64,{b64_audio}"></audio>
      </div>

      <script>
        const waveform = {wf_json};
        const segments = {seg_json};
        const totalDurationMs = {duration_ms};
        const initialSeekSec = {initial_seek_sec};

        const audio = document.getElementById('audioEl');
        const playBtn = document.getElementById('playBtn');
        const timeDisplay = document.getElementById('timeDisplay');
        const seekSlider = document.getElementById('seekSlider');
        const speedSel = document.getElementById('speedSel');
        const volSlider = document.getElementById('volSlider');
        const canvas = document.getElementById('waveCanvas');
        const waveWrap = document.getElementById('waveWrap');

        function fmtTime(sec) {{
          if (!isFinite(sec) || sec < 0) sec = 0;
          const m = Math.floor(sec / 60);
          const s = (sec % 60).toFixed(1).padStart(4, '0');
          return String(m).padStart(2, '0') + ':' + s;
        }}

        function drawWaveform() {{
          const rect = waveWrap.getBoundingClientRect();
          const dpr = window.devicePixelRatio || 1;
          canvas.width = Math.max(300, Math.floor(rect.width * dpr));
          canvas.height = Math.floor(rect.height * dpr);
          const ctx = canvas.getContext('2d');
          ctx.scale(dpr, dpr);
          const w = rect.width;
          const h = rect.height;
          ctx.clearRect(0, 0, w, h);

          const durMs = Math.max(totalDurationMs, (audio.duration || 0) * 1000, 1);

          // Draw VAD segment overlays
          for (const seg of segments) {{
            const x0 = (seg.start_ms / durMs) * w;
            const x1 = (seg.end_ms / durMs) * w;
            const sw = Math.max(1, x1 - x0);
            if (seg.kind === 'speech') {{
              ctx.fillStyle = seg.speaker_slot === 'ai_agent' ? 'rgba(100,133,255,0.18)' : 'rgba(50,201,151,0.18)';
              ctx.fillRect(x0, 0, sw, h);
            }} else if (seg.kind === 'crosstalk_or_barge_in') {{
              ctx.fillStyle = 'rgba(241,109,120,0.28)';
              ctx.fillRect(x0, 0, sw, h);
            }} else if (seg.kind === 'silence' && seg.duration_ms >= 2000) {{
              ctx.fillStyle = 'rgba(245,184,75,0.20)';
              ctx.fillRect(x0, 0, sw, h);
            }}
          }}

          // Draw RMS bars
          if (waveform.length > 0) {{
            let maxRms = 0.01;
            for (const p of waveform) if (p.rms > maxRms) maxRms = p.rms;
            const barW = Math.max(2, w / waveform.length);
            const curMs = (audio.currentTime || 0) * 1000;
            for (let i = 0; i < waveform.length; i++) {{
              const p = waveform[i];
              const x = (p.time_ms / durMs) * w;
              const barH = Math.max(3, (p.rms / maxRms) * (h * 0.78));
              const y = (h - barH) / 2;
              ctx.fillStyle = p.time_ms <= curMs ? '#35D5D0' : '#4E6591';
              ctx.fillRect(x, y, Math.max(1.5, barW - 1), barH);
            }}
          }}

          // Playhead
          const playX = (((audio.currentTime || 0) * 1000) / durMs) * w;
          ctx.strokeStyle = '#EDF2FC';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(playX, 0);
          ctx.lineTo(playX, h);
          ctx.stroke();
        }}

        function updateUI() {{
          const dur = isFinite(audio.duration) && audio.duration > 0 ? audio.duration : (totalDurationMs / 1000);
          const cur = audio.currentTime || 0;
          timeDisplay.textContent = fmtTime(cur) + ' / ' + fmtTime(dur);
          seekSlider.value = dur > 0 ? Math.round((cur / dur) * 1000) : 0;
          drawWaveform();
        }}

        audio.addEventListener('loadedmetadata', () => {{
          if (initialSeekSec > 0 && initialSeekSec < audio.duration) {{
            audio.currentTime = initialSeekSec;
          }}
          updateUI();
        }});
        audio.addEventListener('timeupdate', updateUI);
        audio.addEventListener('ended', () => {{
          playBtn.textContent = '▶ Play';
          updateUI();
        }});

        playBtn.addEventListener('click', () => {{
          if (audio.paused) {{
            audio.play();
            playBtn.textContent = '❚❚ Pause';
          }} else {{
            audio.pause();
            playBtn.textContent = '▶ Play';
          }}
        }});

        seekSlider.addEventListener('input', () => {{
          const dur = isFinite(audio.duration) && audio.duration > 0 ? audio.duration : (totalDurationMs / 1000);
          audio.currentTime = (seekSlider.value / 1000) * dur;
          updateUI();
        }});

        waveWrap.addEventListener('click', (e) => {{
          const rect = waveWrap.getBoundingClientRect();
          const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          const dur = isFinite(audio.duration) && audio.duration > 0 ? audio.duration : (totalDurationMs / 1000);
          audio.currentTime = ratio * dur;
          updateUI();
        }});

        speedSel.addEventListener('change', () => {{
          audio.playbackRate = parseFloat(speedSel.value);
        }});
        volSlider.addEventListener('input', () => {{
          audio.volume = parseFloat(volSlider.value);
        }});

        window.addEventListener('resize', drawWaveform);
        setTimeout(updateUI, 60);
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=168)
