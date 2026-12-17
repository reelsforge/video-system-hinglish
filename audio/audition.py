"""Audition Edge TTS (Indian voices) or Kokoro voices on a line.
Usage:
  uv run --with edge-tts --with numpy --with soundfile audition.py OUTDIR "text" en-IN-PrabhatNeural hi-IN-MadhurNeural
"""
import asyncio, os, subprocess, sys
import numpy as np, soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
out, text, voices = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True)
k = None
for v in voices:
    for speed in (1.0, 1.15):
        if "Neural" in v or v.startswith("edge:"):
            import edge_tts
            vid = v.split(":", 1)[1] if v.startswith("edge:") else v
            rate = f"{int(round((speed - 1.0) * 100)):+d}%"
            async def _gen():
                c = edge_tts.Communicate(text, vid, rate=rate, boundary="WordBoundary")
                buf = bytearray()
                async for m in c.stream():
                    if m["type"] == "audio":
                        buf.extend(m["data"])
                return bytes(buf)
            mp3 = asyncio.run(_gen())
            sr = 48000
            p = subprocess.run(["ffmpeg", "-v", "error", "-f", "mp3", "-i", "pipe:0", "-ar", str(sr), "-ac", "1", "-f", "f32le", "pipe:1"],
                               input=mp3, capture_output=True, check=True)
            s = np.frombuffer(p.stdout, dtype=np.float32).copy()
        else:
            if k is None:
                from kokoro_onnx import Kokoro
                k = Kokoro(os.path.join(HERE, "models/kokoro-v1.0-timed.onnx"), os.path.join(HERE, "models/voices-v1.0.bin"))
            s, sr = k.create(text, voice=v, speed=speed, lang="en-us" if v.startswith("a") else "en-gb")
        thr = 0.01 * np.abs(s).max()
        idx = np.where(np.abs(s) > thr)[0]
        t = s[idx[0]:idx[-1] + 1] if len(idx) else s
        dur = len(t) / sr
        nw = len(text.split())
        print(f"{v} speed={speed} dur={dur:.2f}s wpm={nw / dur * 60:.0f} peak={np.abs(t).max():.2f}")
        sf.write(os.path.join(out, f"{v}_{speed:.2f}.wav"), t, sr)
