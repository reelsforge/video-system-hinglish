"""Audition Kokoro voices on a line. Usage: uv run --with kokoro-onnx --with soundfile audition.py OUTDIR "text" voice1 voice2 ..."""
import sys, os
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro

HERE = os.path.dirname(os.path.abspath(__file__))
out, text, voices = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True)
k = Kokoro(os.path.join(HERE, "models/kokoro-v1.0-timed.onnx"), os.path.join(HERE, "models/voices-v1.0.bin"))
for v in voices:
    for speed in (1.0,):
        s, sr = k.create(text, voice=v, speed=speed, lang="en-us" if v.startswith("a") else "en-gb")
        # trim silence
        thr = 0.01 * np.abs(s).max()
        idx = np.where(np.abs(s) > thr)[0]
        t = s[idx[0]:idx[-1] + 1]
        dur = len(t) / sr
        nw = len(text.split())
        print(f"{v} speed={speed} dur={dur:.2f}s wpm={nw / dur * 60:.0f} peak={np.abs(t).max():.2f}")
        sf.write(os.path.join(out, f"{v}.wav"), t, sr)
