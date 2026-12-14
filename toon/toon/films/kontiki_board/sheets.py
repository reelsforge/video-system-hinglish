"""Board sheets, contact sheet and the timing table for the Kon-Tiki animatic.

    PYTHONPATH=. uv run python -m toon.films.kontiki_board.sheets [--table-only] [--contact]
"""
from __future__ import annotations

import argparse
import json
import textwrap
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from toon.stage.compose import render_frame

from . import film as FM
from .rough import rgb

FONT = "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"
SC = 0.22
PW, PH = int(1080 * SC), int(1920 * SC)
fps = FM.fps


def font(n):
    return ImageFont.truetype(FONT, n)


def still(i):
    return render_frame(FM.frame_spec(i), scale=SC, finish=FM.finish, caption_style=FM.caption_style)


def shot_words(st):
    if st.w0 is None:
        return ""
    ws = [w.w for w in FM.T.words if st.f0 <= w.f0 < st.f1]
    return " ".join(ws) if ws else "(no words: " + str(st.spec.get("words", ""))[:40] + ")"


def table():
    rows, prev = [], None
    for st in FM.T.shots:
        p = FM.plans[st.id]
        n = st.f1 - st.f0
        beats = sorted({b for b in p.beats if st.f0 <= b < st.f1} | {st.f0})
        gaps = [b - a for a, b in zip(beats, beats[1:] + [st.f1])]
        flags = []
        if n < 0.7 * fps:
            flags.append("<0.7s")
        if n > 3 * fps:
            flags.append(">3s")
        if prev is not None and prev == p.size:
            flags.append("same framing as previous")
        if max(gaps) > 1.2 * fps:
            flags.append(f"nothing new {max(gaps) / fps:.1f}s")
        rows.append(dict(id=st.id, start=round(st.f0 / fps, 2), dur=round(n / fps, 2), frames=n, framing=p.framing,
                         size=p.size, move=p.move, enter=p.enter_note, flags=flags, words=shot_words(st), change=p.change))
        prev = p.size
    return rows


def _end_rect(p, st, k, d):
    """Draw the shot's end framing (subject plane) on its first key panel, plus a centre arrow."""
    c0 = p.rig.at(k)
    c1 = p.rig.at(st.f1 - 1)
    if abs(np.log(c1.zoom / c0.zoom)) < 0.04 and abs(c1.x - c0.x) * c0.zoom < 25 and abs(c1.y - c0.y) * c0.zoom < 25:
        return

    def scr(x, y):
        return (PW / 2 + (x - c0.x) * c0.zoom * SC, PH / 2 + (y - c0.y) * c0.zoom * SC)
    hw, hh = 540 / c1.zoom, 960 / c1.zoom
    a, b = scr(c1.x - hw, c1.y - hh), scr(c1.x + hw, c1.y + hh)
    col = (229, 84, 43)
    for t in range(3):
        d.rectangle([a[0] + t, a[1] + t, b[0] - t, b[1] - t], outline=col)
    s0, s1 = scr(c0.x, c0.y), scr(c1.x, c1.y)
    if abs(s1[0] - s0[0]) + abs(s1[1] - s0[1]) > 8:
        d.line([s0, s1], fill=col, width=4)
        d.ellipse([s1[0] - 6, s1[1] - 6, s1[0] + 6, s1[1] + 6], fill=col)


def block(st, imgs):
    p = FM.plans[st.id]
    keys = [k for k in p.keys if st.f0 <= k < st.f1][:3] or [st.f0 + st.n // 2]
    BW = 2 * PW + 14
    kw = PW if len(keys) <= 2 else int((BW - 20) / 3)
    kh = int(kw * 16 / 9)
    H = PH + 190
    im = Image.new("RGB", (BW, H), (250, 247, 238))
    d = ImageDraw.Draw(im)
    x = (BW - (len(keys) * kw + (len(keys) - 1) * 10)) // 2
    for j, k in enumerate(keys):
        fr = Image.fromarray(imgs[k]).resize((kw, kh), Image.LANCZOS) if kw != PW else Image.fromarray(imgs[k])
        pd = ImageDraw.Draw(fr)
        if j == 0:
            if kw == PW:
                _end_rect(p, st, k, pd)
        pd.text((6, 4), "AB C"[j] if j < 4 else "", fill=(229, 84, 43), font=font(22))
        im.paste(fr, (x, 8))
        d.rectangle([x - 1, 7, x + kw, 8 + kh], outline=(68, 82, 108), width=2)
        d.text((x, 12 + kh), f"f{k} {k / fps:.2f}s", fill=(110, 110, 110), font=font(14))
        x += kw + 10
    n = st.f1 - st.f0
    y = PH + 28
    d.text((6, y), f"{st.id}", fill=(229, 84, 43), font=font(26))
    d.text((90, y + 4), f"{n / fps:.2f}s  {n}f   @{st.f0 / fps:.2f}s   {p.framing}", fill=(40, 48, 64), font=font(15))
    wtxt = "“" + shot_words(st) + "”"
    for k, ln in enumerate(textwrap.wrap(wtxt, 62)[:2]):
        d.text((6, y + 32 + 18 * k), ln, fill=(40, 48, 64), font=font(15))
    mv = f"CAM: {p.move}   IN: {p.enter_note}"
    for k, ln in enumerate(textwrap.wrap(mv, 66)[:3]):
        d.text((6, y + 72 + 17 * k), ln, fill=(90, 100, 120), font=font(14))
    if p.change:
        for k, ln in enumerate(textwrap.wrap("CHANGED: " + p.change, 70)[:2]):
            d.text((6, y + 124 + 16 * k), ln, fill=(180, 70, 40), font=font(13))
    return im


def _render_many(frames):
    return {i: still(i) for i in frames}


def sheets():
    need = sorted({k for st in FM.T.shots for k in (FM.plans[st.id].keys or [st.f0 + st.n // 2]) if st.f0 <= k < st.f1} |
                  {st.f0 + st.n // 2 for st in FM.T.shots})
    FM.prewarm()
    imgs = _render_many(need)
    blocks = [block(st, imgs) for st in FM.T.shots]
    per, cols = 12, 4
    out = []
    for sh in range(0, len(blocks), per):
        bl = blocks[sh:sh + per]
        bw, bh = bl[0].size
        rows = (len(bl) + cols - 1) // cols
        W, H = cols * (bw + 24) + 24, rows * (bh + 24) + 110
        im = Image.new("RGB", (W, H), rgb("#e8e2d2"))
        d = ImageDraw.Draw(im)
        d.text((24, 24), f"KON-TIKI  storyboard {FM.VERSION}  sheet {sh // per + 1} of {(len(blocks) + per - 1) // per}   "
                         f"(timing: {FM.T.source})   orange box = end framing of the move", fill=(40, 48, 64), font=font(34))
        for k, b in enumerate(bl):
            im.paste(b, (24 + (k % cols) * (bw + 24), 90 + (k // cols) * (bh + 24)))
        p = FM.OUT / f"board_{FM.VERSION}_sheet_{sh // per + 1}.png"
        im.save(p)
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-only", action="store_true")
    ap.add_argument("--contact", action="store_true")
    a = ap.parse_args()
    FM.OUT.mkdir(parents=True, exist_ok=True)
    rows = table()
    (FM.OUT / f"timing_table_{FM.VERSION}.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['id']:5} {r['start']:6.2f} {r['dur']:5.2f} {r['frames']:3d}  {r['size']:7} {r['framing'][:34]:34} | {r['move'][:44]:44} | {', '.join(r['flags'])}")
    print("notes:", FM.T.notes)
    if a.contact:
        from toon.stage.encode import contact_sheet
        print(contact_sheet(FM.out_path, FM.OUT / f"animatic_{FM.VERSION}_contact.png", every_s=0.5, cols=12, thumb_w=160))
        return
    if not a.table_only:
        for p in sheets():
            print(p)


if __name__ == "__main__":
    main()
