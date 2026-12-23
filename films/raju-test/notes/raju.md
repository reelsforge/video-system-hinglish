# Raju — Character Sheet & API Notes

Raju is the original code-drawn Indian founder/narrator for `video-system-hinglish`
(warm terracotta-wheatish skin `#e3936b` / `#ba5e3e`, mustard kurta `#f4b942`,
indigo Nehru vest `#2a4f6e` with pocket square, thick expressive eyebrows,
thick Indian moustache, and side-parted dark hair `#24140e`).

## Files
- Character module: `toon/toon/films/indian_cast/raju.py`
- Proof sheet generator: `toon/toon/films/indian_cast/raju_proof.py`
- Showcase reel: `toon/toon/films/raju_test/shots.py` (`films/raju-test/film.json`)
- Proof outputs (rendered on CI): `films/raju-test/out/raju/`

## Public API (`toon.films.indian_cast.raju`)
- `EXPRESSIONS`: `("neutral", "blink", "idea", "grin", "shock")`
- `VIEWS_LIST`: `("front", "34", "profile")`
- `DESIGN["presets"]`: `stand`, `point`, `think`, `look_down`, `celebrate`
- `bust(expr="neutral", view="front", *, x=0.0, y=0.0, z=0.0, scale=1.0, rot=0.0, t=0.0, rim=False, tag="raju") -> list[Placed]`
  - Places Raju's head + Nehru-vest torso with subtle breathing sway.
- `pose(mode="stand", *, x=0.0, y=0.0, z=0.0, scale=1.0, t=0.0, rim=False, tag="raju_fig") -> list[Placed]`
  - Places Raju's full bone-rigged upper-body figure (hips anchored at `(x, y)`).
- `bust_point(name, *, x=0.0, y=0.0, scale=1.0, rot=0.0) -> tuple[float, float]`
  - World coordinates for `'crown'`, `'eye_l'`, `'eye_r'`, `'nose'`, `'mouth'`, `'chin'`.
- `bust_bounds(x=0.0, y=0.0, scale=1.0) -> tuple[float, float, float, float]`
  - Approximate bust bounding box `(x0, y0, x1, y1)`.
- `blink_state(t, times, fps=24) -> str | None`
  - Returns `'blink'` for 2 frames at each timestamp in `times`, else `None`.
- `prewarm() -> None`
  - Pre-caches all head and torso sprites (both `rim=False` and `rim=True`).

## Units, Pivots & Placement Notes
- `bust()` head origin `(0, 0)` is the head center (`crown` at `y=-240`, `chin` at `y=+230`); torso extends down to `y=+630`.
- When placing Raju behind `SA.desk(...)`, use `y=-270, scale=0.85` (or higher up) so the mustard kurta collar and indigo Nehru vest sit cleanly above the desk surface (`y=-245, scale=0.88` puts the chin just touching the desk edge).
- `pose()` anchors `hips` at `(x, y)` with `torso` extending up to `y=-400` and `head` to `y≈-875`. In `desk` stage framing, `y=240.0, scale=0.85` frames the full rigged figure cleanly above the desk.
- Set `rim=True` on warm/sunset backgrounds (`SA.desk(..., mode="sunset")`) to add a warm rim-light edge (`#f5b592`).

## Measured Sprite Metrics (`films/raju-test/out/raju/metrics.json`)
- Torso sprite: `692 x 942 px` (`502,688` opaque px).
- Head sprites (`572 x 612 px` each):
  - `neutral:front` — `37` strokes, `141,857` opaque px, `ink_share=0.2679`, `solid_black_share=0.0478`.
  - `grin:front` — `46` strokes, `141,859` opaque px, `ink_share=0.2825`, `solid_black_share=0.0486`.
  - `shock:front` — `41` strokes, `151,275` opaque px, `ink_share=0.2695`, `solid_black_share=0.0421`.
  - `neutral:34` — `34` strokes, `132,647` opaque px, `ink_share=0.2355`, `solid_black_share=0.0440`.
  - `neutral:profile` — `27` strokes, `114,974` opaque px, `ink_share=0.0907`, `solid_black_share=0.0320`.

## Proof Files & Known Weak Points
- `turnaround_sheet.png` — `neutral` across `front`, `34`, `profile` on cobalt `#1f4fb8`. (`front` and `34` are clean; in `profile` `-78°` view, the `z=0` hair blob projects as a narrow crown strip rather than wrapping the back of the skull — avoid `profile` for close-ups until hair depth is added.)
- `expressions_sheet.png` — all 5 expressions across `front` and `34` plus `rim=True` variants (`idea:34`, `grin:front`).
- `poses_sheet.png` — all 5 bone-rigged presets (`stand`, `point`, `think`, `look_down`, `celebrate`). (In `point`, outstretched fingertips lightly touch the right tile border; in `stand`/`look_down`, `arm_l` at `z=1` tucks behind `torso` at `z=2`.)
- `metrics.json` — per-head `n_strokes`, sprite dimensions, opaque pixel count, ink share, and solid-black share.
