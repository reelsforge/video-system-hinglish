All four fixes are done, and public names and signatures are unchanged. Caches are freshly prewarmed (detail 1 and 2), `props_sheet.png` and `rock_closeup.png` are re-rendered, and `props_test.mp4` is re-rendered too because it uses these props. I looked at every affected render at full size.

1. **Facts on screen:**
   - `order_form`: the QTY value is now a handwritten pen scribble of loops and a swash, with no number. SHIP now reads "1975".
   - `newspaper`: the dateline now reads just "1975". "15¢" and "LATE EDITION" are unchanged.
2. **Rock at 4× zoom:** the light/dark grey boundary is now a smooth curve. Hatch marks and dots are kept, and the bottom spur is gone. One small leftover: the bottom outline has a slight width wobble, which reads as hand-drawn line.
3. **`wrapping_paper`:** until the tear starts (k < 0.15) it draws the uncut paper as one piece, so no box shows along the tear. After that the two halves overlap by 6 units, and each torn edge is drawn on its own half.
4. **`box_open` flaps:** the chewed right-flap edge is gone. Ink bits and small patches left by shavings that crossed the flap in the drawing are removed, and the flap outline is now a straight-edged panel. The flap hatch marks are kept.
   - Not fully fixed: one inner crease line stays on the right flap. It comes from the drawing and reads as a fold.
   - Not fully fixed: a faint darker patch, about 15 units across, stays at the right flap's lower corner while it folds.

Files changed: `props.py` and `props_gfx.py` in `toon/toon/films/pet_rock/`. Proofs are in `films/pet-rock/out/props/`.
