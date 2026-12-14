pet-rock is rebuilt with the four fact-check lines. Lines 1, 8, 9 and 13 come from the updated `film.json`.

**Files:** `films/pet-rock/timings.json`, `films/pet-rock/audio/voice.wav` and `films/pet-rock/audio/scratch_mix.wav`.
- Loudness is −14.00 LUFS integrated with a true peak of −1.3 dBTP.
- The voice sits 18.7 dB above the music and 21 dB above the effects.
- The kontiki and whale-test locked files are byte-identical.

**Totals**
- Duration is 60.7917 s at 24 fps. Speech ends at 57.78 s, then the 3.0 s tail.
- There are 177 words, at 3.06 words per second overall. The command line runs at about 1.9 w/s and the last line at about 2.8 w/s.

**Shot starts (s, then length)**
| Shot | Start | Length | Shot | Start | Length | Shot | Start | Length |
|---|---|---|---|---|---|---|---|---|
| S1 | 0.000 | 1.99 | S11 | 17.693 | 1.81 | S21 | 38.327 | 2.66 |
| S2 | 1.985 | 2.65 | S12 | 19.500 | 3.36 | S22 | 40.989 | 1.30 |
| S3 | 4.635 | 1.20 | S13 | 22.862 | 1.43 | S23 | 42.284 | 1.00 |
| S4 | 5.837 | 1.17 | S14 | 24.292 | 1.65 | S24 | 43.281 | 2.35 |
| S5 | 7.007 | 2.74 | S15 | 25.939 | 1.76 | S25 | 45.633 | 2.28 |
| S6 | 9.744 | 2.17 | S16 | 27.699 | 1.32 | S26 | 47.910 | 1.53 |
| S7 | 11.914 | 1.98 | S17 | 29.016 | 1.60 | S27 | 49.437 | 1.77 |
| S8 | 13.891 | 1.63 | S18 | 30.613 | 3.38 | S28 | 51.204 | 2.36 |
| S9 | 15.516 | 1.06 | S19 | 33.993 | 2.18 | S29 | 53.566 | 2.22 |
| S10 | 16.578 | 1.12 | S20 | 36.175 | 2.15 | S30 | 55.781 | 5.05 |

- **S7 beats:** "The walking." 11.914, "The feeding." 12.614, "The mess." 13.244.
- **S28 beats:** "He sold the box." 51.204, "The joke." 52.269, "The story." 52.824.
- **Under 0.7 s:** none. The shortest is S23 at 1.00 s.
- **Over 3.5 s:** only S30, at 5.05 s, but 3.0 s of that is the tail. S18 at 3.38 s and S12 at 3.36 s are close to the limit.

**Measured pauses**
- 0.335 s before "A million times."
- 0.29 s after "Sit." and after "Stay."
- 0.33 s after "Play dead." and after "Roll over?"
- 0.44 s after "It's a rock."
- 0.53 s before "And he never really sold a rock."
- 0.315 s between the two sentences of the last line, which is read at 0.85 speed and half a semitone lower.

**Events (s):** 22 in `timings.json`, each with a frame number.
| Event | Time | Event | Time | Event | Time |
|---|---|---|---|---|---|
| paper rip | 0.15 | tick on "sits" | 31.558 | phone | 41.739 |
| box pop + glint | 1.985 | tick on "stays" | 33.184 | applause | 42.489 |
| register on "A million times" | 4.635 | bell on "natural" | 35.513 | register on "till" | 45.181 |
| rock clunk (then 0.5 s of nothing) | 16.14 | roll | 36.175 | counter run-up | 45.633 |
| group laugh | 17.003 | roll stop | 36.825 | stamp on "million" | 47.028 |
| typewriter | 18.978 | stamp on "hundreds" | 40.302 | final chime | 57.714 |
| surf | 19.5 | newspaper slam | 41.189 | | |
| stones pour | 20.59 | | | | |
| small stamp on "manual" | 30.016 | | | | |
- The page-count counter is gone.
- The counter run-up on "By" stays, because your original brief asked for it on S25.

**Read-aloud check (whisper on the scratch mix)**
- base.en returns the whole script word for word, except "writing" heard as "riding" (flapped t) and "bar" heard as "ball".
- small.en hears "Sit. It sits." as "sit and it sits", and drops the "A" from "A carry box". Everything else is correct.
- **"Sit. It sits. Stay. It stays." is fixed.** Kokoro had been merging "Sit It" into something heard as "said it". Each phrase is now voiced separately at speed 1.0 and joined with fixed silences, and dry whisper reads it correctly on both models.
- "cent" heard as "sent" is a homophone and is fine.
- Line 1 has the 0.3 s beat before "A million times." It runs at 2.3 words per second, a little slow, because "1975" is spoken as "nineteen seventy-five" and gets a small pause after it.

**Code changes in `video-system/audio`**
- `narrate.py`: each segment can now have `parts`, phrases voiced separately and joined with fixed silences. Inserted pauses can also take a `search` window, the range in which the cut point is looked for.
- `align.py`: after the end of a sentence, the word-boundary search now looks back 0.4 s. This lets it find a real pause that Kokoro reports late.
- `plans/pet-rock.json` is updated for the new lines and events.

**Music plan (scratch bed is a lounge sketch: Rhodes chords and a walking bass)**
1. **Style:** a dry 1970s lounge combo at about 104 BPM in F (Fmaj7–Dm7–Gm7–C7). Plucked upright walking bass, brushed snare with a soft hi-hat on 2 and 4, Rhodes comping with tremolo, and a muted trumpet playing a sly four-note motif.
2. **Motif:** it states itself on S2–S3 and comes back as a smug button after the big laughs (S10 and S19).
3. **Gags:** each one lands on a frame. The band stops dead for the rock clunk on S9 and the 0.5 s of nothing. The ticks on S18 fall between notes. There is a bass slide for the roll on S20. A hit lands with each stamp on S21 and S25, and the snare builds with the counter run-up.
4. **Near silence:** S13 ("A rock is worth nothing.") and S27 ("And he never really sold a rock.") are left to a held room tone or a single soft Rhodes note.
5. **Ending:** from S28 the band settles. S29–S30 get a slower, warmer Rhodes voicing over a bass pedal, and the final chord and the soft chime ring into the 3 s tail.
