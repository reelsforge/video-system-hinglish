---
name: toon-story
description: Write the story, fact sheet, narration script and shot list for a code-drawn cartoon short (vertical, 40–60 seconds, narrated, yellow captions) in the video-system project. Use when the user says "write a story", "new video", "story for my page", "script for a cartoon short", "make a video about X", or gives a topic, brand or person and wants a short film. Produces films/<slug>/film.json, which the toon-film skill then produces. Use this BEFORE toon-film.
---

# toon-story: the story, facts, script and shot list

You are the writer and director. The output of this skill is one file, `films/<slug>/film.json`, plus a short summary for the user to approve. Nothing is drawn or rendered here.

The worked example is `films/pet-rock/film.json`. Read it before writing a new one and match its structure exactly.

## 1. Pick the story

The films that work are **true business or history stories with a twist**, told about one active person, that end on a lesson the page owner sells. The page is about making brands famous, so the last line should be a truth about branding, marketing or selling.

A story qualifies only if all of these hold:

- It is true and checkable. A named person, a year, at least three hard numbers (price, quantity, time).
- One line can state the twist: something worthless, ignored or laughed at wins. Pet Rock: "a man sold a million ordinary rocks at four dollars each."
- The opening image is strange or extreme by itself, with no explanation needed.
- Every beat can be shown with objects and faces. If a beat is an abstract idea (strategy, positioning, "the market shifted"), it does not qualify.
- **It can be staged with the cast, props and sets that exist** (see section 5), or the user has supplied drawings for the new ones. Say plainly which it is before writing.

Offer the user two or three candidate stories in one line each with the twist and the closing lesson, recommend one, and write that one unless they pick another.

## 2. Fact sheet first

Before writing any narration, write `facts_to_verify`: every claim the script will make (dates, prices, quantities, names, places, the order of events), each with a source. Use web search. Then run the fact check:

- A number that sources disagree on is replaced by a safe wording ("hundreds", "more than a million") or dropped. Pet Rock examples that were wrong in the first draft: "a million Americans" (it was a million rocks, not a million buyers), "straw" (it was wood shavings), "thirty-two page manual" (sources give 32, 36 or 21), "the first big store orders five hundred" (500 or 1,000; "first" had no source).
- A claim with no source is removed, however good it sounds.
- Record the result in `fact_check` (`date`, `safe_numbers`, `verdict`).

Never invent a quote, a number or a detail. If the real story lacks a beat you want, restructure; do not fabricate.

## 3. Write the script

- **Length:** 12–20 lines. About 2.9 spoken words per second with the comic pauses this style uses: 115–130 words for 40–45 seconds, 170–180 words for 60 seconds. Shorter is faster to produce; default to 40–45 seconds unless the user asks for a full minute.
- **Line 1, the hook (done by 4 seconds):** the strangest true moment, present tense, with a number. "Christmas, 1975. Americans are paying four dollars for a rock. A million times."
- **Line 2:** jump back. Who this is, in one line, as an underdog. "Eight months earlier, Gary is a broke ad writer in a California bar."
- **Middle:** what they did, in small physical steps. Short sentences. Fragments are good: "The walking. The feeding. The mess."
- **One running gag** that pays off three times (Pet Rock: the training commands: "Sit. It sits. Stay. It stays.").
- **The rise:** three quick escalations, each one line ("Then a department store… Then the newspapers… Then television.").
- **The turn:** one quiet line that reframes everything ("And he never really sold a rock.").
- **Last line:** the lesson, as a plain sentence the viewer can repeat. Then an end card of two short lines (Pet Rock: "Your product is the rock. Your brand is the box.").
- Present tense throughout. No adjectives doing the work of a picture. At least three numbers per 100 words.
- **Every clause must be something a viewer can see.** For each sentence ask "what is on screen?" If the answer is "the narrator talking", rewrite it.
- Read each line aloud for the text-to-speech voice: no tongue twisters, no brackets, no abbreviations, years written so they can be spoken.

## 4. Shot list

Break the script into shots: one shot per sentence or clause, 1–3 seconds each, about 1.5 shots per line. A 45-second film is 18–22 shots; 60 seconds is about 30.

Each shot in `shots[]` has exactly these keys: `id` (S1…), `line` (script line index), `words` (the exact words spoken during it), `framing`, `on_screen`, `expression`, `action`, `camera`, `set`.

Rules that come from measured reference films and from mistakes already made:

- The camera always moves: a push-in or a pull-out on every shot. The only exceptions are deliberate dead-still holds for a joke, marked as such (at most two per film).
- Alternate framings: close-up of a face, insert of an object, wide of a room. Never three of the same in a row.
- One idea per shot. One thing moves; it moves fast (2–3 frames) and then holds.
- Hard cuts by default. Mark a whip transition only on a change of place or time, at most six in a film.
- Faces need a reason to change: write the expression before and after, and the word it changes on.
- **No hands doing things in close-up.** Objects move by themselves: the rock drops onto the bar, the stamp comes down, the paper rips itself. Hand-and-arm acting is the weakest thing this system draws.
- On-screen lettering (signs, cards, headlines) is written out exactly in `on_screen`, is at most four words, and must be historically true (a real date, a real price).
- Repeat one framing later for meaning (Pet Rock S13 and S27 are the same shot of the rock alone; the second time it means something else).
- Leave the bottom fifth of the frame free of important things: captions sit there.

Also fill in `cast` (who appears, with which expressions), `colour_script` (one palette note per sequence) and `end_card`.

## 5. What already exists (a film that uses only these is the fast route)

Cast, props and sets fitted for the Pet Rock film, usable from any film (`toon/toon/films/pet_rock/`; full notes in `films/pet-rock/notes/`):

- **Gary** (1970s ad man, curly hair, moustache): bust with expressions tired, idea, grin, blink; standing figure with poses stand, lift_box, look_down.
- **Three friends at a bar table** (heavy man, woman with glasses, man in a cap): complaining or laughing.
- **A department-store buyer** (sceptical, impressed). **A child hugging a box.**
- **Props:** rock, closed carry box, open box with shavings, booklet, dog on a leash, cat with bowl, chewed slipper, year card, price sign, price tag, command card, tick, gold star, flower, order form, stamp, newspaper, television frame, counter, banknotes, coin, wrapping paper, end card.
- **Sets:** 1970s bar, desk at night or sunset, pebble beach, department store with till and shelves, Christmas living room, television studio.

A story that needs a person, object or place not on this list needs a drawing of it from the user (see the toon-film skill, "New designs"). Do not write such a story and hope; say what is missing first.

## 6. Hand over

1. Run `uv run python tools/new_film.py <slug>` from the project root if the film folder does not exist yet.
2. Write `films/<slug>/film.json`.
3. Check the script gate and report it: word count, estimated length, hook word count, numbers per 100 words, shots count, any clause you could not make visible, any fact left unverified.
4. Show the user the title, the script (numbered lines) and the end card, and ask for approval. Do not start production before the user approves the script: a script change after narration costs a full re-time of the film.
