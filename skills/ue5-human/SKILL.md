---
name: ue5-human
description: Make or edit photoreal human characters for Unreal Engine 5, built from free AI-made or scanned heads and MakeHuman bodies on the UE5 mannequin's skeleton, so its animations work at once. Use when asked for a person, NPC, crowd member or human character for an Unreal project, or to change the face, hair, body or clothes of one made with this kit.
---

# UE5 human

Makes a new person from two parts: a head from a freely licensed AI-made or scanned model, reshaped until it is nobody's, and a dressed MakeHuman body standing exactly like Unreal's mannequin. About 57,000 triangles, four materials, three lower levels. A first build takes about one minute, a changed face about 45 seconds; twice that where `bake.dll` does not load.

You write one short file per person, `humans/<who>.py`. Four commands do the rest. Run them from the user's project folder with Python 3.9 or newer; `human.py` stands for `<this skill>/scripts/human.py`.

| Command | Does |
|---|---|
| `human.py init --project X.uproject` | Once per project. Finds Blender and Unreal, sets up the MakeHuman add-on in a Blender profile of its own, saves `humans/settings.json` |
| `human.py new <who> <Sketchfab address>` | Fetches the head, starts the person's file, draws its marks. Run again as `human.py new <who>` to see an edit in seconds |
| `human.py check <who>` | Builds what changed, measures it, draws the pictures, writes the credits |
| `human.py import <who>` | Brings them into Unreal and takes their picture there |

Needs Blender 5.3 or newer and Unreal Engine 5 with its mannequin content. `people/irma.py` in this skill is a finished, commented person file for long hair; `people/omar.py` is one for short hair and a beard.

## Make a person

1. **Settle who it is.** Age, build, clothes, and at least three things that set them apart from the people already in `humans/`. If the user gave references that disagree, ask which one rules what, and write the answer in the person file's first lines. Done when those lines describe them.

2. **Choose the head.** Search `https://api.sketchfab.com/v3/search?type=models&downloadable=true&user=restore50&q=portrait+man` (no token needed; that maker's people suit this kit). For other makers replace `user=restore50` by `license=by`. It has to be a whole standing figure, head to toe: a "portrait" by `restore50` is one, a bust is not and is refused. Take an adult with ordinary hair that is one mass, both ears whole or covered, looking ahead with a closed mouth. Any licence but CC BY and CC0 is refused. Never use a real person's scan or likeness as a source, and never game rips. If the user wants a real person or a known character, take the type (long nose, moustache, lined face) and make someone new.

3. **Fetch it: `human.py new`.** Downloading needs the user's own Sketchfab token in a file outside any repo (`init --token-file`), or they download the glTF by hand and you pass `--zip`. Never print the token.

4. **Mark it.** Open `marks_front.jpg` and `marks_left.jpg`; lines are 100 pixels apart, the ticks at the edge count the hundreds. Edit the person file in this order, running `new <who>` after each: `turn` until the face looks straight ahead and the eyes are level, then `eyes`, then `cut`. Behind long hair, put the throat about 100 pixels behind the tip of the chin and the nape about 280 behind the throat. Then `hairy` and `waste`: the command prints how bright hair and skin are, and `marks_hair.jpg` shows hair red and waste blue from three sides. Done when the crosses sit on the pupils and red covers all the hair, back included, and no skin.

5. **Make the face somebody else's.** Write two or more `moves` on nose, cheeks, jaw, chin or brow, 2 to 5 mm each. Set the body and clothes; the skin follows from age, race and gender.

6. **Build: `human.py check`.** Every line must say PASS. Then open both pictures yourself and go through [REVIEW.md](REVIEW.md) before anyone else sees them. Look up each fault you find in [LESSONS.md](LESSONS.md): most have a known cure. Fix, repeat.

7. **Have it reviewed** by an agent that did not build it, in a fresh context. Give it REVIEW.md, the two pictures, the person file's first lines and anything the user decided. Give it no earlier findings, scores or hopes. Check each fault it reports against the picture before you act: reviewers name faults that are not there, and get directions wrong. If you cannot start another agent, go through REVIEW.md once more yourself, back to front, and tell the user that nobody independent has looked. Stop when a review finds nothing you can confirm, or after three rounds; then show the user what is left.

8. **Import: `human.py import`.** Close the project in the editor first. Open the `unreal_*.png` pictures it takes: the light, the materials and the animations there are what counts. If they differ from Blender's, say so.

9. **Show the user** the pictures from Blender and Unreal, the triangle count, what is still weak and what you did not test. Point to `CREDITS.md`: CC BY makers have to be named wherever the character ships.

## Change a person

Edit their file, then steps 6 to 9. A change to `head` alone reuses the body. When the user has approved a look, copy the person file before you change it and lay the new pictures beside the old: an approved look outranks any measurement or reviewer. For a second outfit, copy the file under a new name.

## What the file may say

`head` takes the marks and `hair`, plus these when a face needs them:

| Key | For |
|---|---|
| `long=True`, `down=1.50` | Hair below the neck cut, and the height in metres where it ends. Below about 1.47 it lies on the clothes: add `drape=True` |
| `ears=True` | Long hair with the ears showing |
| `ends=.005` | Metres by which the ends of long hair differ. Only over a closed collar: on a bare neck it paints hair |
| `comb=28` | Lumpy curls combed out: how many times it is smoothed, up to 160 |
| `strands=.55` | Strands on long hair painted too smooth: how strong, 0 to 1 |
| `tail=.008` | Wisps of a ponytail thinner than this many metres are cut |
| `even=True` | White hair with a darker nape, evened out |
| `gaze=(.105, .060, .030)` | Eyes that look aside, painted anew in this colour |
| `lines=True` | The lines of a face past fifty |
| `liner=True`, `gloss=(.40, .12, .10)`, `brows=(.30, .18, .11)` | Eyeliner; lipstick and softer brows, in this colour |
| `neck=(.020, .066)` | A wing of skin that sticks out beside the neck |

`body` takes `gender`, `age`, `muscle`, `weight`, `height`, `proportions` and `race`. Everybody stands as tall as the mannequin, about 1.80 m: `height` only changes the build. Scale the character in Unreal for somebody shorter. Beside `body`: `shoulders` (half the width at the shoulder's end, and across one upper arm below it, in metres), `wrinkles` and `spots` (0 to 1.5), `shape` (any MakeHuman target by name).

Clothes are the names in `SHIRTS`, `TROUSERS` and `SHOES` at the top of `scripts/engine/person.py`, with `shirt_colour`, `trousers_colour` and `mud` (0 to 1, on the trousers). Another garment from the same MakeHuman packs needs one line there; one from another pack needs that pack in `KINDS` in `human.py` too. A wrong name or kind of value is refused with what is allowed.

## Limits

Say these before the user finds them. Eyes are painted and do not move; there are no blend shapes, so no lip sync. Hair is solid, with painted strands, and does not swing. No hats, dresses, sleeveless tops or undressing. Clothes come from one free wardrobe. The heads come out best with hair in one smooth mass.
