---
name: ue5-human
description: Make or edit photoreal human characters for Unreal Engine 5, built from free AI-made or scanned heads and MakeHuman bodies on the UE5 mannequin's skeleton, so its animations work at once. Use when asked for a person, NPC, crowd member or human character for an Unreal project, or to change the face, hair, body or clothes of one made with this kit.
---

# UE5 human

Makes a new person from two parts: a head from a freely licensed AI-made or scanned model, reshaped until it is nobody's, and a dressed MakeHuman body standing exactly like Unreal's mannequin. About 57,000 triangles, four materials, three lower levels. A first build takes about three minutes, a changed face about one.

You write one short file per person, `humans/<who>.py`. Four commands do the rest. Run them from the user's project folder with Python 3.9 or newer; `human.py` stands for `<this skill>/scripts/human.py`.

| Command | Does |
|---|---|
| `human.py init --project X.uproject` | Once per project. Finds Blender and Unreal, sets up the MakeHuman add-on in a Blender profile of its own, saves `humans/settings.json` |
| `human.py new <who> <Sketchfab address>` | Fetches the head, starts the person's file, draws its marks. Run again as `human.py new <who>` to see an edit in seconds |
| `human.py check <who>` | Builds what changed, measures it, draws the pictures, writes the credits |
| `human.py import <who>` | Brings them into Unreal and takes their picture there |

Needs Blender 5.3 or newer and Unreal Engine 5 with its mannequin content. `people/irma.py` in this skill is a finished, commented person file.

## Make a person

1. **Settle who it is.** Age, build, clothes, and at least three things that set them apart from the people already in `humans/`. If the user gave references that disagree, ask which one rules what, and write the answer in the person file's first lines. Done when those lines describe them.

2. **Choose the head.** Search `https://api.sketchfab.com/v3/search?type=models&downloadable=true&q=portrait+man+ai` (no token needed), or browse the maker `restore50`. Take an adult with ordinary hair that is one mass, both ears whole or covered, looking ahead with a closed mouth. The kit refuses any licence but CC BY and CC0. Never use a real person's scan or likeness as a source, and never game rips. If the user wants a real person or a known character, take the type (long nose, moustache, lined face) and make someone new.

3. **Fetch it: `human.py new`.** Downloading needs the user's own Sketchfab token in a file outside any repo (`init --token-file`), or they download the glTF by hand and you pass `--zip`. Never print the token.

4. **Mark it.** Open `marks_front.jpg` and `marks_left.jpg`; lines are 100 pixels apart, the ticks at the edge count the hundreds. Edit the person file in this order, running `new <who>` after each: `turn` until the face looks straight ahead and the eyes are level, then `eyes`, then `cut`. Behind long hair, put the throat about 100 pixels behind the tip of the chin and the nape about 280 behind the throat. Then `hairy` and `waste`: the command prints how bright hair and skin are, and `marks_hair.jpg` shows hair red and waste blue from three sides. Done when the crosses sit on the pupils and red covers all the hair, back included, and no skin.

5. **Make the face somebody else's.** Write three or more `moves` on nose, cheeks, jaw, chin or brow, 2 to 5 mm each. Set the body, skin and clothes.

6. **Build: `human.py check`.** Every line must say PASS. Then open both pictures yourself and go through [REVIEW.md](REVIEW.md) before anyone else sees them. Look up each fault you find in [LESSONS.md](LESSONS.md): most have a known cure. Fix, repeat.

7. **Have it reviewed** by an agent that did not build it, in a fresh context. Give it REVIEW.md, the two pictures, the person file's first lines and anything the user decided. Give it no earlier findings, scores or hopes. Check each fault it reports against the picture before you act: reviewers name faults that are not there, and get directions wrong. Stop when a review finds nothing you can confirm, or after three rounds; then show the user what is left.

8. **Import: `human.py import`.** Close the project in the editor first. Open the `unreal_*.png` pictures it takes: the light, the materials and the animations there are what counts. If they differ from Blender's, say so.

9. **Show the user** the pictures from Blender and Unreal, the triangle count, what is still weak and what you did not test. Point to `CREDITS.md`: CC BY makers have to be named wherever the character ships.

## Change a person

Edit their file, then steps 6 to 9. A change to `head` alone reuses the body. When the user has approved a look, copy the person file before you change it and lay the new pictures beside the old: an approved look outranks any measurement or reviewer. For a second outfit, copy the file under a new name.

## What the file may say

`head` takes the marks and `hair`, plus these when a face needs them:

| Key | For |
|---|---|
| `long`, `down` | Hair below the neck cut, and how low it ends. Below about 1.47 it lies on the clothes: add `drape` |
| `ears` | Long hair with the ears showing |
| `comb`, `strands`, `ends`, `tail`, `even` | Lumpy curls combed out; strands on hair painted too smooth; uneven ends; stray wisps of a ponytail; evening out white hair |
| `gaze`, `close` | Eyes that look aside, painted anew in this colour; an open smile closed |
| `lines` | The lines of a face past fifty |
| `liner`, `gloss`, `brows` | Eyeliner, lipstick, softer brows |
| `neck` | `(.020, .066)` when a wing of skin sticks out beside the neck |

Body: `gender`, `age`, `muscle`, `weight`, `height`, `proportions`, `race`; `shape` takes any MakeHuman target by name. Clothes: the names in `SHIRTS`, `TROUSERS` and `SHOES` at the top of `scripts/engine/person.py`, with `shirt_colour` and `trousers_colour`. Another MakeHuman garment needs one line there. A misspelt name is refused with the list to choose from.

## Limits

Say these before the user finds them. Eyes are painted and do not move; there are no blend shapes, so no lip sync. Hair is solid, with painted strands, and does not swing. No hats, dresses, sleeveless tops or undressing. Clothes come from one free wardrobe. The heads come out best with hair in one smooth mass.
