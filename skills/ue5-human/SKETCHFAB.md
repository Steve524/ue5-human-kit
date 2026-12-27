# The open route: a head from Sketchfab

For people who may not be MetaHumans: the user has no Epic account, or wants files that are free of Epic's terms. A freely licensed AI-made or scanned head is reshaped until it is nobody's and joined to a dressed MakeHuman body that stands like Unreal's mannequin. About 57,000 triangles, four materials, three lower levels. `init --route open` makes it the project's route; a file with `source` is always built this way. `people/irma.py` is a finished, commented file for long hair, `people/omar.py` for short hair and a beard.

Start with `human.py new <who> <Sketchfab address>`: it fetches the head, writes the person's file and draws its marks. Run again as `human.py new <who>` it shows an edit in seconds.

## Make a person

1. **Settle who it is.** Age, build, clothes, and at least three things that set them apart from the people already in `humans/`. If the user gave references that disagree, ask which one rules what, and write the answer in the person file's first lines. Done when those lines describe them.

2. **Choose the head.** Search `https://api.sketchfab.com/v3/search?type=models&downloadable=true&user=restore50&q=portrait+man` (no token needed; that maker's people suit this kit). For other makers replace `user=restore50` by `license=by`. It has to be a whole standing figure, head to toe: a "portrait" by `restore50` is one, a bust is not and is refused. Take an adult with ordinary hair that is one mass, both ears whole or covered, looking ahead with a closed mouth. Any licence but CC BY and CC0 is refused. Never use a real person's scan or likeness as a source, and never game rips. If the user wants a real person or a known character, take the type (long nose, moustache, lined face) and make someone new.

3. **Fetch it: `human.py new`.** Downloading needs the user's own Sketchfab token in a file outside any repo (`init --token-file`), or they download the glTF by hand and you pass `--zip`. Never print the token.

4. **Mark it.** Open `marks_front.jpg` and `marks_left.jpg`; lines are 100 pixels apart, the ticks at the edge count the hundreds. Edit the person file in this order, running `new <who>` after each: `turn` until the face looks straight ahead and the eyes are level, then `eyes`, then `cut`. Behind long hair, put the throat about 100 pixels behind the tip of the chin and the nape about 280 behind the throat. Then `hairy` and `waste`: the command prints how bright hair and skin are, and `marks_hair.jpg` shows hair red and waste blue from three sides. Done when the crosses sit on the pupils and red covers all the hair, back included, and no skin.

5. **Make the face somebody else's.** Write two or more `moves` on nose, cheeks, jaw, chin or brow, 2 to 5 mm each. Set the body and clothes; the skin follows from age, race and gender.

6. **Build: `human.py check`.** Every line must say PASS. Then open both pictures yourself and go through [REVIEW.md](REVIEW.md) before anyone else sees them. Look up each fault you find in [LESSONS.md](LESSONS.md): most have a known cure. Fix, repeat.

7. **Have it reviewed** as SKILL.md says, with `look_head.jpg` and `look_body.jpg`.

Then import, show and change them as [SKILL.md](SKILL.md) says. A change to `head` alone reuses the body.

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

## Limits of this route

Eyes are painted and do not move; there are no blend shapes, so no lip sync. Hair is solid, with painted strands, and does not swing. No hats, dresses, sleeveless tops or undressing. Clothes come from one free wardrobe. The heads come out best with hair in one smooth mass.
