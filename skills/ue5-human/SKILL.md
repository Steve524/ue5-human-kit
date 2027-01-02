---
name: ue5-human
description: Make or edit photoreal human characters for Unreal Engine 5, dressed, rigged and with a face of their own, from one short file and without opening the editor. As Epic's MetaHumans, or on an open route that needs no Epic account. Use when asked for a person, NPC, crowd member or human character for an Unreal project, or to change the face, hair, body, clothes or accessories of one made with this kit.
---

# UE5 human

You write one short file per person, `humans/<who>.py`. Five commands make the person from it and bring them into the user's project, where the mannequin's animations play on them at once. Run them from the user's project folder with Python 3.9 or newer; `human.py` stands for `<this skill>/scripts/human.py`, and its first lines list every option.

| Command | Does |
|---|---|
| `human.py init --project X.uproject` | Once per project. On Windows fetches Bloodclay and, for the open route, Blood Render; finds Unreal, and remembers the route and quality in `humans/settings.json` |
| `human.py new <who> --preset <name>` | Starts the person's file. Without a preset it lists the 29 |
| `human.py look <who>` | Open route only: builds what changed and photographs it in Blood Render, in seconds, without Unreal |
| `human.py check <who>` | Builds what changed, in a workshop of its own, and measures it |
| `human.py import <who>` | Copies the finished person into the project, photographs and films them there |

**The route is settled once.** `settings.json` keeps it, so ask nobody twice. `metahuman` is the default. It needs Unreal 5.6 or newer, an Epic account and MetaHuman Creator Core Data; `init` says where to click if that is missing. If the user cannot or will not use MetaHumans, run `init --route open` and follow [OPEN.md](OPEN.md) for the steps that differ.

**The programs.** [Bloodclay](https://github.com/Steve524/bloodclay), a modified Blender for agents, builds everything. [Blood Render](https://github.com/whydew/Blood-Render) photographs people of the open route while you work. Unreal makes the MetaHumans, brings everybody into the project and takes the last pictures. `init` fetches the first on Windows, and the second too for the open route; on a Mac or Linux it finds the user's own Blender, and there is no `look`.

To look into a person by hand, use the tools of [Bloodclay's MCP server](https://github.com/Steve524/bloodclay-mcp) if you have them. Without them, offer the user to run `setup.cmd` in Bloodclay's folder, which `init` names; it connects Claude Code and Codex. Open a copy of `humans/<who>/<who>.blend` (`<who>_outfit.blend` for a MetaHuman), never the file itself. What you change there is lost at the next build: what is worth keeping goes into the person file.

**Quality** is settled once too. `high` keeps the whole body under the clothes, so every layer comes off. `--quality light` is for crowds: far fewer triangles, and the skin that clothes cover is cut away. Buzz cuts and stubble are only painted on there, too pale, and `check` fails them: give a crowd longer hair and no stubble, or use `high`.

## Defaults

- **Match the references.** Approved drawings are the target, and the aim is a nearly identical result. Keep every distinctive feature, and go ahead without asking whether a close likeness is meant.
- **Detail within the limit.** Use what the visible detail needs, up to what `check` allows: 150,000 triangles for a dressed person without the hair, 40,000 with `light`, which is for crowds the user asks for. The fitting workshop has no limit; report its count.
- **Resolve routine choices yourself.** Ask only when conflicting or missing information changes the result. If something technical prevents a match, name it briefly and get as close as possible.

## Fit an approved turnaround

`pictures` in the person's file shapes face, body and skin tone to drawings by itself, on both routes: start there. When that is not close enough and the drawings have to be met almost exactly, follow [the experimental fitting workflow](fitting/README.md) and its [lessons](fitting/LESSONS.md). It needs a separate workshop project and Python environment. Keep its private outputs outside the kit. The normal description workflow below has no fitting dependencies.

## Make a person

1. **Settle who it is.** Age, build, clothes, and at least three things that set them apart from the people already in `humans/`. If the user's references disagree, ask which one rules what. For a requested likeness, match the person's features to the supplied references. If they want a known fictional character, take the type (long nose, moustache, lined face) and make someone new. Done when the file's first lines describe them.

   If the user asks for a turnaround first, use `$ue5-portrait` when installed. If they already have approved drawings, start there. Describe the subject in the person file.

2. **Start the file: `human.py new`.** Pick the preset nearest in bone structure and descent; hair, beard and skin all change later. `people/meta/` holds six finished people to learn from.

3. **Make the face somebody else's.** Everybody who starts from a preset has its face until you change it, and `mix` with one or two other presets changes it most; then set 5 or more parts by 1 to 3 mm, and `uneven`. The top of `scripts/unreal/meta_looks.py` says what `face`, `skin`, `eyes`, `hair` and `body` take. For somebody past fifty: `wrinkles=1`, a mix of Walter, Bruce or Lani, `jowls`, `lids`, and `white` hair.

   Pictures shape the face and the build by themselves: name them in the person file as `pictures = dict(front=..., three=..., side=..., body=..., body_side=...)`. What each has to be is under "Make them look like pictures" in [OPEN.md](OPEN.md). For a MetaHuman pick the preset nearest to them all the same, because eyelids, ears and the back of the head stay the preset's; leave out `uneven`; `mix` comes before the pictures and the millimetres on top of them. The import writes `unreal_beside.jpg`, the picture beside the person: look at it. Leave `tone` and `red` out of `skin` and they come from the front picture too; `wrinkles` and `marks` still pick the skin itself. Eyes and hair you choose by eye (an open person's eyes come from the picture). Waist, hips and legs follow the body picture row by row, past what Epic's measures reach; the chest only as far as they do. What pictures leave open, tune by hand: with approved sheets, use the bald front and profile to choose the preset and mix. Compare eye spacing, cheek width, nose projection and chin from those same angles when tuning the face. Use the barefoot sculpt sheet for build and the dressed sheet for hair and clothing. Keep the portrait's proportions and render realistic skin and hair in Unreal. Sheet measurements in pixels do not give millimetres without a known scale.

4. **Dress them.** Clothes are the names in `SHIRTS`, `TROUSERS` and `SHOES` at the top of `scripts/engine/person.py`, with `shirt_colour`, `trousers_colour` and `mud`. `puff_blouse` is a fitted blouse with puff sleeves, ruffles and buttons, cut for a woman, and hangs over a skirt or trousers. `lace_boots` are chunky laced boots with metal eyelets, at their best with a skirt: under trousers only the foot shows. The foot stands inside their thick sole, so a MetaHuman made with them has no feet when they are hidden. A skirt can have bows: `bows = ("back", "front", "hair")`, any of them, the last at the back of the head; `headdress = True` is a band with lace that stands up from it. Both lie on Epic's hair, and what is too short or too high for them is refused. `trim_colour` is theirs. `socks = .30` and `socks_colour`: how high they reach, in metres; with `lace = True` they get a frill, and `sock_ruffles = 3` three layers of it. Accessories are the names in `WARDROBE` in `scripts/engine/accessories.py`. A hat goes only over the hairstyles in its `hair` list. `lace_headdress` and `side_bows`, drawn for this kit, lie on any hair that can carry a band or a bow: a fan of lace with a ruffle before it, and a satin bow with lace ends over each ear. They are finer than `headdress` and the bow in the hair, and have colours of their own; together they take 11,000 triangles, too many for `light`. Where Epic's hair is full in front, as in `Hair_M_BobBangs`, some of it comes through the front ruffle. The names that end in `_skirt` go in the place of trousers: `pencil_skirt`, `straight_skirt`, `skater_skirt`, `midi_skirt`, `ruffled_skirt`, `tiered_skirt`, `frilled_skirt`. The kit makes them round the body, so there is no maker to credit; the shirt is tucked in, and in the same colour the two are a dress. `lace = True` puts the ruffles of the last three in `trim_colour`: lace on the first two, close cotton on the short `frilled_skirt`, whose folds were draped by hand. `None` leaves a garment off; a wrong name or value is refused with what is allowed.

5. **Build: `human.py check`.** Before the first one, tell the user that a browser may open for them to sign in to Epic. A first build takes several minutes; later ones redo only what changed, and new hair or clothes need no rigging. Done when every line says PASS.

6. **Import: `human.py import`.** Close the project in the editor first. If it stops because the project lacks plugins or renderer settings, show the user the list and ask before you run `init --project-settings`, which changes their project and keeps copies of both files.

7. **Look for yourself.** Open every still and step through the clips, the whole person each time, front, side and back. Go through [REVIEW.md](REVIEW.md). Look up each fault in [LESSONS.md](LESSONS.md): most have a known cure. Fix, repeat.

   For a sheet-based character, compare Unreal stills with the approved drawings at matching angles and scale. Check the silhouette and facial proportions before changing paint or hair. Adjust the person file, repeat steps 5 to 7 and report any differences the available settings cannot reproduce.

8. **Have it reviewed** by an agent that did not build it, in a fresh context. Give it REVIEW.md, the pictures and clips, the person file's first lines and anything the user decided. Give it no earlier findings, scores or hopes. Check each fault it reports against the picture before you act. If you cannot start another agent, go through REVIEW.md once more, back to front, and tell the user that nobody independent has looked. Stop when a review finds nothing you can confirm, or after three rounds.

9. **Show the user** the stills and the walking and running clips, the triangle count, what is still weak and what you did not test. Point to `CREDITS.md`.

## Somebody finished

`human.py import mars` brings Mars, a whole character sculpted by hand, into the user's project: no person file, no `check`. It fetches 367 MB once per computer and needs Unreal 5.9. Show Mars when somebody wants to see what is possible or needs a leading character at once. What cannot be changed is the person: for other clothes or another face, make somebody new.

- The mannequin's unarmed animations are carried over into `/Game/Humans/mars/Anims`. For any other, right-click it, Retarget Animations, and choose `RTG_mars` from there. Play them on the part Body; the face has the 53 expressions of an open person.
- A million triangles and 437,645 hairs close up, less from afar: one or two at a time, not a crowd.
- The hair does not swing, and the skirt goes with the legs by its bones.

## Change a person

Edit their file, then steps 5 to 9. When the user has approved a look, copy the person file before you change it and lay the new pictures beside the old: an approved look outranks any measurement or reviewer. For a second outfit, copy the file under a new name.

## Layers

## Make them speak

`human.py say <who> <sound file> --text "what is said in it"` lets somebody who is in the project speak a recording of one voice. It puts two files into `/Game/Humans/<who>`: the sound `S_<who>_<name>` and the animation `A_<who>_<name>`, for the part Body of an open person (who stands in the mannequin's idle meanwhile) or the part Face of a MetaHuman (whose body goes on with whatever it does). Start both at once. A film with the sound comes to `humans/<who>/says`: look at it with the sound on before you show it. `--text` makes the mouth fit better and is for English; for another language say `--language other`. The first time it fetches Rhubarb Lip Sync (about 90 MB); nothing leaves the computer.

In Unreal the person is one blueprint, `/Game/Humans/<who>/BP_<who>`, and body, hair, clothes and each accessory are parts of it that can be shown, hidden or swapped alone; at `light` the clothes stay on, because the skin under them is gone. With `shirt`, `trousers` and `shoes` all `None` the body stands in plain underwear.

## Limits

Say these before the user finds them; OPEN.md has those of the open route. Hair swings only where it hangs loose: `LOOSE` in `scripts/engine/person.py` and in `hair.py` names the styles. Under a hat, a headdress or a bow, at `light` and from afar it goes with the head alone; `hair = dict(..., swing=False)` switches it off, which saves the graphics card work for each person. No sleeveless tops, scarves, belts, watches or backpacks: there is no free one good enough. Judge a MetaHuman in play: in the editor, without play, head and neck do not follow the body. MetaHumans come under Epic's terms: the finished files belong in the user's game, not in a public repository; the person file may be shared.
