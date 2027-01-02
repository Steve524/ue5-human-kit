# UE5 Human Kit

**Describe a person to your coding agent. Get a dressed, rigged, photoreal human in your Unreal Engine 5 project.**

![Six people made with this kit](docs/people.jpg)

They are Epic's MetaHumans with faces of their own, in this kit's clothes. The mannequin animations you already have just work:

![The same six walking, filmed inside Unreal](docs/walk.gif)
![And running](docs/run.gif)

This is a skill for coding agents such as Claude Code, Codex, Antigravity, OpenCode or Muse Code. You say who you want; the agent gives a MetaHuman a new face, skin and hair, dresses it, checks its own work and imports it, without opening the editor.

## Or without Epic's MetaHumans

![Five people of the open route](docs/open_people.jpg)
![Three of them looking, smiling and speaking](docs/open_face.gif)
![All five walking](docs/open_walk.gif)

The [open route](skills/ue5-human/OPEN.md) needs no Epic account: a free head with real eyes and 53 expressions, free skins, and hair grown strand by strand. Very close up a MetaHuman still looks better. Your project remembers which route you chose.

## Design a character with drawings

For drawings, install [ue5-portrait](skills/ue5-portrait/SKILL.md) separately by copying its folder into your agent's skills folder. Try `$ue5-portrait invent a retired ferry captain in a yellow raincoat`. You can also supply photos to match a real person or guide an original design. The [sheet checker](skills/ue5-portrait/CHECK.md) is read-only. On both routes the kit then [shapes the face and body to the drawings by itself](skills/ue5-human/OPEN.md#make-them-look-like-pictures) and shows you both side by side. Skin tone comes from the picture too, and on the open route the eyes and a line along the lids; hair is still chosen by eye.

![Two people made from pictures: the picture, ours in Unreal, and both over one another](docs/like_pictures.jpg)
![Two MetaHumans made from pictures: the picture, ours, the body before and after its outline is followed, dressed, and moving](docs/meta_like_pictures.jpg)

## Install

```sh
npx skills add Steve524/ue5-human-kit
```

Or copy `skills/ue5-human` into your agent's skills folder.

You also need:

- On a Mac or Linux, [Blender](https://www.blender.org/download/) 5.3 or newer. On Windows the kit fetches its own, see [below](#the-programs-behind-it)
- Unreal Engine 5.6 or newer (tested on 5.9), with a project to put people into
- For MetaHumans, **MetaHuman Creator Core Data**: in the Epic Games Launcher, Library > the arrow beside your engine > Options
- For MetaHumans, an Epic account. The first person opens your browser once to sign in
- Python 3.9 or newer

Then ask your agent, in your project's folder:

> Make me a park ranger, mid-twenties, long brown hair, green plaid shirt and cargo trousers, and put her in my Unreal project.

The first run sets everything up. It downloads about 300 MB to 1 GB of free clothes and skins, once, and on Windows 340 MB for Bloodclay.

## The programs behind it

Three programs of our own do the work that Blender and Unreal's renderer did before. All are public:

| Program | In place of | What it does here |
|---|---|---|
| [Bloodclay](https://github.com/Steve524/bloodclay) | Blender | Builds body, face, hair and clothes. It is a modified Blender for AI agents, with much faster cloth |
| [Bloodclay MCP](https://github.com/Steve524/bloodclay-mcp) | Blender's MCP server | Lets your agent open a person in Bloodclay, look around and try a change by hand. Optional |
| [Blood Render](https://github.com/whydew/Blood-Render) | Unreal, for pictures while you work | Photographs a person of the open route in seconds |

![Two people of the open route: Blood Render's pictures, and the same two in Unreal](docs/blood_render.jpg)

- `init` fetches Bloodclay on Windows, and Blood Render too for the open route, once per computer, and checks that each is the right file. A Blender you have installed stays as it is.
- To connect the MCP server, run `setup.cmd` in `~/ue5-human-assets/bloodclay-0.1.4/bloodclay-windows-x64`. It connects Claude Code and Codex, and shows the settings for other programs. Your agent can then run any Python code through it, so only connect one that you trust.
- **Unreal is still needed.** It makes the MetaHumans, whose skin and hair exist only there, and it brings everybody into your project. The last pictures and the clips come from there too, because that is where people will be seen.
- **Mac and Linux:** neither program is packaged for them yet. The kit uses the Blender you installed, and takes its pictures in Unreal only.
- Another Blender or Blood Render: `init --blender PATH` or `init --render PATH`.

## Skirts and lace

![Five people in skirts](docs/skirts.jpg)
![A MetaHuman with headdress, bows, and frilled socks](docs/meta_trims.jpg)

Seven skirts, cut round whoever wears them, for both routes, with lace, bows, socks and a lace headdress.

![A layered haircut with dyed ends, a puff-sleeved blouse, ruffled socks and lace-up boots, from the front and the back, and the same clothes on a MetaHuman](docs/drawn_clothes.jpg)

Some pieces are drawn for this kit, so there is nothing to download: a puff-sleeved blouse, chunky lace-up boots, a lace headdress, satin bows, a frilled skirt, ruffled socks, the lace itself and, on the open route, a layered haircut with dyed ends.

## Mars, a finished character

![Mars in Unreal Engine 5: portrait, front and back](docs/mars.jpg)
![Mars walking, running and smiling in Unreal](docs/mars.gif)

Mars is not made from the kit's parts: this is a whole character, sculpted by hand, with a body, clothes and 437,645 hairs of their own. One command brings them into your project, with the mannequin's walk, run, jump and idle on them and 53 expressions in the face:

```sh
python human.py import mars
```

Needs Unreal 5.9 or newer. Close up Mars has a million triangles, with lighter levels further off: for pictures and a leading part, not for a crowd. Mars's headdress, bows, blouse, skirt, socks and boots are also in the wardrobe, in a lighter cut that goes on anybody.

## The commands

Your agent runs these. You can too.

| Command | What it does |
|---|---|
| `init` | On Windows fetches Bloodclay and, for the open route, Blood Render; finds Unreal, and remembers your project, route and quality |
| `new` | Starts a person: from one of Epic's 29 presets, or on the open route from a free skin or a Sketchfab head |
| `look` | Open route, on Windows: builds the person and photographs them in Blood Render, without Unreal |
| `check` | Builds the person in a workshop of its own and looks for faults by itself |
| `import` | Puts them into your project, photographs them and films them walking, running and speaking |
| `say` | Gives them a recording to speak: a sound and an animation in your project, with lips, blinks and brows, on both routes |

![An open person and a MetaHuman speak the same recording](docs/speech.gif)

Everything about a person is in one short file, `humans/<name>.py`; the rest of that folder is made from it and stays out of git. Change a line and run `check` again: only what changed is made anew.

## Layers

![Body, body with hair, clothes alone, and all together](docs/layers.jpg)
![Glasses, hats and a bag on three open people and a MetaHuman](docs/accessories.jpg)

![Loose hair before and now, on an open person and a MetaHuman](docs/hair_swings.gif)

Long hair and bobs swing by themselves; tied, short and curly hair, and hair under a hat, goes with the head.

Body, hair, shirt, trousers, shoes and accessories (glasses, hats, a bag) can each be left out, so you can have a bare body, a body with hair, or the whole person. `init --quality light` makes lighter people for crowds.

## It checks its own work

- **By measuring:** is every layer there, too many triangles, skin or holes in the clothes through whole steps of walk and run.
- **By looking:** a second agent that did not build the person goes through the pictures and clips with a [fixed checklist](skills/ue5-human/REVIEW.md).

## Good to know

- **Not yet:** belts, scarves, backpacks.
- **Works on** Windows with Bloodclay 0.1.4, and on Mac (Apple processors) and Linux with Blender 5.3. Unreal's part was tested on Windows 11 with 5.9.

## Working on the kit

```sh
pip install numpy hypothesis pytest
python -m pytest tests                                            # rules, in seconds
python tests/faults.py <bloodclay or blender> humans/kofi humans/kofi.py       # puts faults into a finished person: are they found?
sh native/build.sh                                                # after a change to native/, on Windows and on a Mac
sh native/linux.sh                                                # the same for Linux
```

The slow parts, cloth and painting, are written in [Blood](https://github.com/anomalyco/blood) in `native/` and shipped built, so nobody has to install a compiler: `bake.dll` for Windows, `libbake.dylib` for macOS 15 or newer on Apple processors, `libbake.so` for Linux on Intel and AMD (glibc 2.27 or newer). Where it does not load, such as on an older macOS, the kit falls back on Blender's own cloth and numpy: about twice as slow, and clothes fold a little differently.

## Thanks

By **Steven** ([Steve524](https://github.com/Steve524)), **Matt** ([whydew](https://github.com/whydew)) and **Paul** ([pauls0309](https://github.com/pauls0309)). The method and most of the engine are by **Matt**, who made them for the game BuckWild and let this kit be built from them. [MIT licence](LICENSE). The people in the pictures are credited in [CREDITS.md](CREDITS.md). [Bloodclay](https://github.com/Steve524/bloodclay) is made from [Blender](https://www.blender.org) and, like it, under the GNU GPL; it isn't made, supported or approved by the Blender Foundation. The idea of pairing automatic checks with a reviewer that did not do the work comes from [Impeccable](https://github.com/pbakaus/impeccable). Which mouth is made when is heard by [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync) by Daniel Wolf, MIT.
