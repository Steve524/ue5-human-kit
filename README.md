# UE5 Human Kit

**Describe a person to your coding agent. Get a dressed, rigged, photoreal human in your Unreal Engine 5 project.**

![Six people made with this kit](docs/people.jpg)

They stand on Unreal's own mannequin skeleton, so the animations you already have just work:

![The same six inside Unreal: up close, standing, walking, running](docs/unreal.jpg)

This is a skill for coding agents such as Claude Code, Codex, Antigravity, OpenCode or Muse Code. You say who you want; the agent picks a free head, reshapes it into somebody new, dresses a body, checks its own work and imports it.

## Install

```sh
npx skills add Steve524/ue5-human-kit
```

Or copy `skills/ue5-human` into your agent's skills folder.

You also need:

- [Blender](https://www.blender.org/download/) 5.3 or newer
- Unreal Engine 5, with a project to put people into
- Python 3.9 or newer
- A free [Sketchfab](https://sketchfab.com) account, where the heads come from

Then ask your agent, in your project's folder:

> Make me a park ranger, mid-twenties, long brown hair, green plaid shirt and cargo trousers, and put her in my Unreal project.

The first run sets everything up. It downloads about 300 MB to 1 GB of free clothes and skins, once.

## The four commands

Your agent runs these. You can too.

| Command | What it does |
|---|---|
| `init` | Finds Blender and Unreal and remembers your project |
| `new` | Starts a person from a free Sketchfab head and shows you its marks |
| `check` | Builds the person, looks for faults by itself, draws pictures of every side |
| `import` | Puts them into Unreal and photographs them there |

Everything about a person is in one short file, `humans/<name>.py`; the rest of that folder is made from it and stays out of git. Change a line, run `check` again: a new face takes about 45 seconds, a new outfit about a minute.

## It checks its own work

- **By measuring:** too many triangles, wrong material order, a loose skeleton, feet through the floor, holes in the head or the clothes, missing textures, skin poking through clothes in six poses, missing credits.
- **By looking:** a second agent that did not build the person goes through the pictures with a [fixed checklist](skills/ue5-human/REVIEW.md).

## Good to know

- **Licences.** Only CC BY and CC0 sources are allowed in. Each person comes with a `CREDITS.md`: ship it with your game.
- **Nobody real.** Heads are reshaped into new people. Please don't use it to copy real ones.
- **Not yet:** moving eyes, facial animation, swinging hair, dresses, hats.
- **Tested on** Windows 11 with Blender 5.3 and Unreal 5.9. Mac and Linux paths are in the code, but nobody has tried them.

## Working on the kit

```sh
pip install numpy hypothesis pytest
python -m pytest tests                                            # rules, in seconds
python tests/faults.py <blender> humans/irma humans/irma.py       # puts faults into a finished person: are they found?
sh native/build.sh                                                # after a change to native/
```

The slow parts, cloth and painting, are written in [Blood](https://github.com/anomalyco/blood) in `native/` and shipped built, as `bake.dll`, so nobody has to install a compiler. It is for 64-bit Windows. Everywhere else the kit falls back on Blender's cloth and numpy: about twice as slow, and clothes fold a little differently.

## Thanks

The method and most of the engine are by **Matt**, who made them for the game BuckWild and let this kit be built from them. [MIT licence](LICENSE). The people in the pictures are credited in [CREDITS.md](CREDITS.md). The idea of pairing automatic checks with a reviewer that did not do the work comes from [Impeccable](https://github.com/pbakaus/impeccable).
