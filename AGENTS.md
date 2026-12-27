# UE5 Human Kit

A skill that makes photoreal people for Unreal Engine 5. Start with [README.md](README.md); how it is used is in [SKILL.md](skills/ue5-human/SKILL.md).

- `skills/ue5-human` is all a user gets, and it has to work from any folder, for any Unreal project. No paths, names or tools of one machine or one game.
- `scripts/human.py` runs on plain Python. `scripts/engine` runs inside Blender, `scripts/unreal` inside Unreal; neither may need a package those lack.
- After a change: `python -m pytest tests`. After one to the engine: build `people/irma.py` with `check`, open both pictures, and lay them beside the last ones. After one to `measure.py`: `tests/faults.py`. After one to `scripts/unreal`: `import` into a scratch project, and open the pictures.
- Keep downloaded models, tokens and `humans/` out of the repo. Pictures under `docs/` need their makers in CREDITS.md.
- A pull request that changes how people look shows before and after, from the same side.
