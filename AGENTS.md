# UE5 Human Kit

A skill that makes photoreal people for Unreal Engine 5. Start with [README.md](README.md); how it is used is in [SKILL.md](skills/ue5-human/SKILL.md).

- `skills/ue5-human` is all a user gets, and it has to work from any folder, for any Unreal project. No paths, names or tools of one machine or one game.
- What is new works on both routes, or OPEN.md or SKILL.md says why not. Nothing of Epic's may get into the open one.
- **Blood first.** Write everything that can reasonably be implemented in Blood in Blood. Use Python only where Unreal, Blender, MediaPipe or another external API requires it. Keep those integration layers thin: `scripts/human.py` runs on plain Python, `scripts/engine` inside Bloodclay or Blender, `scripts/unreal` inside Unreal, and none may need a package that is not there.
- When changing existing Python code, migrate the parts you touch to Blood where practical. Keep a duplicate Python implementation only when technically necessary. Document supported platforms and build steps. Rebuild and test changed native code locally and commit the matching binaries, for Windows, Mac and Linux, when the package ships them.
- Bloodclay is the Blender of this kit and Blood Render its renderer before Unreal; `CLAY` and `RENDER` in `scripts/human.py` pin their releases. What you write for Bloodclay has to run in Blender 5.3 as well, which Macs and Linux use. A newer release of either: change address and digest together, then run the release checks.
- During development, run tests for the affected behaviour. For changes to measurement checks, run the relevant cases in `tests/faults.py`. For small visual changes, inspect a representative example on the affected route.
- Before a release, run `python -m pytest tests` and verify both routes in a scratch Unreal project. Run `check` and `import` for a woman and a man from each of `people/meta` and `people/open`. Compare all pictures and clips with the previous results. Check tight and loose clothing on both builds.
- Before merging a change to faces, bodies or clothes: a woman and a man through `check` and `import` on each affected route, with every picture and clip opened. Tests alone do not see it: a head that sat a centimetre too high passed them all, on the man too.
- After a change to `likeness.py`, `figure.py` or `pictures.py`: a woman and a man from pictures of them; `tests/places.py` makes and tries `places.npz`. The same for `meta_like.py`, on MetaHumans: `tests/epic_places.py`, `epic_places.npz`.
- For significant changes to appearance, run the release checks for the affected routes before review and include matched before and after views in the pull request. Report what was tested and any gaps.
- Keep downloaded models, tokens and `humans/` out of the repo.
