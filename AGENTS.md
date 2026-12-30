# UE5 Human Kit

A skill that makes photoreal people for Unreal Engine 5. Start with [README.md](README.md); how it is used is in [SKILL.md](skills/ue5-human/SKILL.md).

- `skills/ue5-human` is all a user gets, and it has to work from any folder, for any Unreal project. No paths, names or tools of one machine or one game.
- Prefer Blood for performance-sensitive work. The command line may use packaged Blood tools directly. If a command requires a native build, document supported platforms and how to build it. Keep Python entry points usable with plain Python and Blender and Unreal scripts within their bundled packages.
- Reuse a fallback where it supports a target platform. A second implementation is optional. Rebuild and test changed native code locally. Commit the matching binary when the package ships it.
- During development, run tests for the affected behaviour. For changes to measurement checks, run the relevant cases in `tests/faults.py`. For small visual changes, inspect a representative example on the affected route.
- Before a release, run `python -m pytest tests` and verify both routes in a scratch Unreal project. Run `check` and `import` for a woman and a man from each of `people/meta` and `people/open`. Compare all pictures and clips with the previous results. Check tight and loose clothing on both builds.
- For significant changes to appearance, run the release checks for the affected routes before review and include matched before and after views in the pull request. Report what was tested and any gaps.
- Keep downloaded models, tokens and `humans/` out of the repo.
