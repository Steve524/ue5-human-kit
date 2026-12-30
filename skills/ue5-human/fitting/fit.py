"""Run the optional portrait fitting tools in a private, single-subject workspace."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent / "tools"
# The stand-alone Blood programs: Windows has them among the tools, as .exe. The same names for two other systems need a folder each.
PROGRAMS = {("darwin", "arm64"): "mac", ("linux", "x86_64"): "linux"}.get((sys.platform, platform.machine()))
STEPS = {"basis": "05_basis", "fit": "20_people", "build": "33_build", "pose": "184", "preview": "preview"}

# Without double quotes: Unreal ends the command at one inside it, and then waits for ever with nothing to do. A comma would end it too.
LIVE = "-ExecCmds=py import os; import pathlib; __file__ = os.environ['FIT_WORK'] + '/live.py'; exec(pathlib.Path(__file__).read_bytes())"


def initialize(work, who, sheets, model, segmenter=None):
    if not re.fullmatch("[a-z][a-z0-9]*", who):
        raise ValueError("Use a lowercase letter followed by lowercase letters or digits")
    if not sheets.is_dir() or not model.is_file() or (segmenter and not segmenter.is_file()):
        raise ValueError("Check the drawing folder and model paths")
    if work == TOOLS or TOOLS in work.parents:
        raise ValueError("Choose a workspace outside the tools directory")
    work.mkdir(parents=True, exist_ok=False)
    shutil.copytree(TOOLS, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    programs = TOOLS.parent / "programs" / (PROGRAMS or "none")
    for program in (p for p in programs.rglob("*") if p.is_file() and p.name != "fit"):
        there = work / program.relative_to(programs)
        shutil.copy(program, there)
        there.chmod(0o755)    # an installer may have dropped it
    for folder in "roster heads shots refs hd ward cloth shape hair tex tmp tool review fits".split():
        (work / folder).mkdir(exist_ok=True)
    data = dict(
        who=who,
        sheets=str(sheets.resolve()),
        model=str(model.resolve()),
        segmenter=str(segmenter.resolve()) if segmenter else "",
    )
    (work / "fit.json").write_text(json.dumps(data, indent=2))
    (work / "posture.json").write_text(json.dumps({who: {"fwd": 0}}))
    (work / "ward/none.txt").touch()
    (work / ".gitignore").write_text("*\n")


def run(work, action, editor=None, project=None):
    config = json.loads((work / "fit.json").read_text())
    who = config["who"]
    env = dict(
        os.environ,
        FIT_ID=who,
        FIT_WORK=str(work),
        FIT_PYTHON=sys.executable,
        FIT_LANDMARKER=config["model"],
        FIT_SEGMENTER=config["segmenter"],
        PYTHONDONTWRITEBYTECODE="1",
    )

    def python(script, *args):
        subprocess.run([sys.executable, str(work / script), *args], cwd=work, env=env, check=True)

    if action == "wardrobe":
        python("ward_seg.py", who, "bald")
        python("ward_seg.py", who)
    elif action == "prepare":
        python("sheets.py", config["sheets"], str(work), who)
    elif action == "landmarks":
        python("lm.py", who)
    elif action == "masks":
        if not Path(config["segmenter"]).is_file():
            raise ValueError("Set segmenter in fit.json to the multiclass segmentation model")
        python("hd/masks.py", who)
    elif action == "topology":
        exe = work / ("topology.exe" if os.name == "nt" else "topology")
        if env.get("UE5_DISABLE_BLOOD") != "1" and exe.is_file():
            subprocess.run([str(exe)], cwd=work, env=env, check=True)
        else:
            python("topology.py")
    else:
        if not editor or not project or not editor.is_file() or not project.is_file():
            raise ValueError("Pass --editor and --project for a private Unreal workshop")
        if action == "fit":
            for name in ("basis.bin", "topology.npz", f"refs/{who}_lm.npz"):
                if not (work / name).is_file():
                    raise ValueError(f"Missing {name}. Run landmarks, basis and topology first")
        env["FIT_STEP"] = STEPS[action]
        (work / "live.txt").write_text("")
        subprocess.run(
            [
                str(editor.resolve()),
                str(project.resolve()),
                LIVE,
                "-RenderOffscreen",
                "-unattended",
                "-nosplash",
                f"-abslog={work / 'live.log'}",
            ],
            cwd=work,
            env=env,
            check=True,
        )
        log = (work / "live.txt").read_text()
        if "DONE " + STEPS[action] not in log:
            raise RuntimeError(f"Editor step failed. See {work / 'live.txt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "prepare", "landmarks", "masks", "topology", "wardrobe", *STEPS])
    parser.add_argument("work", type=Path)
    parser.add_argument("--id")
    for option in ("sheets", "model", "segmenter", "editor", "project"):
        parser.add_argument("--" + option, type=Path)
    args = parser.parse_args()
    try:
        if args.action == "init":
            if not (args.id and args.sheets and args.model):
                parser.error("init needs --id, --sheets and --model")
            initialize(args.work.resolve(), args.id, args.sheets, args.model, args.segmenter)
        else:
            run(args.work.resolve(), args.action, args.editor, args.project)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, str(error) + "\n")
