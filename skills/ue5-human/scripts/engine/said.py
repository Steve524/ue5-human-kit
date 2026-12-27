"""Tells human.py, which has no numpy, what a person file says. blender -b --factory-startup -P said.py -- <person file> <to.json>"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import person

path, to = sys.argv[sys.argv.index("--") + 1:]
try:
    _, spec = person.load(path)
except person.Wrong as e:
    raise SystemExit(f"STOP: {e}")
with open(to, "w", encoding="utf-8") as f:
    json.dump(dict(source=spec["source"], packs=person.packs(spec), body_is={k: v for k, v in spec.items() if k not in ("head", "source")}), f, indent=1)
