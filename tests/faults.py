"""Puts known faults into a finished open person and asks the check to find each. In a copy: the person stays as they are.

python tests/faults.py <blender> <humans/WHO folder> <humans/WHO.py>
They have to wear a shirt, trousers and shoes. What only eyes can tell, a nipple under a shirt or a face too like its source, is not here.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills", "ue5-human", "scripts")
ENGINE = os.path.join(SCRIPTS, "engine")
sys.path.insert(0, SCRIPTS)
import human

START = """
import bmesh, bpy, sys
f, who = sys.argv[-2:]
bpy.ops.wm.open_mainfile(filepath=f)
her, worn, rig = bpy.data.objects[who], bpy.data.objects[who + "_outfit"], bpy.data.objects["root"]

def cut(o, slot, where):
    # takes away the faces of a slot whose middle (x, y, z in centimetres) is there
    names, bm = [m.name.split(".")[0] for m in o.data.materials], bmesh.new()
    bm.from_mesh(o.data)
    gone = [x for x in bm.faces if names[x.material_index] == slot and where(*x.calc_center_median())]
    assert gone, "nothing there to take away"
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bm.to_mesh(o.data)
    bm.free()

def moved(o, way, where):
    for v in o.data.vertices:
        if where(*v.co):
            v.co += way(v)

trousers = lambda z0, z1: {v.index for v in worn.data.vertices if worn.data.color_attributes["Parts"].data[v.index].color[1] > .5 and z0 < v.co.z < z1}
"""
END = "\nbpy.ops.wm.save_as_mainfile(filepath=f)\n"
# what the check has to call it: the ways to cause it. For the last one all skin is drawn: what is left out cannot come through
FAULTS = {
    "none": [""],
    "weights": ["[g.remove(list(range(200))) for g in her.vertex_groups]"],
    "stands on the floor": ["for o in (her, worn):\n    for v in o.data.vertices:\n        v.co.z -= 4\n    if o.data.shape_keys:\n        for k in o.data.shape_keys.key_blocks:\n            for p in k.data:\n                p.co.z -= 4"],
    "sewn to the body": ["cut(her, 'skin', lambda x, y, z: 144 < z < 154 and abs(x) < 12)"],
    "the body is whole": ["cut(her, 'skin', lambda x, y, z: z < 9 and x > 0)"],    # a foot is missing
    "the clothes are whole": ["cut(worn, 'clothes', lambda x, y, z: 78 < z < 88 and abs(x) < 5)",    # torn between the legs
                              "cut(worn, 'clothes', lambda x, y, z: 118 < z < 126 and y < 0 and x > 3)"],    # and on the belly
    "clothes cover the skin": ["for c in her.data.color_attributes['Parts'].data:\n    c.color = (0, *c.color[1:])\non = trousers(50, 80)\nfor v in worn.data.vertices:\n    if v.index in on:\n        v.co -= v.normal * 3"],
}


def tried(blender, folder, path, what, how):
    who = os.path.splitext(os.path.basename(path))[0]
    with tempfile.TemporaryDirectory() as t:
        for f in os.listdir(folder):
            if f.endswith(".png") and f.startswith(who + "_") or f == who + ".blend":
                shutil.copy2(os.path.join(folder, f), t)
        script = os.path.join(t, "fault.py")
        with open(script, "w") as f:
            f.write(START + how + END)
        run = lambda *a: subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", *a], capture_output=True, text=True, encoding="utf-8", errors="replace")
        a = run(script, "--", os.path.join(t, who + ".blend"), who)
        b = run(os.path.join(ENGINE, "measure.py"), "--", t, path, str(human.MOST["high"]))
        if a.returncode or b.returncode:
            return what, None, (a.stdout + a.stderr + b.stdout + b.stderr)[-800:]
        found = human.load(os.path.join(t, "measured.json")) + human.well_worn(human.load(os.path.join(t, who + "_fit.json")))
        bad = {x["what"]: x["says"] for x in found if not x["ok"]}
        return what, (not bad if what == "none" else what in bad), bad


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        said = list(pool.map(lambda w: tried(*sys.argv[1:4], *w), [(what, how) for what, ways in FAULTS.items() for how in ways]))
    for what, ok, found in said:
        print("found " if ok else "MISSED", what, "|", found)
    sys.exit(not all(ok for _, ok, _ in said))
