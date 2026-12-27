"""Puts known faults into a finished person and asks measure.py to find each. In a copy: the person stays as they are.

python tests/faults.py <blender> <humans/WHO folder> <humans/WHO.py>
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills", "ue5-human", "scripts", "engine")
START = """
import bpy, sys
import numpy as np
f, who = sys.argv[-2:]
bpy.ops.wm.open_mainfile(filepath=f)
o, rig = bpy.data.objects[who], bpy.data.objects["root"]
of = np.zeros(len(o.data.vertices), int)
for p in o.data.polygons:
    of[list(p.vertices)] = p.material_index
"""
END = "\nbpy.ops.wm.save_as_mainfile(filepath=f)\n"
# what measure.py has to call it: how to cause it
FAULTS = {
    "none": "",
    "material order": "o.data.materials[0], o.data.materials[1] = o.data.materials[1], o.data.materials[0]",
    "weights": "[o.vertex_groups[g.group].remove([v.index]) for v in list(o.data.vertices)[:200] for g in list(v.groups)]",
    "stands on the floor": "[setattr(v.co, 'z', v.co.z - 4) for v in o.data.vertices]",
    "no holes in the head": "import bmesh; bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.delete(bm, geom=[x for x in bm.faces if x.material_index == 3 and x.calc_center_median().z > 172 and abs(x.calc_center_median().x) < 3], context='FACES'); bm.to_mesh(o.data)",
    "no holes in the clothes": "import bmesh; bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.delete(bm, geom=[x for x in bm.faces if x.material_index == 1 and 85 < x.calc_center_median().z < 90 and x.calc_center_median().x > 10], context='FACES'); bm.to_mesh(o.data)",
    "skin under the clothes": "[setattr(v, 'co', v.co - v.normal * 2.5) for v in o.data.vertices if of[v.index] == 1 and 105 < v.co.z < 135]; [setattr(c, 'color', (0, *c.color[1:])) for i, c in enumerate(o.data.color_attributes['Parts'].data) if of[i] == 0]",
}


def tried(blender, folder, path, what):
    who = os.path.splitext(os.path.basename(path))[0]
    with tempfile.TemporaryDirectory() as t:
        for f in os.listdir(folder):
            if f.endswith(".png") or f == who + ".blend":
                shutil.copy2(os.path.join(folder, f), t)
        script = os.path.join(t, "fault.py")
        with open(script, "w") as f:
            f.write(START + FAULTS[what] + END)
        run = lambda *a: subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", *a], capture_output=True, text=True, encoding="utf-8", errors="replace")
        a = run(script, "--", os.path.join(t, who + ".blend"), who)
        b = run(os.path.join(ENGINE, "measure.py"), "--", t, path, "70000")
        if a.returncode or b.returncode:
            return what, None, (a.stdout + a.stderr + b.stdout + b.stderr)[-800:]
        with open(os.path.join(t, "measured.json"), encoding="utf-8") as f:
            found = {x["what"]: x["says"] for x in json.load(f) if not x["ok"]}
        return what, (not found if what == "none" else what in found), found


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        said = list(pool.map(lambda w: tried(*sys.argv[1:4], w), FAULTS))
    for what, ok, found in said:
        print("found " if ok else "MISSED", what, "|", found)
    sys.exit(not all(ok for _, ok, _ in said))
