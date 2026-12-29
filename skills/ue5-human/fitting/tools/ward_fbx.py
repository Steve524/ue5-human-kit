"""blender -b -P ward_fbx.py -- <work> <who_nn..>: the garments wardrobe.py made (ward/<who>_<nn>_<name>.npz) as skinned meshes on her own bones -> ward/<who>_<nn>_<name>.fbx, and ward/<who>_<nn>_under.txt, the points of her that they hide."""

import sys, bpy, glob, os, numpy as np

A = sys.argv[sys.argv.index("--") + 1 :]
H = A[0]
for q in A[1:]:
    who, nn = q.split("_")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=f"{H}/{who}_body.fbx")
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    [bpy.data.objects.remove(o) for o in list(bpy.data.objects) if o.type == "MESH"]
    hide = []
    for f in sorted(glob.glob(f"{H}/ward/{who}_{nn}_*.npz")):
        n = os.path.basename(f)[:-4]
        Z = np.load(f)
        v = Z["v"] * [0.01, -0.01, 0.01]
        t = Z["t"][:, ::-1]
        uv = Z["uv"][:, ::-1]
        hide.append(Z["hide"])
        me = bpy.data.meshes.new(n)
        me.from_pydata(v.tolist(), [], t.tolist())
        me.update()
        l = me.uv_layers.new(name="UVMap")
        l.data.foreach_set("uv", uv.reshape(-1).astype("f4"))
        me.shade_smooth()
        me.materials.append(bpy.data.materials.new("cloth"))
        assert len(me.polygons) == len(t)
        o = bpy.data.objects.new(n, me)
        bpy.context.collection.objects.link(o)
        bones = [str(b) for b in Z["bones"]]
        wi, ww = Z["wi"], Z["ww"] / Z["ww"].sum(1, keepdims=True)
        G = {}
        for i in range(len(v)):
            for b, w in zip(wi[i], ww[i]):
                if w > 0.004:
                    (G.get(b) or G.setdefault(b, o.vertex_groups.new(name=bones[b]))).add(
                        [i], float(w), "REPLACE"
                    )
        o.parent = rig
        m = o.modifiers.new("rig", "ARMATURE")
        m.object = rig
        bpy.ops.object.select_all(action="DESELECT")
        rig.select_set(True)
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        o.matrix_world = __import__("mathutils").Matrix.Identity(4)
        bpy.context.view_layer.update()
        bpy.ops.export_scene.fbx(
            filepath=f"{H}/ward/{n}.fbx",
            use_selection=True,
            object_types={"ARMATURE", "MESH"},
            add_leaf_bones=False,
            bake_anim=False,
            mesh_smooth_type="FACE",
            use_mesh_modifiers=False,
        )
        print("FBX", n, len(v), [round(x, 3) for x in o.matrix_world.translation])
        bpy.data.objects.remove(o)
    np.savetxt(f"{H}/ward/{who}_{nn}_under.txt", np.concatenate(hide), "%.3f")
