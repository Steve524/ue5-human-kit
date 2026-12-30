"""blender -b -P props_fbx.py -- <work> <who_nn..>: what props.py built, as still meshes -> ward/prop_<who>_<nn>_<bone>.fbx"""

import sys, bpy, glob, os, numpy as np

A = sys.argv[sys.argv.index("--") + 1 :]
H = A[0]
for q in A[1:]:
    for f in sorted(glob.glob(f"{H}/ward/prop_{q}_*.npz")):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        n = os.path.basename(f)[:-4]
        Z = np.load(f)
        me = bpy.data.meshes.new(n)
        me.from_pydata((Z["v"] * [0.01, -0.01, 0.01]).tolist(), [], Z["t"][:, ::-1].tolist())
        me.update()
        [me.materials.append(bpy.data.materials.new(str(x))) for x in Z["names"]]
        me.polygons.foreach_set("material_index", Z["m"].astype("i4"))
        me.uv_layers.new(name="UVMap")
        import bmesh

        b = bmesh.new()
        b.from_mesh(me)
        bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(b, faces=b.faces)
        b.to_mesh(me)
        me.shade_smooth()
        me.set_sharp_from_angle(angle=0.9)
        o = bpy.data.objects.new(n, me)
        bpy.context.collection.objects.link(o)
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.export_scene.fbx(
            filepath=f[:-4] + ".fbx",
            use_selection=True,
            object_types={"MESH"},
            bake_anim=False,
            mesh_smooth_type="FACE",
        )
        print("FBX", n, len(me.vertices))
