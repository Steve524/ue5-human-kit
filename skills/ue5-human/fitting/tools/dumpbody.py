"""blender -b -P dumpbody.py -- <work> <who..>: her body and chest as one mesh in cm, front +y, with skin weights -> cloth/<who>_body.npz"""

import sys, bpy, bmesh, numpy as np

A = sys.argv[sys.argv.index("--") + 1 :]
H = A[0]
for WHO in A[1:]:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    def load(f):
        old = set(bpy.data.objects)
        bpy.ops.import_scene.fbx(filepath=f"{H}/{f}.fbx")
        new = [o for o in bpy.data.objects if o not in old]
        return max((o for o in new if o.type == "MESH"), key=lambda o: len(o.data.vertices)), next(
            o for o in new if o.type == "ARMATURE"
        )

    body, rig = load(WHO + "_body")
    face, _ = load(WHO + "_face")
    bones = [b.name for b in rig.data.bones]
    V = []
    T = []
    W = []
    n = 0
    for o in (body, face):
        m = np.array(o.matrix_world)
        me = o.data
        me.calc_loop_triangles()
        v = np.array([x.co[:] for x in me.vertices])
        v = v @ m[:3, :3].T + m[:3, 3]
        t = np.array([x.vertices[:] for x in me.loop_triangles])
        mi = np.array([x.material_index for x in me.loop_triangles])
        if o is face:
            low = mi[v[t].mean(1)[:, 2] < 1.40]
            t = t[(mi == np.bincount(low).argmax()) & (v[t].mean(1)[:, 2] < 1.56)]
        names = [g.name for g in o.vertex_groups]
        w = np.zeros((len(v), len(bones)), "f4")
        for x in me.vertices:
            for g in x.groups:
                w[
                    x.index,
                    bones.index(names[g.group]) if names[g.group] in bones else bones.index("neck_02"),
                ] += g.weight
        V.append(v)
        T.append(t + n)
        W.append(w)
        n += len(v)
    V = np.concatenate(V) * [100, -100, 100]
    W = np.concatenate(W)
    T = np.concatenate(T)[:, ::-1]
    J = np.array([rig.matrix_world @ b.head_local for b in rig.data.bones]) * [100, -100, 100]
    u = np.unique(T)
    r = np.zeros(len(V), int)
    r[u] = np.arange(len(u))
    np.savez(f"{H}/cloth/{WHO}_body.npz", v=V[u], t=r[T], w=W[u], bones=bones, joints=J)
    print(WHO, V[u].min(0).round(1), V[u].max(0).round(1), len(u), len(T))
