def flat(v):
    return array.array("f", [x for p in v for x in (p.x, p.y, p.z)])


def steps():
    N = sorted({a.split("/")[-1].split(".")[0] for a in LIB.list_assets(OPT + "Presets", False)})
    say("presets", len(N))
    for n in N:
        if type(U.load_asset(f"{OPT}Presets/{n}")).__name__ != "MetaHumanCharacter":
            continue
        try:
            mix({n: 1})
        except Exception as e:
            say("no", n, str(e)[:80])
        yield 0.05
    ok = [n for n in FACES if len(FACES[n]) == 1397]
    import json

    json.dump({n: FACES[n] for n in ok}, open(H + "/presets.json", "w"))
    say("faces", len(ok), ok)
    if len(ok) < 2:
        raise RuntimeError("Need at least two compatible Creator presets")
    W = ok
    k0 = [sum(FACES[n][i] for n in W) / len(W) for i in range(1397)]
    json.dump(k0, open(H + "/base_coef.json", "w"))
    edit(ASSET[subject])
    S.remove_face_rig(c)
    bald()
    yield 3
    respawn()
    yield 6
    S.set_face_model_coefficients(c, k0)
    a = verts()
    n = 24049
    flat(a[:n]).tofile(open(H + "/base_verts.bin", "wb"))
    g = S.get_mesh_data_for_conforming(comp("Face").get_skeletal_mesh_asset())
    flat(g[0]).tofile(open(H + "/face_v.bin", "wb"))
    array.array("i", list(g[1])).tofile(open(H + "/face_t.bin", "wb"))
    say("face topo", len(g[0]), len(g[1]))
    json.dump([(l.x, l.y, l.z) for l in S.get_face_landmarks(c)], open(H + "/base_lm.json", "w"))
    body = S.get_mesh_data_for_conforming(comp("Body").get_skeletal_mesh_asset())
    flat(body[0]).tofile(open(H + "/body_v.bin", "wb"))
    array.array("i", list(body[1])).tofile(open(H + "/body_t.bin", "wb"))
    flat(a).tofile(open(H + "/combined.bin", "wb"))
    ix = []
    p = 1
    for r in range(int(k0[0])):
        m = int(round(k0[p + 8]))
        ix += list(range(p + 9, p + 9 + m))
        p += 9 + m
    say("shape numbers", len(ix), "end", p)
    json.dump(ix, open(H + "/basis_ix.json", "w"))
    t0 = time.time()
    if not ix or p != len(k0):
        raise ValueError("Unexpected Creator coefficient layout")
    with open(H + "/basis.partial", "wb") as o:
        for q, i in enumerate(ix):
            k = list(k0)
            k[i] += 2.0
            S.set_face_model_coefficients(c, k)
            flat(verts()[:n]).tofile(o)
            if q % 100 == 0:
                say("basis", q, round(time.time() - t0))
            if q % 20 == 0:    # every shape leaves .14 GB behind, and there are 1198
                U.SystemLibrary.execute_console_command(None, "TRANSACTION RESET")
                U.SystemLibrary.collect_garbage()
            if q % 4 == 0:
                yield 0.01
    S.set_face_model_coefficients(c, k0)
    S.commit_face_state(c)
    os.replace(H + "/basis.partial", H + "/basis.bin")
    say("basis whole", round(time.time() - t0))
