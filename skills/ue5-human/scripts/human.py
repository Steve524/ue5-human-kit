#!/usr/bin/env python3
"""Photoreal people for Unreal Engine 5. Run it from the folder you work in; everything it makes goes into ./humans.

  human.py init [--project X.uproject] [--blender PATH] [--unreal PATH] [--assets DIR] [--triangles N] [--token-file FILE]
      once per project: finds the programs, sets up Blender's MPFB add-on and Unreal's skeleton, writes humans/settings.json
  human.py new WHO [MODEL] [--zip FILE]
      MODEL is a Sketchfab address or id. Fetches it, writes humans/WHO.py and draws its marks. Run it again after an edit to see the marks and the hair anew.
  human.py check WHO [--no-pictures]
      builds what has changed, measures it, draws the pictures for the reviewer, writes the credits
  human.py import WHO
      brings them into the Unreal project and takes their picture there

Needs only Python 3.9 or newer; the rest runs inside Blender and Unreal.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE, UNREAL = os.path.join(HERE, "engine"), os.path.join(HERE, "unreal")
HUMANS = os.path.abspath("humans")
SETTINGS = os.path.join(HUMANS, "settings.json")
PACKS = [f"https://{h}.makehumancommunity.org/asset_packs/{{0}}/{{0}}_{{1}}.zip" for h in ("files", "files1", "files2")]
KINDS = {"makehuman_system_assets": "cc0", "shirts01": "cc0", "shirts02": "ccby", "shirts03": "ccby", "pants01": "cc0", "pants02": "ccby", "shoes01": "cc0", "shoes02": "ccby", "shoes03": "ccby"}
FREE = {"CC Attribution": "CC BY 4.0", "CC0 Public Domain": "CC0"}
SKELETON = "Characters/Mannequins/Meshes/SK_Mannequin.uasset"
AGENT = {"User-Agent": "ue5-human-kit"}


def stop(why):
    raise SystemExit("STOP: " + why)


def slashes(p):
    return os.path.abspath(os.path.expanduser(p)).replace("\\", "/")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(path, what):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(what, f, indent=1, ensure_ascii=False)


def settings():
    if not os.path.exists(SETTINGS):
        stop(f"no {SETTINGS}. Run `human.py init` here first, or go to the folder that has it")
    return load(SETTINGS)


def run(command, log, env=None, says=None):
    """Runs a program with its words in a log. Fails if it did, or if a script in it did: Blender and Unreal both leave with 0 after a Python error."""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    began = time.time()
    around = {k: v for k, v in os.environ.items() if k != "SKETCHFAB_TOKEN"}    # no business of theirs
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**around, "PYTHONUTF8": "1", **(env or {})}).returncode
    with open(log, encoding="utf-8", errors="replace") as f:
        words = f.read()
    if code or "Traceback (most recent call last)" in words or re.search(r"^STOP: ", words, re.M) or says and says not in words:
        at = max(words.rfind("Traceback (most recent call last)"), words.rfind("STOP: "))
        print(words[at:][:1500] if at >= 0 else words[-1500:])
        stop(f"that failed (code {code}). Everything it said: {log}")
    print(f"  {time.time() - began:.0f} s")
    return words


def blender(have, script, log, *args, env=None):
    resources = os.path.join(have["assets"], "blender")
    return run([have["blender"], "-b", "--python-exit-code", "1", "-P", os.path.join(ENGINE, script), "--", *args], log, {"BLENDER_USER_RESOURCES": resources, **(env or {})})


def download(to, *urls):
    """Whole or not at all, from the first address that has it."""
    os.makedirs(os.path.dirname(to), exist_ok=True)
    part = f"{to}.{os.getpid()}.part"    # two runs at once keep out of each other's way
    for url in urls:
        print("  fetching", url.split("?")[0])
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                if r.headers.get("Content-Length") and f.tell() != int(r.headers["Content-Length"]):
                    raise OSError("it broke off")
            return os.replace(part, to)
        except (urllib.error.URLError, OSError) as e:
            print("  no:", e)
    if os.path.exists(part):
        os.remove(part)
    stop("could not fetch " + os.path.basename(to))


def unpack(archive, to):
    """Unzips into a folder of its own, and only there."""
    to = os.path.realpath(to)
    part = f"{to}.{os.getpid()}.part"
    shutil.rmtree(part, ignore_errors=True)
    try:
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if not os.path.realpath(os.path.join(part, n)).startswith(os.path.realpath(part) + os.sep):
                    stop(f"{archive}: {n} would land outside its folder")
            z.extractall(part)
    except zipfile.BadZipFile:
        stop(f"{archive} is not a zip file")
    if os.path.exists(to):    # another run was quicker
        shutil.rmtree(part)
    else:
        os.replace(part, to)


# --- init ------------------------------------------------------------------------------------------------------------------------------

def find_blender(said):
    if said:
        return said
    places = [shutil.which("blender"), *sorted(glob.glob("C:/Program Files/Blender Foundation/Blender */blender.exe"), reverse=True), "/Applications/Blender.app/Contents/MacOS/Blender"]
    return next((p for p in places if p and os.path.exists(p)), None)


def find_unreal(said):
    if said:
        return said
    places = []
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\EpicGames\Unreal Engine") as k:
                for i in range(winreg.QueryInfoKey(k)[0]):
                    with winreg.OpenKey(k, winreg.EnumKey(k, i)) as v:
                        places.append(winreg.QueryValueEx(v, "InstalledDirectory")[0])
        except OSError:
            pass
    for root in ("C:/Program Files/Epic Games", "~/Epic Games", "D:/Epic Games", "/Users/Shared/Epic Games", "~/UnrealEngine"):
        places += glob.glob(os.path.expanduser(root) + "/UE_5*") + [os.path.expanduser(root)]
    places = [p for p in places if editor(p)]
    number = lambda p: [int(x) for x in re.findall(r"\d+", os.path.basename(p.rstrip("/\\")))]
    return max(places, key=number, default=None)


def editor(unreal):
    for p in ("Win64/UnrealEditor-Cmd.exe", "Mac/UnrealEditor-Cmd", "Mac/UnrealEditor", "Linux/UnrealEditor-Cmd", "Linux/UnrealEditor"):
        p = os.path.join(unreal, "Engine/Binaries", p)
        if os.path.exists(p):
            return p


def mannequin(have, content):
    """Puts Unreal's own mannequin into a project that lacks it. Never over a file that is there."""
    if os.path.exists(os.path.join(content, SKELETON)):
        return
    places = [os.path.join(os.path.dirname(have.get("project", "")), "Content/Characters/Mannequins"), os.path.join(have["unreal"], "Templates/TemplateResources/High/Characters/Content/Mannequins")]
    theirs = next((p for p in places if os.path.exists(os.path.join(p, "Meshes/SK_Mannequin.uasset"))), None)
    if not theirs:
        stop("neither your project nor this Unreal has the mannequin. Open your project, choose Add > Add Feature or Content Pack > Third Person, and run this again")
    print("adding Unreal's mannequin to", content)
    for folder, _, files in os.walk(theirs):
        to = os.path.join(content, "Characters/Mannequins", os.path.relpath(folder, theirs))
        os.makedirs(to, exist_ok=True)
        for f in files:
            if not os.path.exists(os.path.join(to, f)):
                shutil.copy2(os.path.join(folder, f), to)


def unreal(have, project, script, log, says, env, draws=False):
    """One script in one Unreal without a window. draws: in the whole editor, which has a world that moves on from frame to frame."""
    if not have.get("unreal"):
        stop("settings.json names no Unreal. Run init again with --unreal")
    command = [editor(have["unreal"]), os.path.abspath(project), "-EnablePlugins=PythonScriptPlugin,EditorScriptingUtilities",
               *(["-ExecutePythonScript=" + slashes(os.path.join(UNREAL, script)), "-RenderOffscreen", "-nosound"] if draws else ["-AllowCommandletRendering", "-run=pythonscript", "-script=" + slashes(os.path.join(UNREAL, script))]), "-unattended", "-nosplash", "-stdout", "-FullStdOutLogOutput"]
    return run(command, log, env, says)


def init(o):
    had = load(SETTINGS) if os.path.exists(SETTINGS) else {}
    have = dict(had, assets=slashes(o.assets or had.get("assets") or "~/ue5-human-assets"), triangles=o.triangles or had.get("triangles", 70000))
    b, u = find_blender(o.blender or had.get("blender")), find_unreal(o.unreal or had.get("unreal"))
    if not b or not os.path.exists(b):
        stop("no Blender found. Install 5.3 or newer from blender.org, or say where it is with --blender")
    if not u or not editor(u):
        stop("no Unreal Engine 5 found. Say where it is with --unreal (the folder that holds Engine)")
    have.update(blender=slashes(b), unreal=slashes(u))
    if o.token_file:
        if not os.path.isfile(slashes(o.token_file)):
            stop(f"no file {o.token_file}")
        have["token_file"] = slashes(o.token_file)
    project = o.project or had.get("project") or next(iter(glob.glob("*.uproject")), None)
    if project:
        if not project.endswith(".uproject") or not os.path.exists(project):
            stop(f"{project} is not a .uproject file")
        have["project"] = slashes(project)
    save(SETTINGS, have)    # so that a second try after a failure needs no arguments
    if not os.path.exists(os.path.join(HUMANS, ".gitignore")):    # the person files are worth keeping, the rest is made from them
        with open(os.path.join(HUMANS, ".gitignore"), "w", encoding="utf-8", newline="\n") as f:
            f.write("settings.json\n*/\n")
    resources = os.path.join(have["assets"], "blender")
    if not glob.glob(os.path.join(resources, "extensions", "*", "mpfb")):
        print("adding MPFB (MakeHuman) to a Blender profile of this kit's own; yours stays as it is")
        run([have["blender"], "--online-mode", "-b", "--command", "extension", "install", "--sync", "--enable", "mpfb"], os.path.join(HUMANS, "logs/mpfb.log"), {"BLENDER_USER_RESOURCES": resources})
        if not glob.glob(os.path.join(resources, "extensions", "*", "mpfb")):
            stop("Blender did not install MPFB: see humans/logs/mpfb.log")
    skeleton = os.path.join(have["assets"], "skeleton.fbx")
    if not os.path.exists(skeleton):
        print("exporting the mannequin's skeleton from Unreal (the first start is slow)")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if sys.version_info >= (3, 10) else tempfile.TemporaryDirectory() as scratch:
            mannequin(have, os.path.join(scratch, "Content"))
            save(os.path.join(scratch, "Scratch.uproject"), {"FileVersion": 3, "Plugins": [{"Name": "PythonScriptPlugin", "Enabled": True}]})
            unreal(have, os.path.join(scratch, "Scratch.uproject"), "export_skeleton.py", os.path.join(HUMANS, "logs/skeleton.log"), "HUMAN skeleton exported", {"HUMAN_TO": skeleton})
        if not os.path.exists(skeleton):
            stop("Unreal wrote no skeleton: see humans/logs/skeleton.log")
    print("READY", json.dumps(have, indent=1))
    if "project" not in have:
        print("No .uproject yet: everything but `import` works. Add it with init --project")


# --- new -------------------------------------------------------------------------------------------------------------------------------

def model_id(said):
    m = re.search(r"([0-9a-f]{32})(?:[/?#].*)?$", said)
    if not m:
        stop(f"{said!r} is not a Sketchfab address or id: it ends in 32 letters and digits")
    return m[1]


def ask(path, token=None):
    head = dict(AGENT, **({"Authorization": "Token " + token} if token else {}))
    try:
        with urllib.request.urlopen(urllib.request.Request("https://api.sketchfab.com/v3/" + path, headers=head), timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        stop(f"Sketchfab answers {e.code} to {path}" + (": the token is wrong or has run out" if e.code in (401, 403) else ""))
    except urllib.error.URLError as e:
        stop(f"Sketchfab cannot be reached: {e.reason}")


def fetch(have, uid, archive=None):
    """A source model with a note of who made it. Only licences that allow a changed copy in a game."""
    to = os.path.join(have["assets"], "sources", uid)
    if os.path.exists(os.path.join(to, "source.json")):
        return
    about = ask("models/" + uid)
    licence = (about.get("license") or {}).get("label", "none")
    if licence not in FREE:
        stop(f"{about['name']}: its licence is {licence}. Only CC BY and CC0 may be changed and shipped; pick another model")
    if not archive:
        token = os.environ.get("SKETCHFAB_TOKEN")
        if not token and os.path.isfile(have.get("token_file", "")):
            with open(have["token_file"], encoding="utf-8") as f:
                token = f.read().strip()
        if not token:
            stop(f"no Sketchfab token. Either open {about['viewerUrl']}, Download 3D Model > glTF, and run this again with --zip <that file>;\n"
                 "or put your API token (Sketchfab > Settings > Password & API) in a file outside any repo and run init --token-file <file>")
        archive = os.path.join(have["assets"], "sources", uid + ".zip")
        download(archive, ask(f"models/{uid}/download", token)["gltf"]["url"])
    unpack(archive, to)
    if not os.path.exists(os.path.join(to, "scene.gltf")):
        shutil.rmtree(to)
        stop(f"{archive} holds no scene.gltf: choose the glTF format, not USDZ, GLB or the original")
    if not glob.glob(os.path.join(to, "textures", "*baseColor*")):
        shutil.rmtree(to)
        stop(f"{about['name']} has no colour picture: pick a textured model")
    save(os.path.join(to, "source.json"), dict(name=about["name"], author=about["user"]["displayName"], licence=licence, url=about["viewerUrl"]))


TEMPLATE = '''"""{who}: say here who they are: age, build, clothes, and three things that set them apart from the people you have.

Units are metres. x is out from the middle of the face, y back from its front, z up. Colours are linear light, 0 to 1.
"""

# The head: "{name}" by {author}, {licence}.
source = "{uid}"

head = dict(
    # Read off humans/{who}/marks_front.jpg and marks_left.jpg, in their pixels.
    # Settle turn first: the marks move with it. Degrees of yaw (more turns the face to the picture's right), pitch (more bows it), roll (more lowers the eye on the right).
    turn=(0, 0, 0),
    eyes=((420, 380), (580, 380)),        # the two pupils, in the front picture
    cut=((400, 720), (680, 600)),         # throat and nape, in the left picture: the neck is cut off along the line between them
    apart=.0317,                          # half the distance between the pupils: about .0312 for a woman, .0322 for a man
    # long=True, down=1.50,               # for hair that hangs below the cut, down to this height
    # Which points are hair. c: brightest channel, sat: saturation, X Y Z: place. marks_hair.jpg shows the answer in red.
    # First how dark (here c < .30; the printed numbers say where hair ends and skin begins), then where: not on the face, brows and beard stay skin.
    hairy=lambda c, sat, X, Y, Z: (c < .30) & (Z > EYES[2] - .21) & ((Y > -.03) | (Z > EYES[2] + .05)),
    # What of the source to drop, such as its collar. Blue in marks_hair.jpg.
    waste=lambda c, sat, X, Y, Z: (Z < EYES[2] - .10) & (c < .13),
    # Reshape the face until it is nobody's: ((outward, back, up), at (x, y, z) from the tip of the nose, so wide).
    moves=[],
    hair=((.040, .030, .022), (.150, .130, .110), .08),    # the dark strands, the pale ones, how many are pale
)

# MakeHuman's own sliders, 0 to 1. gender 0 woman, 1 man. age .5 is 25 years, .75 about 57. race: African, Asian, Caucasian shares.
body = dict(gender=0, age=.5, muscle=.5, weight=.5, height=.5, proportions=.5, race=(0, 0, 1))

shirt, shirt_colour = "tee", (.45, .45, .44)
trousers, trousers_colour = "straight_jeans", (.05, .07, .12)
shoes = "sneakers"
'''


def person_file(who):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", who):
        stop(f"{who!r}: use small letters, digits and _, starting with a letter")
    if who in ("settings", "logs"):
        stop(f"{who!r} is taken by the kit")
    return os.path.join(HUMANS, who + ".py")


def read_person(who):
    """What their file says, as far as the outside needs it: read by Blender's Python, which has numpy."""
    path = person_file(who)
    if not os.path.exists(path):
        stop(f"no {path}. Start one with `human.py new {who} <Sketchfab address>`")
    return path


def new(o):
    have, path = settings(), person_file(o.who)
    if not os.path.exists(path):
        if not o.model:
            stop(f"{o.who} is new: name the Sketchfab model their head comes from")
        uid = model_id(o.model)
        fetch(have, uid, o.zip)
        about = load(os.path.join(have["assets"], "sources", uid, "source.json"))
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(TEMPLATE.format(who=o.who, uid=uid, name=about["name"].replace('"', "'"), author=about["author"], licence=FREE[about["licence"]]))
        print("wrote", path)
    else:
        with open(path, encoding="utf-8") as f:
            said = re.search(r'^source\s*=\s*["\']([0-9a-f]{32})', f.read(), re.M)
        if not said:
            stop(f"{path} names no source")
        if o.model and model_id(o.model) != said[1]:
            stop(f"{path} is already made from another model. Change its `source` line, or pick another name")
        fetch(have, said[1], o.zip)
    out = os.path.join(HUMANS, o.who)
    os.makedirs(out, exist_ok=True)
    print("drawing the marks")
    words = blender(have, "marks.py", os.path.join(HUMANS, "logs", o.who + "_marks.log"), have["assets"], out, path)
    print(*re.findall(r"^MARKS .*", words, re.M), sep="\n")
    print(*sorted(glob.glob(os.path.join(out, "marks_*.jpg"))), sep="\n")


# --- check -----------------------------------------------------------------------------------------------------------------------------

def stamp(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else open(p, "rb").read())
        h.update(b"\0")
    return h.hexdigest()


def stamps(have, who, spec):
    """What the body, the head and the last check depend on. The same stamp means nothing has changed since."""
    code = lambda *names: [os.path.join(ENGINE, n) for n in names]
    body = stamp(json.dumps(spec["body_is"], sort_keys=True).encode(), *code("body.py", "cloth.py", "paint.py", "mesh.py", "raster.py", "person.py", "bake.py"), *(p for p in code("bake.dll") if os.path.exists(p)))
    head = stamp(body.encode(), person_file(who), *code("head.py", "sources.py"))
    return dict(body=body, head=head, checked=stamp(head.encode(), str(have["triangles"]).encode(), *code("measure.py", "poses.py")))


def need_packs(have, wants):
    for pack in sorted({p for p, _ in wants}):
        name = "makehuman_system_assets" if pack == "system" else pack
        to = os.path.join(have["assets"], "packs", pack)
        if not os.path.exists(to):
            archive = f"{to}.{os.getpid()}.zip"
            download(archive, *(p.format(name, KINDS[name]) for p in PACKS))
            unpack(archive, to)
            os.remove(archive)


def credits(have, source, wants):
    """Who made what this person wears and is made of. Names what it cannot tell."""
    lines, lacking = [], []
    s = load(os.path.join(have["assets"], "sources", source, "source.json"))
    lines.append(f"- Head: [{s['name']}]({s['url']}) by {s['author']}, {FREE.get(s['licence'], s['licence'])}, reshaped and repainted")
    lines.append("- Body and base mesh: [MakeHuman](http://www.makehumancommunity.org), CC0")
    for pack, piece in wants:
        notes = [load(f) for f in glob.glob(os.path.join(have["assets"], "packs", pack, "packs", "*.json"))]
        a = next((n[piece] for n in notes if piece in n), None)
        free = re.fullmatch(r"CC[ _-]*(0|BY)[ \d.]*", (a or {}).get("license") or "", re.I)    # not NC, ND or SA
        author = (a or {}).get("author")
        if not free or free[1] != "0" and author in (None, "", "unknown"):    # CC0 asks for no name
            lacking.append(f"{pack}/{piece}")
            continue
        lines.append(f"- {piece.split('_', 1)[-1].replace('_', ' ')}: by [{author or 'an unnamed maker'}]({a.get('source') or 'http://www.makehumancommunity.org'}), {re.sub('[_-]', ' ', a['license'])}, altered to fit")
    return lines, lacking


def check(o):
    have, path = settings(), read_person(o.who)
    out, log = os.path.join(HUMANS, o.who), lambda n: os.path.join(HUMANS, "logs", f"{o.who}_{n}.log")
    os.makedirs(out, exist_ok=True)
    said = os.path.join(out, o.who + "_said.json")
    run([have["blender"], "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.join(ENGINE, "said.py"), "--", path, said], log("said"))
    spec = load(said)
    fetch(have, spec["source"])
    need_packs(have, spec["packs"])
    done = os.path.join(out, "built.json")
    was = load(done) if os.path.exists(done) else {}
    now = stamps(have, o.who, spec)
    was.pop("checked", None)
    save(done, was)
    for part, script, makes in (("body", "body.py", f"{o.who}_body.blend"), ("head", "head.py", f"{o.who}.fbx")):
        if was.get(part) == now[part] and os.path.exists(os.path.join(out, makes)):
            print(f"{part}: as it was")
            continue
        print(f"building the {part}")
        was.pop(part, None)
        save(done, was)
        blender(have, script, log(part), have["assets"], out, path)
        if not os.path.exists(os.path.join(out, makes)):
            stop(f"{script} wrote no {makes}: see {log(part)}")
        was[part] = now[part]
        save(done, was)
    lines, lacking = credits(have, spec["source"], spec["packs"])
    with open(os.path.join(out, "CREDITS.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Credits for {o.who}\n\nKeep these with anything you ship.\n\n" + "\n".join(lines) + "\n")
    print("measuring")
    blender(have, "measure.py", log("measure"), out, path, str(have["triangles"]))
    found = load(os.path.join(out, "measured.json"))
    found += [dict(what="credits", ok=not lacking, says="every maker is named in CREDITS.md" if not lacking else "no free licence or no maker known for " + ", ".join(lacking))]
    save(os.path.join(out, "measured.json"), found)
    save(done, dict(was, checked=now["checked"]))
    if not o.no_pictures:
        print("drawing the pictures")
        blender(have, "pictures.py", log("pictures"), out, path)
    for f in found:
        print("PASS" if f["ok"] else "FAIL", f["what"] + ":", f["says"])
    if not o.no_pictures:
        print("Pictures for the reviewer:", *(os.path.join(out, f) for f in ("look_head.jpg", "look_body.jpg")), sep="\n  ")
    if not all(f["ok"] for f in found):
        raise SystemExit(1)


# --- import ----------------------------------------------------------------------------------------------------------------------------

def bring(o):
    have = settings()
    read_person(o.who)
    if not have.get("project"):
        stop("settings.json names no Unreal project. Run init --project X.uproject")
    out = os.path.join(HUMANS, o.who)
    built, said = os.path.join(out, "built.json"), os.path.join(out, o.who + "_said.json")
    checked = os.path.exists(built) and os.path.exists(said) and load(built).get("checked")
    if not checked or checked != stamps(have, o.who, load(said))["checked"]:
        stop(f"{o.who} is not checked as they are now. Run `human.py check {o.who}` first")
    bad = [f["what"] for f in load(os.path.join(out, "measured.json")) if not f["ok"]]
    if bad and not o.anyway:
        stop(f"{o.who} fails {', '.join(bad)}. Fix it, or import with --anyway")
    mannequin(have, os.path.join(os.path.dirname(have["project"]), "Content"))
    print("importing into", have["project"])
    env = {"HUMAN_FROM": slashes(out), "HUMAN_WHO": o.who}
    words = unreal(have, have["project"], "import_person.py", os.path.join(HUMANS, "logs", o.who + "_import.log"), f"HUMAN {o.who} done", env)
    for l in re.findall(r"(HUMAN .*)", words):
        print(" ", l.strip())
    print("taking pictures in Unreal")
    words = unreal(have, have["project"], "picture.py", os.path.join(HUMANS, "logs", o.who + "_picture.log"), f"HUMAN pictures of {o.who} done", env, draws=True)
    print(*re.findall(r"HUMAN no .*", words), *sorted(glob.glob(os.path.join(out, "unreal_*.png"))), sep="\n")
    print(f"In the editor: /Game/Humans/{o.who}/{o.who}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True, metavar="init | new | check | import")
    a = sub.add_parser("init")
    for n in ("project", "blender", "unreal", "assets", "token-file"):
        a.add_argument("--" + n)
    a.add_argument("--triangles", type=int)
    a.set_defaults(go=init)
    a = sub.add_parser("new")
    a.add_argument("who")
    a.add_argument("model", nargs="?")
    a.add_argument("--zip")
    a.set_defaults(go=new)
    a = sub.add_parser("check")
    a.add_argument("who")
    a.add_argument("--no-pictures", action="store_true")
    a.set_defaults(go=check)
    a = sub.add_parser("import")
    a.add_argument("who")
    a.add_argument("--anyway", action="store_true", help="although a check fails")
    a.set_defaults(go=bring)
    o = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
    o.go(o)


if __name__ == "__main__":
    main()
