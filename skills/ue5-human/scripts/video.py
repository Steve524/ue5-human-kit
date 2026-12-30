#!/usr/bin/env python3
"""Joins numbered pictures into a film: an mp4 at full size, and a small GIF for pages that show no mp4, such as a README on GitHub.

  video.py --blender PATH [--mp4 OUT.mp4] [--gif OUT.gif] PICTURES [PICTURES ...]
      PICTURES is a pattern such as frames/walk_side_%04d.png. Several stand side by side; a shorter one starts over until the longest is done.
  video.py --blender PATH --film FOLDER [--to FOLDER]
      every clip in the film.json that unreal/meta_picture.py wrote, as <who>_<clip>.mp4 and .gif

From Python: join(blender, [pattern, ...], mp4=, gif=) and film(blender, folder, to).
Runs on plain Python and starts Blender, which reads the pictures and writes the mp4. The GIF is written here: Blender knows none.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

FPS = 30
WIDTH, LIMIT = 480, 5_000_000    # of a GIF: pixels across, bytes
LASTS = 6                        # seconds an mp4 goes on at least: unlike a GIF it does not start over by itself


def join(blender, patterns, mp4=None, gif=None, fps=FPS, width=WIDTH, limit=LIMIT, sound=None):
    """One film of all of them side by side. Give clips of one animation, or their loops will not meet."""
    said = dict(patterns=[os.path.abspath(p) for p in patterns], mp4=mp4 and os.path.abspath(mp4), gif=gif and os.path.abspath(gif), fps=fps, width=width, limit=limit, sound=sound and os.path.abspath(sound))
    for out in (mp4, gif):
        if out:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            if os.path.exists(out):
                os.remove(out)    # an old one must not pass for the new
    return inside(blender, said, [o for o in (mp4, gif) if o])


def inside(blender, said, makes=()):
    for _ in range(2):    # Blender itself falls over now and then when several run: then once more
        ran = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.abspath(__file__), "--", json.dumps(said)],
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lacking = [m for m in makes if not os.path.exists(m)]
        if ran.returncode in (0, 1) and "ACCESS_VIOLATION" not in ran.stdout + ran.stderr:    # no crash: the same would come out
            break
    if ran.returncode or lacking:
        raise RuntimeError(f"no film {lacking}:\n" + (ran.stdout + ran.stderr)[-2000:])
    return [line for line in ran.stdout.splitlines() if line.startswith("FILM ")]


def film(blender, folder, to=None, shots="film.json"):
    with open(os.path.join(folder, shots), encoding="utf-8") as f:
        shot = json.load(f)
    inside(blender, dict(close=[[os.path.abspath(os.path.join(folder, p)) for p in pair] for c in shot["clips"].values() for pair in zip(c["views"], c["leads"])]))
    with ThreadPoolExecutor(4) as several:    # each in a Blender of its own
        jobs = []
        for name, clip in shot["clips"].items():
            for kind in ("mp4", "gif"):
                out = os.path.join(to or folder, f"{shot['who']}_{name}.{kind}")
                jobs.append(several.submit(join, blender, [os.path.join(folder, v) for v in clip["views"]], fps=shot["fps"], sound=clip.get("sound") and os.path.join(folder, clip["sound"]), **{kind: out}))
        return [line for j in jobs for line in j.result()]


# --- inside Blender --------------------------------------------------------------------------------------------------------------------

def pictures(pattern):
    found = []
    while os.path.exists(pattern % len(found)):
        found.append(pattern % len(found))
    if not found:
        raise SystemExit(f"STOP: no {pattern % 0}")
    return found


def close_loop(pattern, lead):
    """Fades the last pictures into those from before the first, which run on into it. Body and ground are the same in both: only the hair is not."""
    import OpenImageIO as oiio
    if not os.path.exists(lead % 0):    # done before
        return
    clip, before = pictures(pattern), pictures(lead)
    for n, (old, new) in enumerate(zip(clip[-len(before):], before)):
        share = (n + 1) / (len(before) + 1)
        a = (read(old) * (1 - share) + read(new) * share + .5).astype("uint8")
        out = oiio.ImageOutput.create(old)
        out.open(old, oiio.ImageSpec(a.shape[1], a.shape[0], 3, "uint8"))
        out.write_image(a)
        out.close()
    for p in before:
        os.remove(p)


def read(path):
    import OpenImageIO as oiio
    im = oiio.ImageInput.open(path)
    if not im:
        raise SystemExit(f"STOP: cannot read {path}")
    a = im.read_image(0, 0, 0, 3, "uint8")
    im.close()
    return a


def write_mp4(clips, path, fps, sound=None):
    """Blender's own video editor, with the pictures side by side on it."""
    import bpy
    sizes = [read(c[0]).shape for c in clips]
    long = max(map(len, clips))
    total = long if sound else long * max(1, math.ceil(LASTS * fps / long))
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = sum(s[1] for s in sizes) // 2 * 2, max(s[0] for s in sizes) // 2 * 2, 100
    r.fps, r.fps_base, scene.frame_start, scene.frame_end = fps, 1, 1, total
    scene.view_settings.view_transform = "Standard"    # the colours as they are in the pictures
    r.use_sequencer, r.use_compositing = True, False
    strips = scene.sequence_editor_create().strips
    left = 0
    for n, (clip, (high, wide, _)) in enumerate(zip(clips, sizes)):
        s = strips.new_image(f"clip{n}", clip[0], n + 1, 1, fit_method="ORIGINAL")
        for k in range(1, total):
            s.elements.append(os.path.basename(clip[k % len(clip)]))
        s.frame_final_duration = total
        s.blend_type = "ALPHA_OVER"
        s.transform.offset_x = left + wide / 2 - r.resolution_x / 2
        left += wide
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "VIDEO"
    r.image_settings.file_format = "FFMPEG"
    f = r.ffmpeg
    f.format, f.codec, f.constant_rate_factor, f.ffmpeg_preset, f.gopsize, f.audio_codec = "MPEG4", "H264", "HIGH", "GOOD", fps, "AAC" if sound else "NONE"
    if sound:
        strips.new_sound("sound", sound, len(clips) + 1, 1)
        f.audio_bitrate = 160
    r.filepath, r.use_file_extension = path, False
    bpy.ops.render.render(animation=True)
    print(f"FILM {path}: {r.resolution_x} x {r.resolution_y}, {total} frames, {os.path.getsize(path) / 1e6:.1f} MB")


def smaller(a, wide):
    """To `wide` pixels across, every new pixel the mean of those it covers."""
    import OpenImageIO as oiio
    high = round(a.shape[0] * wide / a.shape[1])
    return oiio.ImageBufAlgo.resize(oiio.ImageBuf(a.copy()), "box", 0, oiio.ROI(0, wide, 0, high, 0, 1, 0, 3)).get_pixels(oiio.FLOAT) * 255


def palette(pixels, count):
    """The colours that stand for all of them: halves the box with the widest spread until there are enough, then lets each move to the middle of its own."""
    import numpy as np
    boxes = [pixels]
    spread = [float(pixels.var(0).max() * len(pixels))]
    while len(boxes) < count and max(spread) > 0:
        i = int(np.argmax(spread))
        b = boxes.pop(i)
        spread.pop(i)
        axis = int(b.var(0).argmax())
        cut = b[:, axis] > b[:, axis].mean()
        for half in (b[cut], b[~cut]):
            boxes.append(half)
            spread.append(float(half.var(0).max() * len(half)))
    p = np.array([b.mean(0) for b in boxes], np.float32)
    for _ in range(4):
        near = nearest(pixels, p)
        n = np.bincount(near, minlength=len(p))
        for c in range(3):
            p[:, c] = np.where(n, np.bincount(near, pixels[:, c], len(p)) / np.maximum(n, 1), p[:, c])
    return np.clip(np.rint(p), 0, 255)


def nearest(pixels, p):
    import numpy as np
    out = np.empty(len(pixels), np.int64)
    for i in range(0, len(pixels), 1 << 15):
        a = pixels[i:i + (1 << 15)]
        out[i:i + len(a)] = ((p * p).sum(1) - 2 * a @ p.T).argmin(1)
    return out


def lzw(codes):
    """GIF's packing of one frame of 8-bit numbers."""
    out, held, bits = bytearray(), 256, 9    # 256 starts afresh, 257 ends
    size, known, following = 9, {}, 258
    codes = iter(codes)
    at = next(codes)
    for c in codes:
        key = at << 8 | c
        if key in known:
            at = known[key]
            continue
        held |= at << bits
        bits += size
        if following < 4096:
            known[key] = following
            if following == 1 << size:
                size += 1
            following += 1
        else:
            held |= 256 << bits
            bits += size
            size, known, following = 9, {}, 258
        if bits > 512:
            whole = bits >> 3
            out += (held & (1 << (whole << 3)) - 1).to_bytes(whole, "little")
            held >>= whole << 3
            bits &= 7
        at = c
    held |= at << bits
    bits += size
    if following == 1 << size and size < 12:
        size += 1
    held |= 257 << bits
    bits += size
    return bytes(out + held.to_bytes((bits + 7) >> 3, "little"))


def gif_bytes(frames, delays, colours=255, same=3.):
    """frames: pictures of 0 to 255, all of one size. delays: how long each stays, in hundredths of a second.

    One palette for all, so that nothing flickers. A pixel that has hardly changed is left as it was, which is what keeps the file small."""
    import numpy as np
    high, wide, _ = frames[0].shape
    every = max(1, len(frames) * high * wide // 200_000)
    p = palette(np.concatenate([f.reshape(-1, 3)[n % every::every] for n, f in enumerate(frames)]), colours)
    step = 4    # the nearest colour of every cell of a grid, worked out once
    grid = np.stack(np.meshgrid(*[np.arange(0, 256, step) + (step - 1) / 2] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    cells = nearest(grid, p).astype(np.uint8).reshape([256 // step] * 3)
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16 - .47
    dots = np.tile(bayer, (high // 4 + 1, wide // 4 + 1))[:high, :wide, None] * 5    # soft shades without bands, and the dots stay in place from frame to frame
    table = np.zeros((256, 3), np.uint8)
    table[:len(p)] = p
    out = bytearray(b"GIF89a" + wide.to_bytes(2, "little") + high.to_bytes(2, "little") + b"\xf7\0\0" + table.tobytes() + b"\x21\xff\x0bNETSCAPE2.0\x03\x01\0\0\0")
    shown = None
    for f, delay in zip(frames, delays):
        near = cells[tuple(np.moveaxis(np.clip(f + dots, 0, 255).astype(np.uint8) // step, -1, 0))]
        if shown is None:
            codes, was = near, f.copy()
        else:
            still = np.abs(f - was).max(-1) < same
            codes = np.where(still, 255, near)
            was[~still] = f[~still]
        shown = codes
        packed = lzw(codes.ravel().tolist())
        out += b"\x21\xf9\x04\x05" + delay.to_bytes(2, "little") + b"\xff\0" + b"\x2c\0\0\0\0" + wide.to_bytes(2, "little") + high.to_bytes(2, "little") + b"\0\x08"
        for i in range(0, len(packed), 255):
            out += bytes([len(packed[i:i + 255])]) + packed[i:i + 255]
        out += b"\0"
    return bytes(out + b"\x3b")


def write_gif(clips, path, fps, width, limit):
    """Gives up frames, then colours, then size until it is small enough."""
    import numpy as np
    long, wides = max(map(len, clips)), [read(c[0]).shape[1] for c in clips]
    cache = {}

    def small(k, across):
        if (k, across) not in cache:
            whole = [read(c[k % len(c)]) for c in clips]
            tall = max(a.shape[0] for a in whole)
            whole = [np.pad(a, ((tall - a.shape[0], 0), (0, 0), (0, 0)), "edge") for a in whole]
            cache[k, across] = smaller(np.concatenate(whole, 1), min(across, sum(wides)))
        return cache[k, across]
    for every, colours, same, across in ((1, 255, 3., 1.), (2, 255, 3., 1.), (2, 128, 5., 1.), (3, 128, 5., 1.), (3, 96, 6., .8), (3, 64, 8., .6)):
        if every > 1 and long < 24:
            continue
        kept = range(0, long, every)
        ends = [round(100 * min(k + every, long) / fps) for k in kept]    # hundredths are too coarse for 30 a second: 3, 4, 3 comes out right in the end
        made = gif_bytes([small(k, round(width * across)) for k in kept], [b - a for a, b in zip([0] + ends, ends)], colours, same)
        if len(made) <= limit:
            break
    else:
        raise SystemExit(f"STOP: {path} stays over {limit / 1e6:.1f} MB: give it fewer frames")
    with open(path, "wb") as f:
        f.write(made)
    print(f"FILM {path}: {min(round(width * across), sum(wides))} wide, {len(kept)} frames, {colours} colours, {len(made) / 1e6:.1f} MB")


def main():
    if "bpy" in sys.modules or "--" in sys.argv:
        said = json.loads(sys.argv[sys.argv.index("--") + 1])
        for pair in said.get("close", []):
            close_loop(*pair)
        clips = [pictures(p) for p in said.get("patterns", [])]
        if said.get("gif"):
            write_gif(clips, said["gif"], said["fps"], said["width"], said["limit"])
        if said.get("mp4"):
            write_mp4(clips, said["mp4"], said["fps"], said.get("sound"))
        return
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("pictures", nargs="*")
    a.add_argument("--blender", required=True)
    a.add_argument("--mp4")
    a.add_argument("--gif")
    a.add_argument("--film")
    a.add_argument("--to")
    a.add_argument("--shots", default="film.json", help="another list of clips than film.json")
    a.add_argument("--fps", type=int, default=FPS)
    a.add_argument("--width", type=int, default=WIDTH)
    o = a.parse_args()
    if not o.film and not (o.pictures and (o.mp4 or o.gif)):
        a.error("name --film, or pictures and --mp4 or --gif")
    print(*(film(o.blender, o.film, o.to, o.shots) if o.film else join(o.blender, o.pictures, o.mp4, o.gif, o.fps, o.width)), sep="\n")


if __name__ == "__main__":
    main()
