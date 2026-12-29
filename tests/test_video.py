"""The GIF writer of video.py, read back by a reader of its own."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "skills", "ue5-human", "scripts"))
import video


def unpack(data):
    """LZW, told the plain way: the numbers one frame was packed from."""
    held, at, size, table, before, out = int.from_bytes(data, "little"), 0, 9, None, None, []
    while True:
        code = held >> at & (1 << size) - 1
        at += size
        if code == 256:
            table, size, before = [bytes([n]) for n in range(256)] + [b"", b""], 9, None
        elif code == 257:
            assert held >> at == 0 and len(data) == (at + 7) // 8
            return b"".join(out)
        else:
            word = table[code] if code < len(table) else before + before[:1]
            out.append(word)
            if before is not None and len(table) < 4096:
                table.append(before + word[:1])
            if len(table) == 1 << size and size < 12:
                size += 1
            before = word


def read_gif(b):
    wide, high = int.from_bytes(b[6:8], "little"), int.from_bytes(b[8:10], "little")
    table, i = np.frombuffer(b[13:13 + 768], np.uint8).reshape(-1, 3), 13 + 768
    shown, frames, delays = np.zeros((high, wide, 3), np.uint8), [], []
    while b[i] != 0x3b:
        picture = b[i] == 0x2c
        if not picture:
            assert b[i] == 0x21
            if b[i + 1] == 0xf9:
                delays.append(int.from_bytes(b[i + 4:i + 6], "little"))
            i += 2
        else:
            i += 11
        blocks = b""
        while b[i]:
            blocks += b[i + 1:i + 1 + b[i]]
            i += b[i] + 1
        i += 1
        if picture:
            codes = np.frombuffer(unpack(blocks), np.uint8).reshape(high, wide)
            shown = np.where(codes[..., None] == 255, shown, table[codes])
            frames.append(shown)
    return frames, delays


def test_lzw_comes_back():
    rng = np.random.default_rng(1)
    for codes in ([7], [7, 7], [1, 2, 3], [5] * 40000, rng.integers(0, 256, 30000).tolist(), rng.integers(0, 3, 50000).tolist(), *(rng.integers(0, 256, n).tolist() for n in range(250, 262))):
        assert list(unpack(video.lzw(codes))) == codes


def test_gif_shows_the_pictures():
    y, x = np.mgrid[0:90, 0:120].astype(np.float32)
    whole = [np.stack([x * 2, y * 2, 128 + 0 * x], -1) for _ in range(5)]
    for n, f in enumerate(whole):
        f[20:50, 10 + 15 * n:30 + 15 * n] = 250, 20, 30
    frames, delays = read_gif(video.gif_bytes(whole, [3, 4, 3, 3, 4]))
    assert delays == [3, 4, 3, 3, 4] and len(frames) == 5
    for a, b in zip(frames, whole):
        assert np.abs(a - b).mean() < 6 and np.abs(a - b).max() < 45


def test_a_clip_blender_crashed_over_is_tried_once_more(monkeypatch, tmp_path):
    out, tries = tmp_path / "x.gif", []

    class Ran:
        stdout, stderr = "FILM x", ""

    def run(codes, writes):
        tries.clear()
        out.unlink(missing_ok=True)

        def ran(*a, **k):
            tries.append(1)
            if writes[len(tries) - 1]:
                out.write_text("gif")
            r = Ran()
            r.returncode = codes[len(tries) - 1]
            return r
        monkeypatch.setattr(video.subprocess, "run", ran)
        try:
            return bool(video.inside("blender", {}, [str(out)])), len(tries)
        except RuntimeError:
            return False, len(tries)
    assert run((0,), (1,)) == (True, 1)
    assert run((3221225477, 0), (0, 1)) == (True, 2)    # Windows' number for a crash
    assert run((-11, -11), (0, 0)) == (False, 2)
    assert run((1,), (0,)) == (False, 1)    # a fault of ours: not hidden, not tried again
