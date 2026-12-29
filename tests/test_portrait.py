"""Exercise the optional sheet checker without a downloaded face model."""
from pathlib import Path
import runpy

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sheets = runpy.run_path(str(Path(__file__).parents[1] / "skills/ue5-portrait/scripts/sheets.py"))


def test_wide_sheet_splits_left_to_right(tmp_path):
    image = np.full((200, 400, 3), 255, dtype=np.uint8)
    for i in range(4):
        image[45:170, i * 100 + 30:i * 100 + 70] = 20 * i
    assert cv2.imwrite(str(tmp_path / "body.png"), image)
    views, _ = sheets["load"](tmp_path, "body", sheets["FIGURES"])
    assert [int(view[80, 50, 0]) for view in views] == [0, 20, 40, 60]


def test_incomplete_package_is_read_only(tmp_path, capsys):
    path = tmp_path / "portrait-front.png"
    path.write_bytes(b"broken")
    assert sheets["main"](tmp_path, None) == 1
    output = capsys.readouterr().out
    assert "portrait-front.png" in output and "5 to fix" in output
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"broken"


def test_blank_figures_report_failure(tmp_path, capsys):
    for view in sheets["FIGURES"]:
        assert cv2.imwrite(str(tmp_path / f"body-{view}.png"), np.zeros((100, 100, 3), np.uint8))
    assert sheets["main"](tmp_path, None) == 1
    assert "unmeasurable view" in capsys.readouterr().out
