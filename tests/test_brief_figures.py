"""Synthetic checks for the presentation, independent of clinical data."""
from unittest.mock import Mock

import pytest

from scripts import brief_figures as chart


def test_matrix_normalizes_actual_class():
    canvas = Mock()
    chart.matrix(canvas, 0, 0, "Synthetic", dict(tn=6, fp=2, fn=1, tp=9))
    labels = [call.args[2] for call in canvas.text.call_args_list]
    assert labels[0].endswith("n = 18")
    assert [v for v in labels if v.endswith("%")] == ["75.0%", "25.0%", "10.0%", "90.0%"]
    assert [v for v in labels if v.isdigit()] == ["6", "2", "1", "9"]


@pytest.mark.parametrize("fp", [0, -1])
def test_matrix_rejects_invalid_row(fp):
    with pytest.raises(ValueError, match="undefined row"):
        chart.matrix(Mock(), 0, 0, "Empty", dict(tn=0, fp=fp, fn=1, tp=2))


def test_render_fails_on_occlusion(tmp_path, monkeypatch):
    monkeypatch.setattr(chart, "OUT", tmp_path)
    plate = chart.Plate(1, "A", "Example", "Synthetic")
    try:
        for word in ("first", "second"):
            plate.text(290, 400, word)
        with pytest.raises(ValueError, match="overlap"):
            plate.save("collision")
        assert not list(tmp_path.iterdir())
    finally:
        chart.plt.close(plate.f)
