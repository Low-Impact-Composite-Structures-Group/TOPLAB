import shutil
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import pytest

from toplab.orchestration.run_analysis import _run_aft_packaging
from toplab.packaging import aft_placement


@pytest.fixture
def packaging_case(monkeypatch, tmp_path):
    dims = aft_placement.AftFuselageDimensions(
        2.16, 1.17, 0.328, 2.067, 1.8, 3.407, 0.05, 12, 9
    )
    result = aft_placement.place_tanks_in_aft([0.5], [0.5], dims)
    monkeypatch.setattr(
        aft_placement, "maximize_packaging_compaction", lambda **kwargs: result
    )

    image = SimpleNamespace(
        write_image=lambda *args, **kwargs: None,
        write_html=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(aft_placement, "plot_aft_placement", lambda result: image)

    geometry = SimpleNamespace(radius=0.5, cylindrical_section_length=1.0)
    tank_system = SimpleNamespace(
        _get_tank_properties=lambda *args: {"outer_diameter": 1.0}
    )
    orchestrator = SimpleNamespace(tank_geometries=[geometry], tank_system=tank_system)
    cfg = {
        "aft_fuselage_dimensions": {
            "d1": 2.16, "d2": 1.17, "d3": 0.328,
            "l1": 2.067, "l2": 1.8, "l3": 3.407,
            "epsilon": 0.05, "psi_1": 12, "psi_2": 9,
        },
        "generate_3d_plot": True,
    }

    def run():
        return _run_aft_packaging(orchestrator, cfg, None, tmp_path / "config.yaml")

    return run, tmp_path / "output" / "plots" / "aft_placement_3d.pgf"


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is not installed")
def test_packaging_exports_pgf_with_scoped_latex_settings(packaging_case, capsys):
    run, path = packaging_case
    with matplotlib.rc_context({
        "font.family": "DejaVu Sans",
        "pgf.texsystem": "xelatex",
        "pgf.rcfonts": True,
    }):
        before_figures = set(plt.get_fignums())
        result = run()
        assert matplotlib.rcParams["pgf.texsystem"] == "xelatex"
        assert matplotlib.rcParams["pgf.rcfonts"] is True
        assert set(plt.get_fignums()) == before_figures

    assert result["feasible"]
    assert r"\end{pgfpicture}" in path.read_text(encoding="utf-8")
    assert "WARNING: 3-D PGF generation failed" not in capsys.readouterr().out


def test_packaging_restores_settings_and_closes_figure_on_pgf_failure(
    packaging_case, monkeypatch, capsys
):
    run, _ = packaging_case
    fig = plt.figure()

    def fail_save(*args, **kwargs):
        assert matplotlib.rcParams["pgf.texsystem"] == "pdflatex"
        assert matplotlib.rcParams["pgf.rcfonts"] is False
        raise RuntimeError("test export failure")

    monkeypatch.setattr(fig, "savefig", fail_save)
    monkeypatch.setattr(aft_placement, "plot_aft_placement_static", lambda *args: fig)
    with matplotlib.rc_context({"pgf.texsystem": "xelatex", "pgf.rcfonts": True}):
        run()
        assert matplotlib.rcParams["pgf.texsystem"] == "xelatex"
        assert matplotlib.rcParams["pgf.rcfonts"] is True

    assert not plt.fignum_exists(fig.number)
    assert "WARNING: 3-D PGF generation failed: test export failure" in capsys.readouterr().out
