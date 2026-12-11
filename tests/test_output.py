"""Publication output without OpenGL: overlays, vector figures, movies, session files, CLI."""
import json
import os
import shutil

import numpy as np
import pytest

from ewald import DataCollection, Pipeline, PythonModifier, StaticSource
from ewald.data import Cell
from ewald.modifiers import ColorCoding, PythonScript, Replicate, SelectType

CAMERA = {"position": (30.0, 30.0, 30.0), "focal_point": (7.2, 7.2, 7.2), "up": (0.0, 0.0, 1.0),
          "parallel_projection": True, "parallel_scale": 12.0, "view_angle": 30.0}


@pytest.fixture
def moving():
    frames = [DataCollection(np.array([[2.0 + 6 * s, 5.0, 5.0], [5.0, 2.0 + 6 * s, 5.0]]), np.array(["Cu", "O"]),
                             Cell(np.diag([10.0] * 3))) for s in np.linspace(0, 1, 5)]
    for k, d in enumerate(frames):
        d.attributes["Timestep"] = 100 * k
    return Pipeline(StaticSource(frames))


def test_format_label():
    from ewald.overlays import format_label

    d = DataCollection(np.zeros((1, 3)), ["Cu"])
    d.attributes.update(Timestep=500, Temperature=301.5)
    assert format_label("f=[Frame] ts=[Timestep] t=[Time] ps T=[Temperature] K", 5, d, 0.2) == \
        "f=5 ts=500 t=1 ps T=301.5 K"
    assert format_label("", 1, d) == "" and format_label(None, 1) == ""


def test_scale_bar_length_and_pixels():
    from ewald.overlays import nice_length, overlay_layout, pixels_per_angstrom

    assert [nice_length(x) for x in (0.7, 3.2, 7.9, 12, 49)] == [0.5, 2.0, 5.0, 10.0, 20.0]
    assert pixels_per_angstrom(CAMERA, (400, 240)) == pytest.approx(10.0)  # 240 px / 24 A
    lay = overlay_layout(None, (400, 240), scale_bar=True, camera=CAMERA)
    sb = lay["scale_bar"]
    assert sb["length"] == 5.0 and sb["x1"] - sb["x0"] == pytest.approx(50.0) and sb["label"] == "5 Å"
    assert overlay_layout(None, (400, 240), scale_bar=20, camera=CAMERA)["scale_bar"]["label"] == "2 nm"


def test_raytrace_overlays_drawn(tmp_path, cu_fcc):
    from ewald.render import render

    plain = render(cu_fcc, None, size=(160, 120), renderer="raytrace", samples=1, ao_samples=0, camera=CAMERA)
    marked = render(cu_fcc, tmp_path / "rt.png", size=(160, 120), renderer="raytrace", samples=1, ao_samples=0,
                    camera=CAMERA, type_legend=True, scale_bar=True, dpi=300)
    assert plain.shape == marked.shape == (120, 160, 3)
    # swatch top-left, bar bottom-left; the rest of the image is unchanged
    assert np.abs(marked[:20, :30].astype(int) - plain[:20, :30]).sum() > 0
    assert (marked[108:114, 8:40].sum(-1) < 100).any()
    from PIL import Image

    assert round(Image.open(tmp_path / "rt.png").info["dpi"][0]) == 300


@pytest.mark.parametrize("ext", ["svg", "pdf", "eps"])
def test_vector_formats(tmp_path, cu_fcc, ext):
    from ewald.render import render

    pipe = Pipeline(StaticSource(cu_fcc), [ColorCoding("Position.Z")])
    out = tmp_path / f"fig.{ext}"
    img = render(pipe.compute(0), out, size=(320, 240), renderer="vector", camera=CAMERA, bonds=2.8,
                 text="Cu fcc", type_legend=True, scale_bar=True)
    head = out.read_bytes()[:200]
    assert {"svg": b"<svg", "pdf": b"%PDF", "eps": b"%!PS"}[ext] in head
    assert img.shape == (240, 320, 3) and img.std() > 5
    if ext == "svg":
        svg = out.read_text()
        assert "Cu fcc" in svg or "Cu" in svg  # text stays text
        assert "<image" not in svg             # no embedded raster


def test_vector_cost_estimates_size(tmp_path, cu_fcc):
    """The per-shape costs predict the SVG/PDF size (they were measured on fcc Cu with bonds)."""
    from ewald import scene as ir
    from ewald.render import render
    from ewald.vector import vector_cost

    est = vector_cost(ir.build(cu_fcc, bonds=2.8), "fig.svg")
    assert est["atoms"] == 256 and est["sticks"] >= 256 * 12 and est["faces"] == 0 and not est["large"]
    assert est["shapes"] == est["atoms"] + est["sticks"] and est["format"] == "svg"
    for ext in ("svg", "pdf"):
        out = tmp_path / f"fig.{ext}"
        render(cu_fcc, out, size=(320, 240), renderer="vector", camera=CAMERA, bonds=2.8)
        guess = vector_cost(ir.build(cu_fcc, bonds=2.8), out)["bytes"]
        assert 0.7 < guess / out.stat().st_size < 1.3
    assert vector_cost(ir.build(cu_fcc), None)["bytes"] is None  # no file: time only
    assert vector_cost(ir.build(cu_fcc), "fig.PDF")["format"] == "pdf"  # any case


def test_large_vector_warns_ignores_or_raises(tmp_path, cu_fcc, monkeypatch):
    import warnings

    from ewald import vector
    from ewald.render import render

    def draw(name, **kw):
        return render(cu_fcc, tmp_path / name, size=(80, 60), renderer="vector", camera=CAMERA, **kw)

    with warnings.catch_warnings():
        warnings.simplefilter("error", vector.LargeVectorWarning)
        draw("small.svg")                     # 256 atoms: well below the limits
    monkeypatch.setattr(vector, "LARGE_VECTOR_BYTES", 1e5)
    with pytest.warns(vector.LargeVectorWarning, match=r"256 atoms.*MB SVG.*large_vector='ignore'") as rec:
        draw("big.svg")
    assert rec[0].filename == __file__        # points at the caller's line, not into ewald
    assert (tmp_path / "big.svg").exists()    # a warning never stops a script
    with warnings.catch_warnings():
        warnings.simplefilter("error", vector.LargeVectorWarning)
        draw("quiet.svg", large_vector="ignore")
    with pytest.raises(vector.LargeVectorError) as err:
        draw("stopped.svg", large_vector="raise")
    assert err.value.estimate["atoms"] == 256 and not (tmp_path / "stopped.svg").exists()
    monkeypatch.setattr(vector, "LARGE_VECTOR_SECONDS", 1e-3)
    with pytest.warns(vector.LargeVectorWarning, match="about 1 s"):
        render(cu_fcc, None, size=(80, 60), renderer="vector", camera=CAMERA)  # an array: time only
    with pytest.raises(ValueError, match="large_vector"):
        draw("x.svg", large_vector="no")


def test_vector_paints_near_atoms_last():
    from ewald.render import render

    d = DataCollection(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]]), ["Cu", "O"])  # O nearer to a +z camera
    cam = {"position": (0, 0, 20), "focal_point": (0, 0, 0), "up": (0, 1, 0), "parallel_projection": True,
           "parallel_scale": 3.0}
    img = render(d, None, size=(60, 60), renderer="vector", camera=cam, show_cell=False, shading="flat")
    center = img[30, 30].astype(int)
    assert center[0] > 200 and center[1] < 100  # red O in front of the copper atom


def test_raster_renderer_to_pdf(tmp_path, cu_fcc):
    from ewald.render import render

    out = tmp_path / "rt.pdf"
    render(cu_fcc, out, size=(80, 60), renderer="raytrace", samples=1, ao_samples=0, camera=CAMERA)
    assert out.read_bytes().startswith(b"%PDF")


def test_unknown_renderer(cu_fcc):
    from ewald.render import render

    with pytest.raises(ValueError, match="vector"):
        render(cu_fcc, None, renderer="ospray", camera=CAMERA)


def test_gif_and_png_sequence(tmp_path, moving):
    from PIL import Image

    from ewald.render import render_animation

    seen = []
    n = render_animation(moving, tmp_path / "m.gif", fps=5, size=(81, 61), renderer="vector", camera=CAMERA,
                         text="frame [Frame]", progress=lambda i, n: seen.append(i))
    assert n == 5 and seen == [1, 2, 3, 4, 5]
    gif = Image.open(tmp_path / "m.gif")
    assert gif.n_frames == 5 and gif.size == (81, 61)
    os.makedirs(tmp_path / "seq")
    n = render_animation(moving, tmp_path / "seq" / "f.png", frames=[0, 2, 4], size=(40, 30), renderer="vector", camera=CAMERA,
                         transparent_background=True)
    files = sorted(os.listdir(tmp_path / "seq"))
    assert n == 3 and files == ["f_0000.png", "f_0001.png", "f_0002.png"]
    assert Image.open(tmp_path / "seq" / files[0]).mode == "RGBA"
    stop = render_animation(moving, tmp_path / "s.gif", size=(40, 30), renderer="vector", camera=CAMERA,
                            progress=lambda i, n: i < 2)
    assert stop == 2


@pytest.mark.parametrize("ext", ["mp4", "avi"])
def test_video_formats(tmp_path, moving, ext):
    from ewald.movie import ffmpeg_executable
    from ewald.render import render_animation

    if ffmpeg_executable() is None:
        pytest.skip("no ffmpeg")
    out = tmp_path / f"m.{ext}"
    assert render_animation(moving, out, fps=5, size=(81, 61), renderer="vector", camera=CAMERA) == 5
    assert out.stat().st_size > 1000


def test_movie_reports_ffmpeg_own_error_and_hides_its_console(tmp_path, monkeypatch):
    """An ffmpeg that stops mid-movie shows what ffmpeg said, not a broken pipe; on Windows it
    starts without a console window flashing up."""
    import subprocess
    import sys

    import numpy as np

    from ewald import movie

    fake = tmp_path / "fake_ffmpeg.py"
    fake.write_text("import sys\nsys.stdin.buffer.read(10)\nsys.stderr.write('No space left on device')\n"
                    "sys.exit(1)\n", encoding="utf-8")
    monkeypatch.setattr(movie, "ffmpeg_executable", lambda: sys.executable)
    seen = {}
    real = subprocess.Popen

    def popen(cmd, **kw):
        seen.update(kw)
        kw["creationflags"] = 0   # flags only Windows takes; here the fake runs as is
        return real([sys.executable, str(fake)], **kw)

    monkeypatch.setattr(movie.subprocess, "Popen", popen)
    monkeypatch.setattr(movie.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    frame = np.zeros((480, 640, 3), np.uint8)
    with pytest.raises(RuntimeError, match="No space left on device"):
        with movie.MovieWriter(tmp_path / "m.mp4") as w:
            for _ in range(200):
                w.append(frame)
    assert seen["creationflags"] == 0x08000000


def test_movie_without_ffmpeg_explains(tmp_path, moving, monkeypatch):
    from ewald import movie

    monkeypatch.setattr(movie, "ffmpeg_executable", lambda: None)
    with pytest.raises(RuntimeError, match="pip install imageio-ffmpeg"):
        movie.MovieWriter(tmp_path / "m.mp4")
    with pytest.raises(ValueError, match="unsupported"):
        movie.MovieWriter(tmp_path / "m.xyz")
    monkeypatch.setattr("sys.frozen", True, raising=False)   # the standalone app installs it on demand
    with pytest.raises(RuntimeError, match="Optional components.*ewald.exe movie --install"):
        movie.MovieWriter(tmp_path / "m.mp4")


def test_movie_install_cli(monkeypatch, capsys):
    """``ewald movie --install`` pip-installs imageio-ffmpeg where this EWALD finds it (the add-on
    folder in the standalone app); ``ewald movie`` without files says what it needs."""
    from ewald import __main__ as cli
    from ewald import plugin_catalog

    ran = []
    monkeypatch.setattr("subprocess.run", lambda cmd, env=None: ran.append(cmd) or type("P", (), {"returncode": 0})())
    monkeypatch.setattr(plugin_catalog, "pip_command", lambda verb, reqs: ["pip", verb, *reqs])
    assert not cli.main(["movie", "--install"])
    assert ran == [["pip", "install", "imageio-ffmpeg"]] and "Installed" in capsys.readouterr().out
    assert cli.main(["movie"]) == 2 and "INPUT and OUTPUT" in capsys.readouterr().err


def _tag(frame, data, *, value=1):
    data["Tag"] = np.full(data.count, value)


def test_session_roundtrip_static_and_code(tmp_path, cu_fcc):
    from ewald.session import load_session, save_session

    cu_fcc.attributes["Note"] = "bulk"
    pipe = Pipeline(StaticSource(cu_fcc), [Replicate((2, 1, 1)), SelectType({"Cu"}),
                                           ColorCoding("Position.Z", cmap="plasma", start=0.0, end=5.0),
                                           PythonScript(), PythonModifier(_tag, value=7)])
    pipe.modifiers[1].enabled = False
    style = {"radius_scale": 0.5, "type_colors": {"Cu": "#c8794a"}, "bonds_enabled": True,
             "bond_pairs": [["Cu", "Cu", 0.0, 2.8]], "preset": "Ball & stick"}
    path = save_session(tmp_path / "a.ewald", pipe, frame=0, camera=CAMERA, style=style,
                        render={"renderer": "vector", "size": (200, 150), "scale_bar": True})
    doc = json.loads(open(path).read())
    assert doc["ewald_session"] == 1 and [m["type"] for m in doc["modifiers"]][:3] == \
        ["Replicate", "SelectType", "ColorCoding"]

    with pytest.warns(UserWarning, match="not run"):
        safe = load_session(path)
    names = [(type(m).__name__, m.enabled) for m in safe.pipeline.modifiers]
    assert names == [("Replicate", True), ("SelectType", False), ("ColorCoding", True), ("PythonScript", False),
                     ("PythonScript", False)]
    assert len(safe.warnings) == 2
    assert safe.pipeline.modifiers[0].n == (2, 1, 1) and list(safe.pipeline.modifiers[1].types) == ["Cu"]
    assert safe.camera["position"] == CAMERA["position"]
    out = safe.pipeline.compute(0)
    assert out.count == 2 * cu_fcc.count and out.attributes["Note"] == "bulk"
    np.testing.assert_allclose(out.positions[: cu_fcc.count], cu_fcc.positions)

    trusted = load_session(path, allow_code=True)
    data = trusted.pipeline.compute(0)
    assert (data["Tag"] == 7).all() and "Upper" in data  # console function and script both ran
    kw = trusted.render_kwargs()
    assert kw["renderer"] == "vector" and kw["size"] == (200, 150) and kw["radius_scale"] == 0.5
    assert kw["bond_pairs"] == [("Cu", "Cu", 0.0, 2.8)] and kw["type_colors"] == {"Cu": "#c8794a"}
    from ewald.render import render

    img = render(data, None, camera=trusted.camera, **kw)
    assert img.shape == (150, 200, 3)


def test_session_file_source_moves_with_folder(tmp_path, vasp_dir):
    from ewald import import_file
    from ewald.session import load_session, save_session

    src = next(p for p in sorted(vasp_dir.iterdir()) if "XDATCAR" in p.name)
    work = tmp_path / "project"
    work.mkdir()
    shutil.copy(src, work / "XDATCAR")
    pipe = import_file(str(work / "XDATCAR"))
    save_session(work / "s.ewald", pipe)
    moved = tmp_path / "moved"
    shutil.move(str(work), str(moved))
    s = load_session(moved / "s.ewald")
    assert s.pipeline.num_frames == pipe.num_frames
    assert os.path.dirname(s.pipeline.source.path) == str(moved)


def test_session_rejects_unknown_and_unsaveable(tmp_path, cu_fcc):
    from ewald.session import load_session, save_session

    pipe = Pipeline(StaticSource(cu_fcc), [lambda frame, data: None])
    with pytest.raises(TypeError, match="PythonScript"):
        save_session(tmp_path / "x.ewald", pipe)  # a lambda has no retrievable source
    path = tmp_path / "y.ewald"
    save_session(path, Pipeline(StaticSource(cu_fcc), [Replicate()]))
    doc = json.loads(path.read_text())
    doc["modifiers"].append({"type": "Nope", "module": "not_a_module", "parameters": {}})
    path.write_text(json.dumps(doc))
    with pytest.warns(UserWarning, match="not available"):
        s = load_session(path)
    assert [m.name for m in s.pipeline.modifiers] == ["Replicate"]


def test_cli_render_and_movie_from_session(tmp_path, moving, capsys):
    from ewald.__main__ import main
    from ewald.session import save_session

    sess = save_session(tmp_path / "m.ewald", moving, camera=CAMERA,
                        render={"renderer_name": "vector", "size": (64, 48), "text_template": "f[Frame]"})
    main(["render", str(sess), str(tmp_path / "f.svg"), "--frame", "2", "--type-legend", "--scale-bar"])
    assert "f2" in (tmp_path / "f.svg").read_text()
    main(["movie", str(sess), str(tmp_path / "m.gif"), "--every", "2"])
    assert "(3 frames)" in capsys.readouterr().out


def test_quality_presets(cu_fcc):
    from ewald.render import QUALITY_PRESETS, quality_settings, render

    assert quality_settings()["samples"] == QUALITY_PRESETS["publication"]["samples"]
    assert quality_settings("draft", samples=3)["samples"] == 3            # explicit wins
    assert quality_settings("Standard")["ao_samples"] == QUALITY_PRESETS["standard"]["ao_samples"]
    with pytest.raises(ValueError, match="publication"):
        quality_settings("ultra")
    img = render(cu_fcc, None, size=(160, 120), renderer="raytrace", camera=CAMERA, quality="draft")
    assert img.shape == (60, 80, 3)                                         # draft renders at half size
    img = render(cu_fcc, None, size=(160, 120), renderer="vector", camera=CAMERA, quality="draft", scale=1.0)
    assert img.shape == (120, 160, 3)


def test_session_quality_preset_wins_over_stored_fields(moving):
    from ewald.session import Session

    s = Session(pipeline=moving, render={"quality": "Draft", "samples": 16, "shadows": True})
    kw = s.render_kwargs()
    assert kw["quality"] == "draft" and "samples" not in kw and "shadows" not in kw
    s = Session(pipeline=moving, render={"quality": "Custom", "samples": 3})
    assert s.render_kwargs() == {"samples": 3}


def test_vector_draws_bonds_and_polyhedra(tmp_path):
    from ase.spacegroup import crystal

    from ewald.modifiers import CoordinationPolyhedra, CreateBonds
    from ewald.render import render

    a = crystal(["Sr", "Ti", "O"], [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221,
                cellpar=[3.905] * 3 + [90] * 3)
    pipe = Pipeline(StaticSource(DataCollection.from_ase(a)), [CreateBonds(cutoff=2.0)])
    cam = {"position": (1.95, -30, 1.95), "focal_point": (1.95, 1.95, 1.95), "up": (0, 0, 1),
           "parallel_projection": True, "parallel_scale": 3.5}
    bonds_only = render(pipe.compute(0), None, size=(120, 120), renderer="vector", camera=cam, radius_scale=0.3,
                        show_cell=False)
    pipe.modifiers.append(CoordinationPolyhedra(center_types=["Ti"], transparency=0.0))
    out = tmp_path / "poly.svg"
    with_poly = render(pipe.compute(0), out, size=(120, 120), renderer="vector", camera=cam, radius_scale=0.3,
                       show_cell=False)
    red = (bonds_only[..., 0] > 200) & (bonds_only[..., 1] < 80)
    assert red.sum() > 50                                   # O atoms and their red half-bonds (data.bonds)
    def gray(img):
        return ((np.ptp(img.astype(int), axis=-1) < 20) & (img.astype(int).sum(-1) < 600)).sum()

    assert gray(with_poly) > gray(bonds_only) + 1000         # the opaque gray octahedron covers the middle
    assert out.read_text().count("<path") > 20


def test_session_keeps_bond_modifiers(tmp_path, cu_fcc):
    from ewald.modifiers import CoordinationPolyhedra, CreateBonds, EditBonds
    from ewald.session import load_session, save_session

    pipe = Pipeline(StaticSource(cu_fcc), [CreateBonds(mode="pairwise", pairs=[("Cu", "Cu", 0.0, 2.7)]),
                                           EditBonds(add=[(0, 5)], remove=[(0, 1)]),
                                           CoordinationPolyhedra(center_types=["Cu"], transparency=0.4)])
    s = load_session(save_session(tmp_path / "b.ewald", pipe))
    assert [repr(m) for m in s.pipeline.modifiers] == [repr(m) for m in pipe.modifiers]
    assert s.pipeline.compute(0).bonds.count == pipe.compute(0).bonds.count


def test_type_legend_is_bold_names_on_a_quiet_panel():
    """The type legend (D-entry "type legend"): no swatches, each name in its element color on a
    panel close to the background; a color that would not read on it (white H on white, grey on
    grey) is moved toward black or white until it does (3:1)."""
    from ewald.data import DataCollection
    from ewald.overlays import TYPE_LEGEND_CONTRAST, contrast, overlay_layout, readable, type_legend_rgba, \
        type_legend_style

    import ase

    atoms = ase.Atoms("H2O", positions=[[0, 0, 0], [0, 0, 1], [0, 1, 0]], cell=[3, 3, 3], pbc=True)
    data = DataCollection.from_ase(atoms)
    for bg in ("white", "#14161A"):
        style = type_legend_style(bg)
        lay = overlay_layout(data, (400, 300), legend=False, type_legend=True, background=bg)
        box, rows = lay["types_box"], lay["types"]
        assert [r["name"] for r in rows] == ["H", "O"]
        assert box["fill"] == style["fill"] and all(box["y"] <= r["y"] < box["y"] + box["h"] for r in rows)
        assert all(contrast(r["text_rgb"], box["fill"]) >= TYPE_LEGEND_CONTRAST - 1e-6 for r in rows)
        assert contrast(style["fill"], (1, 1, 1) if bg == "white" else (0.078, 0.086, 0.102)) < 1.2   # quiet
    assert readable((1.0, 0.05, 0.05), (1, 1, 1)) == (1.0, 0.05, 0.05)        # red O reads as it is
    h = readable((1.0, 1.0, 1.0), (0.97, 0.97, 0.97))
    assert max(h) < 0.7 and contrast(h, (0.97, 0.97, 0.97)) >= 3                # white H turns grey
    img = type_legend_rgba(data, 12, "white")
    assert img.shape[2] == 4 and img[0, 0, 3] < 255 and img[img.shape[0] // 2, 3, 3] == 255   # rounded corner
    assert type_legend_rgba(DataCollection(), 12, "white") is None


def test_type_legend_leaves_out_types_whose_atoms_are_all_hidden(tmp_path):
    """hide/isolate (Transparency 1) or view transparency 1 on a type takes the type out of the
    legend in every renderer; a faded type stays, with its own color."""
    from ewald.data import DataCollection
    from ewald.overlays import overlay_layout, type_entries
    from ewald.paint import fade, isolate

    import ase

    atoms = ase.Atoms("SrTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                      cell=[3.9] * 3, pbc=True)
    data = DataCollection.from_ase(atoms)
    colors = dict(type_entries(data))
    isolate(data, np.asarray(data.types) != "Sr")
    names = lambda **kw: [r["name"] for r in overlay_layout(data, (400, 300), legend=False,   # noqa: E731
                                                            type_legend=True, **kw)["types"]]
    assert names() == ["Ti", "O"]
    assert all(np.allclose(colors[n], c) for n, c in type_entries(data))   # colors keep their type's index
    assert names(type_transparency={"O": 1.0}) == ["Ti"]
    fade(data, np.asarray(data.types) == "Ti", 0.6)
    assert names(type_transparency={"O": 0.5}) == ["Ti", "O"]
    data["Transparency"] = np.ones(data.count)
    assert "types" not in overlay_layout(data, (400, 300), legend=False, type_legend=True)
