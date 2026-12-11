"""The standalone apps' build files: what they leave out, and the one Windows build (D80)."""
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("bundle_excludes", ROOT / "packaging" / "bundle_excludes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _excludes():
    return _module().VTK_UNUSED


def test_left_out_vtk_modules_are_not_imported():
    """No VTK module the apps leave out is imported by ewald's renderers, the GUI or pyvista."""
    if importlib.util.find_spec("vtkmodules") is None:
        return
    code = ("import sys, pyvista, ewald.render, ewald.raytrace, ewald.display\n"
            "import importlib.util\n"
            "if importlib.util.find_spec('pyvistaqt'): import pyvistaqt\n"
            "print('\\n'.join(m for m in sys.modules if m.startswith('vtkmodules.')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", check=True).stdout
    loaded = set(out.split())
    assert loaded and not loaded & set(_excludes())
    for name in _excludes():
        assert name.startswith("vtkmodules.vtk")


def test_one_windows_build_and_gpu_from_the_app():
    flow = (ROOT / ".github" / "workflows" / "windows-release.yml").read_text(encoding="utf-8")
    spec = (ROOT / "packaging" / "windows" / "ewald.spec").read_text(encoding="utf-8")
    assert "matrix" not in flow and "EWALD_VARIANT" not in flow and "EWALD_VARIANT" not in spec
    assert "ewald.exe gpu --install" in flow and "smoke_gpu.py" in flow
    assert '"cupy"' in spec and "VTK_UNUSED" in spec and "stdlib_module_names" in spec
    # ffmpeg is installed from the app too, not bundled
    assert "movie" not in flow.split("pip install")[2].split("\n")[0]
    assert "movie --install" in flow and "smoke_movie.py" in flow and "MOVIE SMOKE OK" in flow
    assert "ON_DEMAND" in spec and "drop_unused_qt(a.binaries)" in spec and "drop_unused_qt(a.datas)" in spec
    iss = (ROOT / "packaging" / "windows" / "ewald.iss").read_text(encoding="utf-8")
    assert "Variant" not in iss and "win64-setup" in iss


def test_unused_qt_files_are_dropped_on_every_platform():
    """Qt Quick/QML, the virtual keyboard, Lottie and PDF plugins and Qt's translations leave the
    app; Qt's core, widgets, SVG, OpenGL and platform plugins stay; nothing outside PySide6/ is
    touched. Windows, Linux and macOS paths alike."""
    mod = _module()
    dropped = [
        r"PySide6\Qt6Quick.dll", r"PySide6\Qt6Qml.dll", r"PySide6\Qt6QmlModels.dll", r"PySide6\Qt6QmlMeta.dll",
        r"PySide6\Qt6QmlWorkerScript.dll", r"PySide6\Qt6VirtualKeyboard.dll", r"PySide6\Qt6Pdf.dll",
        r"PySide6\Qt6DataVisualization.dll", r"PySide6\QtDataVisualization.pyd", r"PySide6\pyside6qml.abi3.dll",
        r"PySide6\plugins\platforminputcontexts\qtvirtualkeyboardplugin.dll",
        r"PySide6\plugins\vectorimageformats\qlottievectorimage.dll", r"PySide6\plugins\imageformats\qpdf.dll",
        r"PySide6\plugins\qmltooling\qmldbg_tcp.dll", r"PySide6\qml\QtQuick\qtquick2plugin.dll",
        r"PySide6\translations\qtbase_ko.qm",
        "PySide6/Qt/lib/libQt6Quick.so.6", "PySide6/Qt/lib/libQt6Qml.so.6", "PySide6/Qt/translations/qt_de.qm",
        "PySide6/Qt/lib/QtQuick.framework/Versions/A/QtQuick",
    ]
    kept = [
        r"PySide6\Qt6Core.dll", r"PySide6\Qt6Gui.dll", r"PySide6\Qt6Widgets.dll", r"PySide6\Qt6Svg.dll",
        r"PySide6\Qt6OpenGL.dll", r"PySide6\Qt6OpenGLWidgets.dll", r"PySide6\QtWidgets.pyd",
        r"PySide6\opengl32sw.dll", r"PySide6\plugins\platforms\qwindows.dll",
        r"PySide6\plugins\imageformats\qsvg.dll", r"PySide6\plugins\styles\qmodernwindowsstyle.dll",
        "PySide6/Qt/plugins/platforms/libqxcb.so", "PySide6/Qt/lib/QtCore.framework/Versions/A/QtCore",
        r"matplotlib\backends\backend_pdf.pyc", "qtconsole/qtconsoleapp.pyc", "pdfminer/pdfqml.pyc",
    ]
    assert all(mod.unused_qt_file(p) for p in dropped), [p for p in dropped if not mod.unused_qt_file(p)]
    assert not any(mod.unused_qt_file(p) for p in kept), [p for p in kept if mod.unused_qt_file(p)]
    toc = [(p, "src/" + p, "BINARY") for p in dropped + kept]
    assert [e[0] for e in mod.drop_unused_qt(toc)] == kept


def test_gui_loads_no_left_out_qt_module():
    """The main window module, the 3D view and the console import none of the Qt modules the apps
    leave out (QT_UNUSED), nor the packages they install on demand (ON_DEMAND)."""
    if importlib.util.find_spec("PySide6") is None or importlib.util.find_spec("pyvistaqt") is None:
        return
    mod = _module()
    code = ("import os, sys\nos.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')\n"
            "import ewald.gui.app, ewald.gui.console, ewald.movie, ewald.render, pyvistaqt\n"
            "print('\\n'.join(sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", check=True).stdout
    loaded = set(out.split())
    assert "PySide6.QtWidgets" in loaded
    assert not loaded & set(mod.QT_UNUSED)
    assert not loaded & set(mod.ON_DEMAND.values())
