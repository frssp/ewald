"""What the PyInstaller specs (packaging/windows/ewald.spec, packaging/macos/ewald.spec) leave
out of the standalone apps to keep them small.

VTK_UNUSED: VTK modules that neither ewald nor pyvista import (the full test suite imports 36 of
VTK's ~150 modules; see docs/developer/windows-release.md, "Size"): VTK-m/Viskores accelerators
(about 90 MB of libraries), readers for CFD, geoscience and engineering formats, VR/WebXR and
testing. pyvista loads its readers by name only when asked, so they cost nothing else; a notebook
that needs one of them runs in the online install or a pip install instead.

QT_UNUSED, drop_unused_qt: Qt Quick, QML and other Qt pieces nothing loads. ON_DEMAND: packages the
apps install when asked instead of bundling them (ffmpeg for movies, like GPU compute, D80).
"""
import re

VTK_UNUSED = [f"vtkmodules.{m}" for m in (
    "vtkAcceleratorsVTKmCore", "vtkAcceleratorsVTKmDataModel", "vtkAcceleratorsVTKmFilters",
    "vtkGeovisCore", "vtkIOAMR", "vtkIOAvmesh", "vtkIOCGNSReader", "vtkIOCONVERGECFD", "vtkIOCesium3DTiles",
    "vtkIOCityGML", "vtkIOERF", "vtkIOEngys", "vtkIOExodus", "vtkIOFDS", "vtkIOFLUENTCFF", "vtkIOGeoJSON",
    "vtkIOH5Rage", "vtkIOH5part", "vtkIOIOSS", "vtkIOLANLX3D", "vtkIOLSDyna", "vtkIOMINC", "vtkIOMotionFX",
    "vtkIOOMF", "vtkIOOggTheora", "vtkIOPIO", "vtkIOParallelExodus", "vtkIOParallelLSDyna", "vtkIOSQL",
    "vtkIOSegY", "vtkIOTRUCHAS", "vtkIOVPIC", "vtkIOVeraOut", "vtkIOVideo", "vtkIOXdmf2",
    "vtkRenderingVR", "vtkRenderingVRModels", "vtkRenderingWebXR", "vtkRenderingVolumeAMR",
    "vtkTestingRendering", "vtkTestingSerialization", "vtkWebCore", "vtkWebGLExporter",
)]

# Qt pieces nothing in EWALD loads (it uses QtCore/Gui/Widgets/Svg/OpenGL, the
# GUI imports no Qt Quick or QML): PyInstaller's Qt hooks still bring them on Windows through
# plugins of every Qt application (the virtual keyboard input context and the Lottie vector
# image format link Qt Quick, which links QML), about 20 MB there. Qt's own translations (.qm)
# are unused too: EWALD installs no QTranslator. The specs drop them with drop_unused_qt.
QT_UNUSED = [f"PySide6.{m}" for m in (
    "QtQml", "QtQuick", "QtQuickWidgets", "QtQuickControls2", "QtQuickTest", "QtQuick3D",
    "QtVirtualKeyboard", "QtPdf", "QtPdfWidgets", "QtDataVisualization", "QtGraphs",
)]
_QT_UNUSED_DIRS = {"qml", "qmltooling", "vectorimageformats", "translations"}
_QT_UNUSED_NAME = re.compile(
    r"^(lib)?(qt6?(quick|qml|virtualkeyboard|lottie|pdf|datavisualization|graphs)|pyside6qml|qpdf)",
    re.IGNORECASE)


def unused_qt_file(dest: str) -> bool:
    """Whether a file the build would put at ``dest`` (relative to the app's _internal folder,
    either separator) is one of the unused Qt pieces above. Only files under PySide6/ count."""
    parts = [p for p in re.split(r"[\\/]", dest) if p]
    if not parts or parts[0].lower() != "pyside6":
        return False
    return any(p.lower() in _QT_UNUSED_DIRS or _QT_UNUSED_NAME.match(p) for p in parts[1:])


def drop_unused_qt(toc):
    """``toc`` (Analysis.binaries or .datas: (dest, source, kind) entries) without unused Qt files."""
    return [entry for entry in toc if not unused_qt_file(entry[0])]


# Distributions the apps install on demand instead of bundling (Preferences › Compute › Optional
# components › Install, or ewald.exe movie --install): their metadata stays out too, or pip
# would think they are installed. imageio-ffmpeg is an 84 MB ffmpeg.exe used only for
# MP4/AVI/MOV export; GIF and PNG sequences need nothing.
ON_DEMAND = {"imageio-ffmpeg": "imageio_ffmpeg"}
