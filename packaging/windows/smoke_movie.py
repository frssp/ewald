"""Smoke test for movie export's ffmpeg installed into the frozen app: ``ewald run smoke_movie.py before``,
then ``ewald.exe movie --install`` (what Export movie › Install ffmpeg and Preferences › Compute ›
Optional components › Install run), then ``ewald run smoke_movie.py after``.

``before``: the app bundles no ffmpeg (imageio-ffmpeg is installed on demand, not bundled) and an
.mp4 export says how to install it. ``after``: imageio-ffmpeg comes from the add-on folder and
writes a short .mp4.
"""
import os
import sys
import tempfile

import numpy as np

from ewald import movie
from ewald import plugin_catalog as pc

stage = sys.argv[1] if len(sys.argv) > 1 else "after"
out = os.path.join(tempfile.mkdtemp(), "smoke.mp4")
if stage == "before":
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        print("no bundled imageio_ffmpeg: ok")
    else:
        raise SystemExit("imageio_ffmpeg is bundled; it should be installed on demand")
    if movie.ffmpeg_executable() is None:   # the runner may have an ffmpeg on PATH
        try:
            movie.MovieWriter(out)
        except RuntimeError as exc:
            assert "movie --install" in str(exc), exc
            print("explains:", exc)
else:
    import imageio_ffmpeg

    where = os.path.normcase(os.path.abspath(imageio_ffmpeg.__file__))
    print("imageio_ffmpeg", imageio_ffmpeg.__version__, "from", where)
    assert where.startswith(os.path.normcase(str(pc.addons_prefix()))), "not from the add-on folder"
    with movie.MovieWriter(out, fps=5) as w:
        for i in range(10):
            w.append(np.full((64, 64, 3), 25 * i, np.uint8))
    assert os.path.getsize(out) > 100, "empty movie"
    print("wrote", out, os.path.getsize(out), "bytes")
print("MOVIE SMOKE OK")
