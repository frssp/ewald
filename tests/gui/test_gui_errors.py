"""A failed cell (D117): the cause and the cell's line first, the traceback folded, a note where
a run stopped, and no empty plot for a show() that failed."""
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")
from PySide6 import QtWidgets  # noqa: E402

from ewald.notebook import Cell  # noqa: E402


def _window(app, pipe, sources):
    from ewald.gui.app import MainWindow

    w = MainWindow(pipe)
    w.resize(1400, 900)
    w.show()
    view = w.panel.view
    with view.session.edit("cells"):
        for k, source in enumerate(sources):
            view.notebook.insert(k, Cell(source))
    app.processEvents()
    return w, view


def test_error_output_shows_the_cause_and_folds_the_traceback(app, pipe):
    from ewald.gui.cell_outputs import ErrorOutput

    w, view = _window(app, pipe, ["import numpy as np\nnp.linalg.inv(np.zeros((2, 2)))"])
    cell = view.notebook.cells[0]
    view.run(cell)
    view.runner.wait()
    app.processEvents()
    box = view.widget_for(cell).findChild(ErrorOutput)
    assert box.cause.toPlainText() == "LinAlgError: Singular matrix"
    assert box.where.toPlainText().split() == ["line", "2", "np.linalg.inv(np.zeros((2,", "2)))"]
    assert box.trace.isHidden() and "Traceback (" in box.trace_button.text()
    height = view.widget_for(cell).height()
    box.trace_button.click()
    app.processEvents()
    assert box.trace.isVisible() and "_linalg.py" in box.trace.toPlainText()
    assert view.widget_for(cell).height() > height               # the card grows with it
    assert view.widget_for(cell).outputs.texts() == [box.trace]  # the rule scrolls it like other text
    box.copy()
    assert QtWidgets.QApplication.clipboard().text() == box.text() == str(cell.outputs[-1].data).rstrip("\n")
    asked = []
    w.panel.askAboutRequested.connect(asked.append)
    box.fix_button.click()
    assert asked and asked[0].startswith("Cell 1 failed:") and "np.linalg.inv" in asked[0]
    assert "LinAlgError: Singular matrix" in asked[0] and asked[0].rstrip().endswith("Fix it.")


def test_run_all_says_where_it_stopped_and_runs_from_there(app, pipe):
    w, view = _window(app, pipe, ["a = 1", "missing_name", "b = 2", "c = 3"])
    cells = view.notebook.cells[:4]
    view.run_all()
    view.runner.wait()
    app.processEvents()
    failed = view.widget_for(cells[1])
    left = sum(1 for c in view.notebook.cells[2:] if c.kind != "markdown")
    assert failed.stop_strip.isVisible()
    assert failed.stop_label.text() == f"Run stopped at cell 2. {left} cells below did not run."
    assert not view.widget_for(cells[0]).stop_strip.isVisible()
    cells[1].source = "missing_name = 0"
    failed.stop_button.click()                                   # Run from here
    view.runner.wait()
    app.processEvents()
    assert [c.state for c in cells] == ["ok"] * 4 and view.notebook.namespace["c"] == 3
    assert not view.widget_for(cells[1]).stop_strip.isVisible()


def test_failed_show_leaves_no_plot_card(app, pipe):
    from ewald.gui.cell_outputs import ErrorOutput

    w, view = _window(app, pipe, ["show(pipe, table='nope')"])
    cell = view.notebook.cells[0]
    assert cell.is_view
    view.run(cell)
    view.runner.wait()
    app.processEvents()
    widget = view.widget_for(cell)
    assert cell.state == "error" and not widget.plot_slot.isVisible()
    assert "nope" in widget.findChild(ErrorOutput).cause.toPlainText()
