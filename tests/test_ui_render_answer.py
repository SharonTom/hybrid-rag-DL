"""render_answer in ui/rag_ui.py: every citation number becomes a link to its card."""

import ast
import html
import re
from pathlib import Path


def load_render_answer():
    # rag_ui.py runs the Streamlit page on import, so compile just this function.
    source = Path(__file__).resolve().parents[1].joinpath("ui", "rag_ui.py").read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "render_answer")
    namespace = {"html": html, "re": re}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "rag_ui.py", "exec"), namespace)
    return namespace["render_answer"]


render_answer = load_render_answer()


def chips(rendered):
    return re.findall(r'href="#cite-(\d+)">(\d+)</a>', rendered)


def test_single_marker_is_linked():
    assert chips(render_answer("Mor Weizer is the CEO [3].")) == [("3", "3")]


def test_grouped_markers_are_each_linked():
    rendered = render_answer("The ratio was 0.7x [1, 2]. Also [1,2,4].")
    assert chips(rendered) == [("1", "1"), ("2", "2"), ("1", "1"), ("2", "2"), ("4", "4")]
    assert "[" not in rendered


def test_answer_text_is_escaped():
    rendered = render_answer("<b>x</b> [1]")
    assert "&lt;b&gt;" in rendered and chips(rendered) == [("1", "1")]


def test_non_citation_brackets_are_left_alone():
    assert render_answer("See [note] and [1a].") == "See [note] and [1a]."
