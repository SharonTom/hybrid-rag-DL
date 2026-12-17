"""source_label in ui/rag_ui.py: the tag above an answer names where its cited evidence came from."""

import ast
from pathlib import Path


def load_source_label():
    # rag_ui.py runs the Streamlit page on import, so compile just this function.
    source = Path(__file__).resolve().parents[1].joinpath("ui", "rag_ui.py").read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "source_label")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "rag_ui.py", "exec"), namespace)
    return namespace["source_label"]


source_label = load_source_label()


def result(*kinds, answered=True):
    return {"answered": answered, "citations": [{"source_type": k} for k in kinds]}


def test_documents_only():
    assert source_label(result("document", "document")) == "documents"


def test_documents_and_web():
    assert source_label(result("document", "web")) == "documents + web"


def test_web_only():
    assert source_label(result("web")) == "web"


def test_missing_source_type_counts_as_document():
    assert source_label({"answered": True, "citations": [{}]}) == "documents"


def test_abstention_has_no_tag():
    assert source_label(result("document", answered=False)) is None
    assert source_label({"answered": True, "citations": []}) is None
