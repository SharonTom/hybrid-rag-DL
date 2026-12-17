import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ui_profile", ROOT / "ui" / "ui_profile.py")
ui_profile = importlib.util.module_from_spec(_spec)
sys.modules["ui_profile"] = ui_profile  # dataclasses look the module up while it loads
_spec.loader.exec_module(ui_profile)


def write(tmp_path, data):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")
    return path


def test_no_profile_keeps_defaults():
    profile = ui_profile.load_profile(None)
    assert profile.examples == ui_profile.DEFAULT_EXAMPLES
    assert profile.placeholder == ui_profile.DEFAULT_PLACEHOLDER
    assert profile.label("abc.pdf") == "abc.pdf"
    assert profile.error is None


def test_profile_labels_examples_and_placeholder(tmp_path):
    path = write(tmp_path, {
        "name": "Reports",
        "labels": {"abc.pdf": " Acme Corp "},
        "examples": [" What did Acme earn? "],
        "placeholder": "e.g. Ask about Acme",
    })
    profile = ui_profile.load_profile(path)
    assert profile.label("abc.pdf") == "Acme Corp"
    assert profile.label("other.pdf") == "other.pdf"
    assert profile.examples == ("What did Acme earn?",)
    assert profile.placeholder == "e.g. Ask about Acme"
    assert profile.name == "Reports"


def test_missing_keys_use_defaults(tmp_path):
    profile = ui_profile.load_profile(write(tmp_path, {"labels": {"a.pdf": "A"}}))
    assert profile.examples == ui_profile.DEFAULT_EXAMPLES
    assert profile.label("a.pdf") == "A"


def test_blank_label_falls_back_to_filename(tmp_path):
    profile = ui_profile.load_profile(write(tmp_path, {"labels": {"a.pdf": "  "}}))
    assert profile.label("a.pdf") == "a.pdf"


def test_missing_file_is_reported_not_raised(tmp_path):
    profile = ui_profile.load_profile(tmp_path / "nope.json")
    assert profile.error and "nope.json" in profile.error
    assert profile.examples == ui_profile.DEFAULT_EXAMPLES


def test_bad_json_and_bad_shapes_are_reported(tmp_path):
    assert ui_profile.load_profile(write(tmp_path, "{not json")).error
    assert ui_profile.load_profile(write(tmp_path, ["a"])).error
    assert ui_profile.load_profile(write(tmp_path, {"labels": {"a.pdf": 3}})).error
    assert ui_profile.load_profile(write(tmp_path, {"examples": "one question"})).error
    assert ui_profile.load_profile(write(tmp_path, {"examples": [""]})).error


def test_shipped_enterprise_profile_is_valid():
    profile = ui_profile.load_profile(ROOT / "ui" / "profiles" / "enterprise_rag.json")
    assert profile.error is None
    assert len(profile.labels) == 100
    assert profile.label("a69ebee82a9acd54117407ca3697db0d7bfbfdac.pdf") == "HCA Healthcare, Inc."
    assert len(profile.examples) == 4
