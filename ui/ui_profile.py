"""Optional corpus profile for the UI: display names and example questions.

Set HYBRID_RAG_UI_PROFILE to a JSON file like this:

    {
      "name": "Enterprise RAG annual reports",
      "labels": {"<file name>": "<name shown in the UI>"},
      "examples": ["A question the corpus answers well", "..."],
      "placeholder": "e.g. A short sample question"
    }

Every key is optional. Without a profile, or when the file can't be read,
the UI keeps its defaults and shows file names as they are.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_EXAMPLES = (
    "How does multi-head attention work?",
    "What does dropout do during training?",
    "What is a convolutional neural network designed for?",
    "What is the difference between precision and recall?",
)
DEFAULT_PLACEHOLDER = "e.g. What is scaled dot-product attention?"


@dataclass(frozen=True)
class UIProfile:
    """Display settings for one corpus."""

    name: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    examples: tuple[str, ...] = DEFAULT_EXAMPLES
    placeholder: str = DEFAULT_PLACEHOLDER
    error: str | None = None

    def label(self, filename: str) -> str:
        """Name to show for a file; the file name itself when none is set."""
        return self.labels.get(filename) or filename


def load_profile(path: str | Path | None) -> UIProfile:
    """Read a profile file. Problems give the defaults plus an error message."""
    if not path:
        return UIProfile()
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("the file must hold a JSON object")
        labels = data.get("labels", {})
        examples = data.get("examples", list(DEFAULT_EXAMPLES))
        placeholder = data.get("placeholder", DEFAULT_PLACEHOLDER)
        name = data.get("name")
        if not isinstance(labels, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in labels.items()
        ):
            raise ValueError("'labels' must map file names to text")
        if not isinstance(examples, list) or not all(isinstance(e, str) and e.strip() for e in examples):
            raise ValueError("'examples' must be a list of questions")
        if not isinstance(placeholder, str):
            raise ValueError("'placeholder' must be text")
        if name is not None and not isinstance(name, str):
            raise ValueError("'name' must be text")
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring UI profile %s: %s", path, exc)
        return UIProfile(error=f"UI profile {path} was ignored: {exc}")
    return UIProfile(
        name=name,
        labels={k: v.strip() for k, v in labels.items() if v.strip()},
        examples=tuple(e.strip() for e in examples) or DEFAULT_EXAMPLES,
        placeholder=placeholder,
    )
