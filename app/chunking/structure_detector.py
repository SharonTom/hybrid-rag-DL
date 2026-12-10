
import re
from dataclasses import dataclass
from enum import Enum

from app.models.page import Page


class ContentType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    EQUATION = "equation"
    TABLE = "table"
    CODE = "code"


@dataclass(frozen=True)
class DetectedBlock:
    """A detected logical text block from a PDF page."""

    page_number: int
    block_index: int
    content_type: ContentType
    text: str


class StructureDetectionError(Exception):
    """Raised when text structure detection fails."""


class StructureDetector:
    """Detects basic logical structures in extracted PDF page text."""

    BULLET_PATTERN = re.compile(r"^\s*(?:[-*•▪◦])\s+")
    NUMBERED_LIST_PATTERN = re.compile(r"^\s*\d+[.)]\s+")
    NUMBERED_HEADING_PATTERN = re.compile(
        r"^\s*\d+(?:\.\d+)*\s+[A-Z].*"
    )

    MATH_SYMBOLS = set(
        "=∑∫√∞≈≠≤≥±×÷→←↔∂∆∇∈∉⊂⊆∪∩"
    )

    def detect(self, pages: list[Page]) -> list[DetectedBlock]:
        """Detect logical blocks across the supplied pages."""
        if not isinstance(pages, list):
            raise ValueError("pages must be a list.")

        detected: list[DetectedBlock] = []

        for page in pages:
            if not isinstance(page, Page):
                raise ValueError("Every item must be a Page instance.")

            detected.extend(self._detect_page(page))

        return detected

    def _detect_page(self, page: Page) -> list[DetectedBlock]:
        lines = page.text.splitlines()

        blocks: list[DetectedBlock] = []
        current_lines: list[str] = []
        current_type: ContentType | None = None
        inside_code_fence = False

        def flush() -> None:
            nonlocal current_lines, current_type

            if current_lines and current_type is not None:
                text = "\n".join(current_lines).strip()

                if text:
                    blocks.append(
                        DetectedBlock(
                            page_number=page.page_number,
                            block_index=len(blocks),
                            content_type=current_type,
                            text=text,
                        )
                    )

            current_lines = []
            current_type = None

        for line in lines:
            stripped = line.strip()

            if not stripped:
                flush()
                continue

            if stripped.startswith("```"):
                if not inside_code_fence:
                    flush()
                    inside_code_fence = True
                    current_type = ContentType.CODE
                    current_lines.append(line)
                else:
                    current_lines.append(line)
                    flush()
                    inside_code_fence = False
                continue

            if inside_code_fence:
                current_lines.append(line)
                continue

            detected_type = self._classify_line(stripped)

            # Keep consecutive list items as separate blocks so
            # later chunking can split between individual items.
            if detected_type == ContentType.LIST_ITEM:
                flush()
                current_lines = [line]
                current_type = detected_type
                flush()
                continue

            if detected_type != current_type:
                flush()
                current_type = detected_type

            current_lines.append(line)

        flush()
        return blocks

    def _classify_line(self, line: str) -> ContentType:
        if self._is_table_line(line):
            return ContentType.TABLE

        if self.BULLET_PATTERN.match(line):
            return ContentType.LIST_ITEM

        if self.NUMBERED_LIST_PATTERN.match(line):
            return ContentType.LIST_ITEM

        if self._is_equation(line):
            return ContentType.EQUATION

        if self._looks_like_code(line):
            return ContentType.CODE

        if self._is_heading(line):
            return ContentType.HEADING

        return ContentType.PARAGRAPH

    def _is_table_line(self, line: str) -> bool:
        if line.count("|") >= 2:
            return True

        if line.count("\t") >= 2:
            return True

        return bool(
            re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]+\|?\s*$", line)
        )

    def _is_equation(self, line: str) -> bool:
        if any(symbol in line for symbol in self.MATH_SYMBOLS):
            return True

        math_commands = (
            r"\frac",
            r"\sum",
            r"\int",
            r"\sqrt",
            r"\begin",
            r"\alpha",
            r"\beta",
            r"\theta",
        )

        return any(command in line for command in math_commands)

    def _looks_like_code(self, line: str) -> bool:
        code_patterns = (
            r"^(def|class|import|from|return|for|while|if)\s+",
            r"^(public|private|protected|static)\s+",
            r"^[{}\[\];]+$",
        )

        return any(re.match(pattern, line) for pattern in code_patterns)

    def _is_heading(self, line: str) -> bool:
        if len(line) > 100:
            return False

        if line.endswith((".", "?", "!", ";", ":")):
            return False

        if self.NUMBERED_HEADING_PATTERN.match(line):
            return True

        words = line.split()

        if not 1 <= len(words) <= 12:
            return False

        if line.isupper() and any(char.isalpha() for char in line):
            return True

        title_case_words = sum(
            1 for word in words
            if word[0].isupper()
        )

        return title_case_words / len(words) >= 0.7
