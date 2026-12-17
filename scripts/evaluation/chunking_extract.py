"""Extract and segment a subset of reports once, for the chunking comparison.

Runs the app's own ingestion steps (PDF text extraction, structure detection,
segmentation, section building) and pickles the result, so every chunking
strategy starts from identical text.

    PYTHONPATH=. uv run python scripts/evaluation/chunking_extract.py --out <cache.pkl>
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

QUESTION_REPORTS = [
    "a69ebee82a9acd54117407ca3697db0d7bfbfdac.pdf",  # HCA Healthcare
    "446545ae548543d8744f8d885ff75face3424ba4.pdf",  # Liberty Broadband
    "30f64d1043f4cb425eb636763580ae27094ffef1.pdf",  # 1-800-FLOWERS.COM
    "ded965ce7e3ea0ad9b83272b8c36f529793a2887.pdf",  # Playtech
    "71d137454a1524843e1f49b34603438510232919.pdf",  # James Halstead
    "c74139ce26a6f803725f5074a8a0f539abb99c09.pdf",  # Poste Italiane
    "cc0fc5888b99758100a7ff024863fc4337b6b3c5.pdf",  # RWE
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", default=str(ROOT / "data/enterprise_rag"))
    parser.add_argument("--distractors", type=int, default=7)
    parser.add_argument("--db", default="", help="SQLite DB with page counts, to pick mid-sized distractors")
    args = parser.parse_args()

    from app.chunking.section_builder import SectionBuilder
    from app.chunking.structure_detector import StructureDetector
    from app.chunking.text_segmenter import TextSegmenter
    from app.ingestion.pdf_ingestion import PDFIngestionService

    pool = sorted(p.name for p in Path(args.dataset).glob("*.pdf") if p.name not in QUESTION_REPORTS)
    if args.db:
        sizes = dict(sqlite3.connect(args.db).execute(
            "select filename, page_count from documents where status='INDEXED'").fetchall())
        pool = [p for p in pool if 60 <= (sizes.get(p) or 0) <= 200]  # typical-sized reports
    distractors = random.Random(7).sample(pool, args.distractors)
    labels = json.loads((ROOT / "ui/profiles/enterprise_rag.json").read_text())["labels"]

    docs = []
    for name in QUESTION_REPORTS + distractors:
        started = time.time()
        ingestion = PDFIngestionService().ingest(Path(args.dataset) / name)
        blocks = StructureDetector().detect(ingestion.pages)
        segments = TextSegmenter().segment(blocks)
        sections = SectionBuilder().build(segments)
        docs.append({
            "filename": name, "company": labels.get(name, name),
            "role": "question" if name in QUESTION_REPORTS else "distractor",
            "document_id": ingestion.document.document_id,
            "pages": [(p.page_number, p.text) for p in ingestion.pages],
            "segments": segments, "sections": sections,
        })
        print(f"{labels.get(name, name)[:40]:40} {len(ingestion.pages):5} pages  {time.time() - started:5.1f} s", flush=True)
    Path(args.out).write_bytes(pickle.dumps(docs))
    print("saved", args.out)


if __name__ == "__main__":
    main()
