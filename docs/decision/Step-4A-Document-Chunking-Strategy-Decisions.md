# Step 4A --- Document Chunking Strategy Decisions

**Project:** Hybrid RAG --- IIT Bombay DL & GenAI\
**Status:** Agreed baseline for implementation

## 1. Core decision

Use **structure-aware, hierarchical, recursive chunking with token-based
size control and page-level provenance**. Preserve logical meaning
rather than splitting PDF text at arbitrary character positions or page
boundaries.

## 2. Agreed baseline parameters

  Parameter                                            Agreed initial value
  -------------------- ----------------------------------------------------
  Target chunk size                                              400 tokens
  Maximum chunk size                                             500 tokens
  Minimum chunk size                                             100 tokens
  Chunk overlap                                                   60 tokens
  Tokenizer              Tokenizer associated with `BAAI/bge-small-en-v1.5`
  Page spanning                                                     Allowed
  Boundary strategy                              Structure-aware, recursive
  Provenance                         Document ID and start/end page numbers
  Hierarchy                               Preserve parent-section reference

These are initial experimental values, not proven optimal values.
Validate them against the project benchmark.

## 3. Page-spanning decision

**Decision: A chunk may span multiple PDF pages when the content
logically continues across the page boundary.**

Do not split a paragraph, explanation, derivation, or worked example
solely because a new PDF page begins.

Every chunk must preserve: - `start_page`: first page contributing
content to the chunk. - `end_page`: last page contributing content to
the chunk.

Example:

``` text
Page 10:
Multi-head attention uses multiple attention heads to learn
different representations of relationships between tokens...

Page 11:
Each attention head computes its own Query, Key and Value
projections...

Generated chunk:
Combined logical explanation from pages 10–11.

start_page = 10
end_page   = 11
```

## 4. Structure-preservation rules

  -----------------------------------------------------------------------
  Content type                        Desired handling
  ----------------------------------- -----------------------------------
  Headings                            Associate heading with its
                                      following content

  Paragraphs                          Keep intact when they fit

  Lists                               Keep related list items together

  Equations                           Keep equations with relevant
                                      definitions and explanations

  Derivations                         Preserve the order of mathematical
                                      steps

  Tables                              Keep headers with corresponding
                                      rows

  Code blocks                         Preserve code boundaries where
                                      possible

  Worked examples                     Keep problem, calculations, and
                                      explanation together where possible

  Diagram captions/descriptions       Associate with the relevant section
  -----------------------------------------------------------------------

If a structure exceeds the maximum chunk size, split it at the most
meaningful available boundary while retaining ordering and relevant
identifiers.

## 5. Hierarchical chunking decision

Retain a parent-section relationship for generated chunks.

``` text
Parent section: Scaled Dot-Product Attention
    |
    +-- Child chunk 1: Query, Key and Value
    |
    +-- Child chunk 2: Attention equation
    |
    +-- Child chunk 3: Numerical example
    |
    +-- Child chunk 4: Interpretation
```

For the initial implementation: - Generate child chunks. - Preserve a
`parent_section_id` or equivalent section reference. - Preserve section
title and hierarchy as metadata when available. - Parent retrieval and
parent-context expansion can be implemented later; they are not required
in the first chunking implementation.

## 6. Chunk metadata

Each chunk should retain enough information for retrieval, citation,
debugging, and evaluation.

``` json
{
  "chunk_id": "uuid",
  "document_id": "document-uuid",
  "chunk_index": 12,
  "parent_section_id": "section-05",
  "section_title": "Scaled Dot-Product Attention",
  "start_page": 10,
  "end_page": 11,
  "token_count": 438,
  "content_type": "explanation",
  "text": "..."
}
```

Additional metadata may include section hierarchy, previous and next
chunk identifiers, presence of equations/tables/code, and chunking
strategy version. Align the final schema with the existing `Chunk`
domain model during implementation.

## 7. Proposed implementation components

``` text
app/
└── chunking/
    ├── __init__.py
    ├── token_counter.py
    ├── structure_detector.py
    ├── text_segmenter.py
    ├── section_builder.py
    ├── chunk_builder.py
    ├── overlap_manager.py
    └── chunking_service.py
```

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  `token_counter.py`                  Count tokens using the selected
                                      model tokenizer

  `structure_detector.py`             Detect headings, paragraphs, lists,
                                      equations, tables, and code where
                                      possible

  `text_segmenter.py`                 Divide page text into logical
                                      segments

  `section_builder.py`                Build section hierarchy and parent
                                      references

  `chunk_builder.py`                  Combine segments while enforcing
                                      size constraints

  `overlap_manager.py`                Apply overlap without losing
                                      ordering or provenance

  `chunking_service.py`               Orchestrate the chunking workflow
  -----------------------------------------------------------------------

Implement and test each component incrementally. Do not implement the
entire package in one step.

## 8. Evaluation plan

Compare the baseline with alternative configurations:

  Experiment         Target chunk size      Overlap
  ---------------- ------------------- ------------
  A                         256 tokens    40 tokens
  B --- Baseline            450 tokens    75 tokens
  C                         600 tokens   100 tokens

Evaluate using Recall@5, Recall@10, MRR, nDCG, retrieval quality for
mathematical explanations and worked examples, citation/page-provenance
accuracy, index size, and retrieval latency.

Select the best configuration using benchmark results, not intuition
alone.

## 9. Implementation constraints

-   Keep the chunking engine independent of Qdrant, FastAPI, and
    orchestration frameworks.
-   Use the existing `Page` model as input and the existing `Chunk`
    model as output, extending metadata only when needed.
-   Use the BGE tokenizer for actual token counting; character-count or
    word-count estimates are not substitutes for final token counts.
-   Preserve original text and page provenance.
-   Do not claim OCR, image understanding, or diagram extraction unless
    those capabilities are implemented separately.
-   Keep each implementation step independently testable.

## Decision summary

1.  Structure-aware recursive chunking is the selected strategy.
2.  Initial target: 450 tokens; maximum: 600; minimum: 100; overlap: 75.
3.  Chunks may span PDF pages when content logically continues.
4.  Every chunk records its document ID and start/end page numbers.
5.  Equations, derivations, tables, lists, code, and worked examples
    should remain coherent where possible.
6.  Child chunks retain parent-section references.
7.  Use the BGE embedding-model tokenizer for token counting.
8.  Validate chunk-size and overlap settings experimentally.
