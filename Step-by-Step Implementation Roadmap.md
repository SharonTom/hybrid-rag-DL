# Hybrid RAG — Step-by-Step Implementation Roadmap

## Implementation principles

1. Implement one logical component at a time.
2. Write tests alongside each component.
3. Verify each component before integrating it with the next.
4. Keep configuration external to application code.
5. Use interfaces and dependency injection for replaceable components.
6. Avoid introducing unnecessary frameworks.
7. Keep an implementation decision log for important changes.
8. Do not optimize performance before establishing a working baseline.

---

## Phase 0 — Project Foundation

### Step 1. Project skeleton and configuration

**Modules**
- Project structure
- Python configuration
- Environment variables
- Logging
- Exception handling
- Dependency management

**Tasks**
- Establish package structure.
- Configure Python 3.12.
- Configure environment variables.
- Add `.env.example`.
- Configure logging.
- Add application-level exception types.
- Define initial application settings.

**Deliverable:** A clean Python project that starts successfully and loads configuration.

**Acceptance criteria**
- Application imports successfully.
- Configuration loads from environment variables.
- Secrets are not committed.
- Logging works.
- Basic tests pass.

### Step 2. Core domain models and interfaces

**Modules**
- Document models
- Document version models
- Chunk models
- Retrieval result models
- Citation models
- RAG response models
- Provider interfaces

**Tasks**
- Define common data structures.
- Define interfaces for PDF parsing, chunking, embeddings, vector storage, keyword retrieval, reranking and LLM providers.
- Define consistent request and response contracts.

**Deliverable:** A stable domain model that other modules can use without depending on specific libraries.

**Acceptance criteria**
- Models validate expected data.
- Interfaces are documented.
- Unit tests pass.
- Infrastructure-specific dependencies are not leaking into domain models.

---

## Phase 1 — Document Ingestion Pipeline

### Step 3. PDF ingestion and extraction

**Modules**
- PDF validation
- File hashing
- PDF parser
- Page extraction
- Extraction quality validation

**Tasks**
- Accept PDF files.
- Validate file type and size.
- Calculate SHA-256 hash.
- Extract text page by page using PyMuPDF.
- Preserve page numbers and document metadata.
- Detect empty or poor-quality extraction.
- Identify pages that may need OCR.

**Deliverable:** PDF files converted into structured page-level text records.

**Acceptance criteria**
- Test with multiple PDFs.
- Page references remain correct.
- Empty pages are handled.
- Extraction failures are reported.
- Repeated ingestion of the same file can be detected.

### Step 4. Document chunking

**Modules**
- Structure-aware chunker
- Recursive splitter
- Token counter
- Metadata enrichment
- Chunk validation

**Tasks**
- Preserve headings and section boundaries.
- Split long sections recursively.
- Apply configurable chunk size and overlap.
- Keep equations, tables and explanations together where possible.
- Attach source and page metadata.
- Generate stable chunk identifiers.

**Initial experiment**
- 128 tokens / 20 overlap
- 256 tokens / 40 overlap
- 384 tokens / 60 overlap

**Deliverable:** Structured document chunks ready for embedding.

**Acceptance criteria**
- Chunk size is validated.
- Metadata is preserved.
- Chunk boundaries do not arbitrarily separate important content.
- Chunking is reproducible.

### Step 5. Embedding generation

**Modules**
- Sentence Transformers adapter
- BGE-small model
- Query/document embedding methods
- Batch processing
- Vector validation

**Tasks**
- Load the embedding model.
- Generate document embeddings.
- Validate vector dimensions.
- Validate numerical values.
- Benchmark CPU inference.
- Measure memory usage and throughput.

**Deliverable:** Validated 384-dimensional embeddings for document chunks.

**Acceptance criteria**
- Embedding dimension is consistent.
- No NaN or infinite values.
- Repeated runs use the same model configuration.
- Batch processing works.

### Step 6. Qdrant integration and indexing

**Modules**
- Qdrant client
- Collection management
- Vector upsert
- Payload schema
- Full-text index configuration
- Indexing verification

**Tasks**
- Connect to the Qdrant container.
- Create the collection.
- Configure the dense vector field.
- Configure the text payload and full-text index.
- Insert chunk embeddings and metadata.
- Verify point counts and retrieval.
- Implement idempotent indexing.

**Deliverable:** An indexed document collection in Qdrant.

**Acceptance criteria**
- Vectors can be inserted and retrieved.
- Metadata filters work.
- Full-text index works.
- Duplicate ingestion does not create duplicate active chunks.
- Data survives Qdrant container restart.

---

## Phase 2 — Retrieval Engine

### Step 7. Query processing and dense retrieval

**Modules**
- Query normalization
- Query embedding
- Dense retrieval
- Metadata filters

**Tasks**
- Accept user questions.
- Preserve formulas, numbers and technical identifiers.
- Generate query embeddings.
- Retrieve nearest chunks from Qdrant.
- Return structured retrieval results.

**Deliverable:** Working semantic retrieval.

**Acceptance criteria**
- Relevant documents are retrieved for test questions.
- Source metadata is preserved.
- Retrieval parameters are configurable.
- Recall@K can be measured.

### Step 8. BM25 keyword retrieval

**Modules**
- Keyword query processing
- Qdrant full-text/BM25 search
- Keyword result normalization

**Tasks**
- Execute keyword retrieval.
- Test technical terms and numerical queries.
- Evaluate exact-match retrieval behavior.
- Normalize the result format.

**Deliverable:** Independent BM25 retrieval branch.

**Acceptance criteria**
- Exact technical identifiers can be retrieved.
- BM25 results contain source metadata.
- Retrieval quality is measurable independently.

### Step 9. Hybrid retrieval and RRF

**Modules**
- Dense result processing
- BM25 result processing
- Duplicate merging
- RRF fusion
- Candidate selection

**Tasks**
- Execute dense and BM25 retrieval.
- Merge results using stable chunk IDs.
- Implement RRF or use Qdrant's supported fusion API.
- Return ranked candidates.
- Record branch ranks and fusion scores.

**Deliverable:** Hybrid retrieval engine.

**Acceptance criteria**
- Dense-only and BM25-only results are available for comparison.
- RRF ranks are reproducible.
- Duplicate chunks are merged.
- nDCG@K and Recall@K are measurable.

---

## Phase 3 — Relevance and Evidence Quality

### Step 10. Cross-encoder reranking

**Modules**
- Reranker adapter
- MiniLM cross-encoder
- Candidate batching
- Final Top-K selection

**Tasks**
- Load the reranker.
- Score query-candidate pairs.
- Reorder fused candidates.
- Benchmark CPU inference and memory.
- Compare reranked and non-reranked retrieval.

**Deliverable:** Reranked evidence candidates.

**Acceptance criteria**
- Ranking improves or its trade-offs are documented.
- Candidate count is configurable.
- Latency is measured.
- The reranker cannot silently discard all evidence.

### Step 11. Evidence evaluation and corrective retrieval

**Modules**
- Evidence relevance evaluator
- Query decomposition
- Query rewriting
- Retrieval expansion
- Correction policy
- Insufficient-evidence handling

**Tasks**
- Assess evidence relevance and coverage.
- Identify missing parts of multi-part questions.
- Trigger bounded corrective retrieval.
- Stop after configured attempts.
- Record correction decisions.

**Deliverable:** CRAG-inspired corrective retrieval workflow.

**Acceptance criteria**
- Corrective attempts are bounded.
- Unanswerable questions are handled.
- Correction success rate is measured.
- Incorrect correction decisions are recorded.

---

## Phase 4 — Answer Generation

### Step 12. Context assembly

**Modules**
- Candidate deduplication
- Overlap removal
- Context selection
- Token budgeting
- Evidence formatting

**Tasks**
- Select the final evidence set.
- Remove exact duplicates.
- Preserve distinct supporting evidence.
- Enforce token budget.
- Include source identifiers and page references.

**Deliverable:** Structured context for LLM generation.

**Acceptance criteria**
- Context remains within configured limits.
- Evidence metadata is preserved.
- No source information is lost during formatting.

### Step 13. LLM provider integration

**Modules**
- LLM provider interface
- Gemini adapter
- Groq adapter
- Prompt templates
- Retry and fallback policies

**Tasks**
- Implement Gemini generation.
- Implement Groq generation.
- Define common request and response structures.
- Add timeout and retry handling.
- Add fallback for eligible transient failures.
- Track token usage and latency.

**Deliverable:** Provider-independent generation service.

**Acceptance criteria**
- Both providers work through the same interface.
- Provider failures are classified.
- Fallback is bounded.
- API keys are never exposed to the UI.

### Step 14. Answer synthesis and citation validation

**Modules**
- Evidence-grounded prompt
- Answer generation
- Citation ID validation
- Citation metadata mapping
- Answer support validation
- Abstention handling

**Tasks**
- Generate evidence-grounded answers.
- Require citations for supported claims.
- Validate referenced evidence IDs.
- Map citations to document and page information.
- Handle unsupported or conflicting evidence.
- Return answer and citation metadata.

**Deliverable:** End-to-end text-based RAG answer generation.

**Acceptance criteria**
- Citations refer to valid evidence.
- Unsupported answers are not presented as established facts.
- Insufficient evidence produces an appropriate response.
- Answer correctness and faithfulness can be evaluated.

---

## Phase 5 — Application and State Management

### Step 15. SQLite and document lifecycle

**Modules**
- Database initialization
- Repositories
- Documents and versions
- Ingestion jobs
- Evaluation records
- Chat sessions
- Document deletion and cleanup

**Tasks**
- Create the SQLite schema.
- Implement repository interfaces.
- Track ingestion state.
- Support document version updates.
- Implement safe deletion from Qdrant and SQLite.
- Add consistency checks.

**Deliverable:** Persistent application state.

**Acceptance criteria**
- Document lifecycle is tracked.
- Version updates are safe.
- Restart does not lose state.
- Deletion does not leave active orphaned chunks.

### Step 16. FastAPI application

**Modules**
- Chat API
- Document API
- Health API
- Evaluation API
- Request/response schemas
- Dependency injection

**Tasks**
- Build API routes.
- Integrate application services.
- Validate requests.
- Handle errors consistently.
- Add API-level tests.

**Deliverable:** Working backend API.

**Acceptance criteria**
- Chat API returns answers and citations.
- Document APIs manage ingestion and status.
- Health and readiness endpoints work.
- Invalid requests return meaningful errors.

### Step 17. Streamlit UI

**Modules**
- Chat screen
- PDF upload
- Document list
- Source citation display
- Evaluation dashboard
- Error and loading states

**Tasks**
- Connect to FastAPI.
- Build the chat workflow.
- Display source pages and citations.
- Display document ingestion status.
- Display evaluation results.

**Deliverable:** Usable Hybrid RAG application.

**Acceptance criteria**
- User can upload PDFs.
- User can ask questions.
- Answers display citations.
- Errors are visible and understandable.
- UI does not contain provider secrets.

---

## Phase 6 — Evaluation and Deployment

### Step 18. Testing, evaluation and deployment

**Modules**
- Unit testing
- Integration testing
- End-to-end testing
- Benchmark execution
- RAG quality metrics
- Performance metrics
- Docker Compose deployment
- Backup and recovery validation

**Tasks**
- Build the IITB question benchmark.
- Evaluate dense, BM25 and hybrid retrieval.
- Compare reranking and corrective retrieval.
- Measure answer faithfulness and citation quality.
- Measure CPU, RAM and latency.
- Build the Docker deployment.
- Verify persistent storage and recovery.

**Deliverable:** Reproducible, evaluated Hybrid RAG system.

**Acceptance criteria**
- Baseline and enhanced RAG results are documented.
- Ablation experiments are reproducible.
- Quality and performance metrics are available.
- Deployment survives restart.
- Backup and recovery procedures are tested.

---

## Final implementation sequence

| Step | Module | Main output |
|---:|---|---|
| 1 | Project foundation | Runnable project |
| 2 | Domain models and interfaces | Stable contracts |
| 3 | PDF ingestion | Extracted pages |
| 4 | Chunking | Structured chunks |
| 5 | Embeddings | Dense vectors |
| 6 | Qdrant indexing | Indexed documents |
| 7 | Dense retrieval | Semantic results |
| 8 | BM25 retrieval | Keyword results |
| 9 | Hybrid retrieval | Fused candidates |
| 10 | Reranking | Ranked evidence |
| 11 | Corrective retrieval | Improved evidence |
| 12 | Context assembly | LLM-ready context |
| 13 | LLM providers | Generated answers |
| 14 | Citation validation | Grounded responses |
| 15 | State management | Persistent lifecycle |
| 16 | FastAPI | Backend API |
| 17 | Streamlit | User interface |
| 18 | Evaluation and deployment | Validated application |

**Implementation rule:** Do not advance to the next step until the current step has a working implementation, tests, and an acceptance check. If a step exposes an architectural issue, resolve it before continuing.