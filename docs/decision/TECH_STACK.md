# Hybrid RAG – Technology Selection and Architectural Decisions

## 1. Purpose

This document records the technology choices for the Hybrid RAG implementation.

Technology selection is based on:

- Functional requirements of the RAG system.
- Compatibility with Python 3.12.
- Local execution constraints (Intel Core Ultra 5 125H, 16 GB RAM).
- Integration with external LLM providers.
- Scalability and maintainability.
- Ease of development and experimentation.
- Reproducibility across team members.

Each technology decision documents its purpose, alternatives, selection rationale, and architectural responsibility.

---

# 2. Configuration Management – python-dotenv

### 2.1 What does it do?

`python-dotenv` loads configuration values from a `.env` file into Python environment variables.

It allows the application to access configuration without hardcoding sensitive values into source code.

Example:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

Python integration:

```python
import os
from dotenv import load_dotenv

load_dotenv()

gemini_key = os.getenv("GEMINI_API_KEY")
groq_key = os.getenv("GROQ_API_KEY")
```

### 2.2 Why did we select it?

Our application integrates multiple external services, including Gemini and Groq.

Their API credentials must be configurable independently of application source code.

We selected `python-dotenv` because:

- Simple configuration management.
- Keeps credentials outside source code.
- Supports local development.
- Easy for team members to configure their own credentials.
- Works with the standard Python environment-variable interface.

### 2.3 Alternatives considered

| Alternative | Description | Why not selected initially? |
|---|---|---|
| Python `os.environ` | Built-in environment-variable access | Does not independently load `.env` files |
| Pydantic Settings | Structured, validated application configuration | More configuration functionality than we currently need |
| Dynaconf | Multi-environment configuration management | Additional complexity for our initial setup |
| Docker environment variables | Configuration supplied through containers | Not sufficient as the only development configuration mechanism |

### 2.4 Architectural responsibility

**Layer:** Application configuration.

Responsibilities:

- Load environment configuration.
- Provide API credentials to provider clients.
- Separate configuration from business logic.
- Support different development environments.

It does not make API calls or manage LLM generation.

### 2.5 Decision

**Selected: `python-dotenv`**

This is an initial development choice. We may introduce Pydantic Settings when application configuration becomes more complex.

---

# 3. LLM Integration – google-genai

### 3.1 What does it do?

`google-genai` is Google's official Python SDK for interacting with Gemini models through the Gemini API.

It allows our Python application to submit prompts and receive generated responses.

Conceptual integration:

```python
from google import genai

client = genai.Client(
    api_key="YOUR_API_KEY"
)

response = client.models.generate_content(
    model="YOUR_SUPPORTED_MODEL",
    contents="Explain Hybrid RAG."
)

print(response.text)
```

### 3.2 Why did we select it?

We selected Gemini as our primary LLM provider.

Selection considerations:

- Access to Google's Gemini model family.
- Python SDK integration.
- Suitable for question answering and context-based generation.
- Supports experimentation with different available models.
- Avoids the need to run a large language model locally.

Our laptop has 16 GB RAM. Using a cloud-hosted LLM allows us to reserve local resources for document processing, embeddings, indexing, and retrieval.

### 3.3 Alternatives considered

| Alternative | Description | Why not selected initially? |
|---|---|---|
| OpenAI API | Cloud-based LLM generation | Gemini is our selected primary provider |
| Groq SDK | Access to models hosted by Groq | Reserved as our secondary provider |
| Ollama | Run supported models locally | Local inference adds RAM and compute requirements |
| Hugging Face Transformers | Run models through Python locally | More resource and model-management overhead |
| LiteLLM | Unified interface to multiple LLM providers | Additional abstraction before we need it |

### 3.4 Architectural responsibility

**Layer:** LLM provider integration.

Responsibilities:

- Accept prompts from the generation component.
- Send prompts to Gemini.
- Receive generated responses.
- Expose model responses through a common application interface.
- Support answer generation using retrieved document context.

It does not perform document ingestion, embedding generation, or vector retrieval.

### 3.5 Decision

**Selected: `google-genai`**

Role: Primary LLM provider.

---

# 4. LLM Integration – groq

### 4.1 What does it do?

The `groq` Python SDK provides access to LLMs hosted by Groq.

It allows our application to submit requests and receive generated responses.

Conceptual integration:

```python
from groq import Groq

client = Groq(
    api_key="YOUR_API_KEY"
)

response = client.chat.completions.create(
    model="YOUR_SUPPORTED_MODEL",
    messages=[
        {
            "role": "user",
            "content": "Explain Hybrid RAG."
        }
    ]
)

print(response.choices[0].message.content)
```

### 4.2 Why did we select it?

We selected Groq as our secondary LLM provider.

The purpose is to support provider fallback and allow comparative experimentation.

Selection considerations:

- Separate provider from Gemini.
- Python SDK integration.
- Access to multiple hosted model options, subject to current availability.
- Allows us to experiment with generation latency and answer quality.
- Avoids dependence on a single LLM provider.

### 4.3 Alternatives considered

| Alternative | Description | Why not selected initially? |
|---|---|---|
| OpenAI API | Alternative cloud LLM provider | Not part of our initial provider selection |
| Together AI | Hosted open-model inference | Another provider to integrate and maintain |
| Fireworks AI | Hosted model inference | Additional provider complexity |
| Cerebras | Hosted inference service | Additional integration not currently required |
| Ollama | Local model inference | Greater local resource requirements |

### 4.4 Architectural responsibility

**Layer:** LLM provider integration.

Responsibilities:

- Provide secondary answer-generation capability.
- Support fallback when Gemini requests fail under configured conditions.
- Allow model-provider comparisons.
- Return generated responses through a common application interface.

Important: Fallback must be implemented by our application. The Groq SDK does not automatically detect Gemini failures or switch providers.

We should also distinguish transient provider failures from invalid requests, authentication errors, and exhausted quotas.

### 4.5 Decision

**Selected: `groq`**

Role: Secondary LLM provider.

---

# 5. Vector Database Integration – qdrant-client

### 5.1 What does it do?

`qdrant-client` is the Python client library used to communicate with the Qdrant vector database.

Qdrant stores vector representations of document chunks along with their associated payloads.

Example document record:

```text
Document Chunk
    |
    +-- ID
    |
    +-- Dense Embedding
    |
    +-- Text Content
    |
    +-- Metadata
         |
         +-- Document Name
         +-- Page Number
         +-- Chunk Number
```

The client allows Python code to create collections, insert records, and execute retrieval queries.

### 5.2 Why did we select it?

Our project requires both semantic retrieval and keyword retrieval.

We selected Qdrant because it provides:

- Dense vector similarity search.
- Full-text indexing and BM25 functionality in the version we are evaluating.
- Hybrid retrieval capabilities.
- Metadata filtering.
- Persistent storage.
- Local Docker deployment.
- Python SDK integration.

It allows us to experiment with different retrieval strategies without introducing multiple database systems initially.

### 5.3 Alternatives considered

| Alternative | Description | Why not selected initially? |
|---|---|---|
| FAISS | Library for efficient vector similarity search | Requires additional components for database-like persistence and keyword retrieval |
| ChromaDB | Vector database for AI applications | Qdrant offers the full-text and hybrid retrieval capabilities we want to evaluate |
| Weaviate | Vector database with hybrid search | Qdrant is our selected local deployment option |
| Milvus | Scalable vector database | More infrastructure than our initial project requires |
| Elasticsearch / OpenSearch | Search engines supporting lexical and vector search | Additional infrastructure and configuration complexity |

### 5.4 Architectural responsibility

**Layer:** Data storage and retrieval.

Responsibilities:

- Store document embeddings.
- Store document text and metadata.
- Execute dense vector searches.
- Execute keyword searches using configured full-text indexing.
- Support metadata-based filtering.
- Return candidate document chunks.
- Participate in hybrid retrieval and ranking.

Important distinction:

Qdrant is the database and retrieval engine.

`qdrant-client` is the Python SDK used by our application to communicate with it.

The embedding model remains a separate component. Qdrant does not automatically generate our document embeddings.

### 5.5 Decision

**Selected: Qdrant + qdrant-client**

Role: Primary vector database and retrieval infrastructure.

---

# 6. Overall Technology Decision Matrix

| Component | Selected technology | Primary reason |
|---|---|---|
| Configuration | python-dotenv | Simple secure local configuration |
| Primary LLM | google-genai | Gemini integration |
| Secondary LLM | groq | Provider fallback and comparison |
| Vector database | Qdrant | Dense, keyword and hybrid retrieval |
| Database integration | qdrant-client | Python-to-Qdrant communication |

---

# 7. Architectural Responsibility Mapping

```text
                HYBRID RAG APPLICATION
                         |
           +-------------+-------------+
           |                           |
           v                           v
    CONFIGURATION                 RETRIEVAL LAYER
    python-dotenv                       |
           |                    +------+------+
           |                    |             |
           |                    v             v
           |               Dense Search   BM25 Search
           |                    |             |
           |                    +------+------+
           |                           |
           |                           v
           |                     QDRANT
           |                           |
           |                     qdrant-client
           |                           |
           +-------------+-------------+
                         |
                         v
                   GENERATION LAYER
                         |
                  +------+------+
                  |             |
                  v             v
                GEMINI         GROQ
               Primary       Fallback
```

This diagram represents architectural responsibilities. The actual application will coordinate the components and implement provider routing, retrieval fusion, and generation logic.

---

# 8. Technology Selection Principles

For every additional library introduced into this project, we will document:

1. What problem does the library solve?
2. Why do we need it in Hybrid RAG?
3. What alternatives are available?
4. Why did we select this particular option?
5. Which architectural layer owns its responsibility?
6. What are its limitations and operational trade-offs?
7. How will we evaluate whether it is the right choice?

This ensures that technology selection is based on engineering reasoning rather than simply choosing popular libraries.

---

# 9. Current Decision Status

The technologies listed above represent our initial selected stack.

Their suitability will be validated through implementation, benchmarking, and evaluation.

We will not assume that a selected technology is automatically the best-performing option. Retrieval quality, latency, memory usage, reliability, and maintainability will guide subsequent decisions.