# ARCHITECTURE DOCUMENTATION

## System Architecture

### High-Level Overview

```
┌─────────────────────────────────────────────────────────┐
│                     User Interface                       │
│              (Streamlit Web Application)                │
│  - ChatGPT-style interface                             │
│  - Filtering & search                                  │
│  - Analytics dashboard                                 │
└─────────────────────────┬───────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────┐
│                   RAG Pipeline (Core)                   │
│  ┌────────────────────────────────────────────────────┐ │
│  │ 1. Query Input                                     │ │
│  │ 2. Embedding Generation (SentenceTransformers)    │ │
│  │ 3. Hybrid Retrieval (Dense + Sparse)             │ │
│  │ 4. Re-ranking (Cross-Encoder)                    │ │
│  │ 5. Context Compression                           │ │
│  │ 6. LLM Generation (Ollama/OpenAI)               │ │
│  │ 7. Hallucination Detection                       │ │
│  │ 8. Response Assembly                             │ │
│  └────────────────────────────────────────────────────┘ │
└──────────────┬──────────────────────────┬────────────────┘
               │                          │
    ┌──────────▼──────────┐     ┌────────▼─────────┐
    │  Vector Databases    │     │   LLM Backends    │
    │  ┌────────────────┐  │     │  ┌─────────────┐ │
    │  │ FAISS (Primary)│  │     │  │ Ollama      │ │
    │  │ ChromaDB       │  │     │  │ OpenAI      │ │
    │  │ Qdrant         │  │     │  │ Anthropic   │ │
    │  └────────────────┘  │     │  └─────────────┘ │
    └──────────┬───────────┘     └────────┬─────────┘
               │                          │
    ┌──────────▼──────────────────────────▼─────────┐
    │         Embedding Models                      │
    │  ┌──────────────────────────────────────────┐ │
    │  │ BAAI/bge-small-en-v1.5 (Primary)        │ │
    │  │ all-MiniLM-L6-v2                        │ │
    │  │ BAAI/bge-large-en-v1.5                  │ │
    │  │ intfloat/e5-small-v2                    │ │
    │  └──────────────────────────────────────────┘ │
    └──────────┬─────────────────────────────────────┘
               │
    ┌──────────▼──────────────────────────────────┐
    │      PDF Processing & Chunking              │
    │  ┌──────────────────────────────────────┐   │
    │  │ 1. PDF Extraction (PyMuPDF)          │   │
    │  │ 2. OCR Support (Tesseract/EasyOCR)  │   │
    │  │ 3. Text Cleaning                    │   │
    │  │ 4. Semantic Chunking                │   │
    │  │ 5. Metadata Preservation            │   │
    │  └──────────────────────────────────────┘   │
    └──────────────────────────────────────────────┘
```

## Component Details

### 1. PDF Processing (`src/pdf_processing/`)

**Purpose**: Extract and prepare text from government scheme PDFs

**Components**:
- `PDFProcessor`: Main orchestrator
- `PyMuPDFExtractor`: PDF text extraction with OCR fallback
- `TextPreprocessor`: Cleaning and normalization
- `ChunkingPipeline`: Multiple chunking strategies

**Key Features**:
- Multi-format PDF support (digital & scanned)
- Automatic OCR for low-text PDFs
- Metadata preservation (scheme name, category, page)
- Batch processing with error recovery

**Chunking Strategies**:
- Fixed window: Simple, deterministic
- Sliding window: Overlapping chunks
- Semantic: Sentence-based boundaries
- Document-aware: Respects document structure

### 2. Embedding Layer (`src/embeddings/`)

**Purpose**: Convert text to dense vectors for similarity search

**Components**:
- `SentenceTransformerEmbedder`: Main embedder
- `EmbeddingBenchmark`: Performance comparison
- `EmbeddingManager`: Model management

**Supported Models**:
- BAAI/bge-small-en-v1.5 (384-dim, default)
- all-MiniLM-L6-v2 (384-dim, lightweight)
- BAAI/bge-large-en-v1.5 (1024-dim, high-quality)
- intfloat/e5-small-v2 (384-dim, efficient)

**Design Pattern**: Abstract `BaseEmbedder` allows adding new models easily

### 3. Vector Database (`src/vector_db/`)

**Purpose**: Store and retrieve embeddings efficiently

**Components**:
- `FAISSVectorDB`: FAISS backend (primary)
- `VectorDBManager`: Abstraction layer

**Design Pattern**: Abstraction layer allows easy switching between backends

**FAISS Configuration**:
- IVF_FLAT: Inverted File with Flat quantization (recommended)
- HNSW: Hierarchical Navigable Small World (faster)
- Flat: Exhaustive search (most accurate)

### 4. Retrieval (`src/retrieval/`)

**Purpose**: Find relevant documents for a query

**Components**:
- `BM25Retriever`: Sparse (keyword-based) retrieval
- `HybridRetriever`: Combines dense + sparse
- `ReRanker`: Cross-encoder re-ranking
- `MetadataFilter`: Category/scheme filtering

**Retrieval Pipeline**:
1. Dense retrieval (embedding similarity)
2. Sparse retrieval (BM25)
3. Score normalization
4. Fusion (configurable weights)
5. Re-ranking with cross-encoder
6. Metadata filtering
7. Confidence scoring

**Hybrid Search Benefits**:
- Dense: Captures semantic similarity
- Sparse: Exact term matching
- Combined: Best of both worlds

### 5. LLM Layer (`src/llm/`)

**Purpose**: Generate natural language answers

**Components**:
- `BaseLLM`: Abstract interface
- `OllamaLLM`: Local model support
- `OpenAILLM`: API-based models
- `LLMFactory`: Model creation
- `LLMManager`: Model management
- `PromptTemplate`: Standardized prompts

**Supported Models**:
- Local: Mistral, Llama, Gemma (via Ollama)
- API: GPT-4, GPT-3.5-turbo (OpenAI)

**Design Pattern**: Factory + Manager for easy model switching

### 6. RAG Pipeline (`src/rag/`)

**Purpose**: Orchestrate entire RAG workflow

**Pipeline Stages**:
1. **Ingestion**: PDF processing & extraction
2. **Chunking**: Text segmentation
3. **Embedding**: Vector generation
4. **Indexing**: Vector DB storage
5. **Query**: User question processing
6. **Retrieval**: Document finding
7. **Re-ranking**: Result ordering
8. **Generation**: Answer creation
9. **Evaluation**: Quality checking

**Components**:
- `RAGPipeline`: Main orchestrator
- `RAGResponse`: Complete response object

**Error Handling**:
- Graceful degradation
- Fallback mechanisms
- Comprehensive logging

### 7. UI Layer (`src/ui/`)

**Purpose**: User-friendly interface

**Technology**: Streamlit

**Features**:
- ChatGPT-style conversation
- Category filtering
- Retrieved sources display
- Chat history
- Analytics dashboard
- PDF export

### 8. Analytics (`src/analytics/`)

**Purpose**: Track system performance and user behavior

**Components**:
- `QueryAnalytics`: Query tracking
- `PerformanceMonitor`: Latency tracking

**Metrics Tracked**:
- Query latency
- Retrieval performance
- Model usage
- User satisfaction

### 9. Evaluation (`src/evaluation/`)

**Purpose**: Measure RAG system quality

**Components**:
- `MetricsCalculator`: Compute metrics
- `RAGEvaluator`: Full evaluation

**Metrics**:
- Precision@K
- Recall@K
- MRR (Mean Reciprocal Rank)
- NDCG (Normalized Discounted Cumulative Gain)
- Hallucination rate
- Answer relevance

## Data Flow

### Query Processing Flow

```
User Query
    ↓
[Input Validation]
    ↓
[Embedding Generation]
    ↓
[Dense Retrieval from Vector DB]
    ↓
[BM25 Sparse Retrieval]
    ↓
[Score Fusion & Normalization]
    ↓
[Cross-Encoder Re-ranking]
    ↓
[Metadata Filtering]
    ↓
[Context Compression]
    ↓
[LLM Prompt Assembly]
    ↓
[Answer Generation]
    ↓
[Hallucination Detection]
    ↓
[Response Assembly]
    ↓
User Gets Answer with:
- Main answer
- Retrieved sources
- Confidence score
- Processing latency
```

## Design Patterns

### 1. **Abstraction Layer**
All major components use abstract base classes:
- `BaseEmbedder` → support multiple embedding models
- `BaseVectorDB` → support multiple DB backends
- `BaseLLM` → support multiple LLM providers

### 2. **Factory Pattern**
- `LLMFactory` for creating LLM instances
- `EmbeddingFactory` (implicit) for embedders

### 3. **Singleton Pattern**
- `ConfigManager` ensures single configuration instance
- `EmbeddingManager` manages model instances

### 4. **Strategy Pattern**
- Multiple chunking strategies (fixed, semantic, document-aware)
- Different retrieval approaches (dense, sparse, hybrid)

### 5. **Pipeline Pattern**
- Sequential processing through stages
- Clear separation of concerns
- Error handling at each stage

## Scalability Considerations

### Current Limitations
- Single-machine FAISS (no distributed indexing)
- Batch processing only
- In-memory model loading

### Future Improvements
- Distributed vector databases (Qdrant)
- Streaming/streaming processing
- Model quantization for efficiency
- Caching layer
- Multi-GPU support

## Performance Characteristics

### Latency Breakdown (Typical)
- PDF Ingestion: 1-10 seconds per PDF
- Embedding Generation: 50-200ms per 32 chunks
- Dense Retrieval (FAISS): 10-50ms
- BM25 Retrieval: 5-20ms
- Re-ranking: 50-200ms
- LLM Generation: 500-2000ms
- **Total Query Time: 700-2500ms**

### Memory Requirements
- Embeddings Model: 500MB - 2GB
- Vector Index (FAISS): ~200MB per 100K embeddings
- LLM Model: 4-16GB (depending on size)
- **Total: 5-20GB**

---

For more details, see individual module documentation.
