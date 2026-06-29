## Government Scheme Assistant 2.0 - Production-Grade RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system for discovering and understanding Indian government schemes using natural language queries.

### 🎯 Project Objective

Build a production-grade AI system that helps Indian citizens:
- Discover relevant government schemes
- Understand eligibility criteria and benefits
- Get reliable information backed by official documents
- Make informed decisions about scheme participation

### 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (Streamlit)                      │
│         ChatGPT-style UI with filters & history             │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                   RAG Pipeline (Core)                        │
│  ┌─────────────┬───────────┬──────────┬──────────────────┐  │
│  │ Retrieval   │ Ranking   │ Context  │ Generation       │  │
│  │ (Hybrid)    │ (Reranker)│ Compress │ (LLM)            │  │
│  └─────────────┴───────────┴──────────┴──────────────────┘  │
└──────────┬────────────────────────────────────────┬─────────┘
           │                                        │
    ┌──────▼──────────┐              ┌─────────────▼────┐
    │ Vector Database  │              │  LLM Backend     │
    │  (FAISS/Chroma) │              │ (Ollama/OpenAI) │
    └──────┬──────────┘              └────────────────┘
           │
    ┌──────▼──────────────────────┐
    │ Embeddings (SentenceTransf.) │
    └──────┬──────────────────────┘
           │
    ┌──────▼──────────────────────┐
    │ PDF Processing + Chunking    │
    └──────────────────────────────┘
```

### ✨ Key Features

#### 1. **Advanced PDF Processing**
- Multi-format PDF extraction (digital & scanned)
- OCR support with fallback mechanisms
- Metadata preservation
- Batch processing with error recovery

#### 2. **Intelligent Chunking**
- Semantic-aware chunking
- Document structure preservation
- Metadata-rich chunks
- Configurable strategies (fixed, sliding, semantic, document-aware)

#### 3. **Multi-Model Embeddings**
- Support for multiple embedding models:
  - `BAAI/bge-small-en-v1.5` (384-dim)
  - `all-MiniLM-L6-v2` (384-dim)
  - `BAAI/bge-large-en-v1.5` (1024-dim)
  - `intfloat/e5-small-v2` (384-dim)
- Automatic benchmarking and comparison
- Model switching on-the-fly

#### 4. **Vector Database Abstraction**
- **FAISS**: Fast approximate nearest neighbor search
- **ChromaDB**: Persistent document store (coming soon)
- **Qdrant**: Scalable vector search (coming soon)
- Abstraction layer for seamless backend switching

#### 5. **Hybrid Retrieval**
- Dense retrieval (embedding-based)
- Sparse retrieval (BM25)
- Configurable weight balancing
- Metadata-aware filtering

#### 6. **Advanced Re-ranking**
- Cross-encoder re-ranking
- Score normalization
- Category-specific ranking
- Confidence scoring

#### 7. **Multiple LLM Backends**
- **Local**: Ollama (Mistral, Llama, Gemma)
- **API**: OpenAI (GPT-4, GPT-3.5)
- Anthropic Claude (coming soon)
- Model abstraction layer

#### 8. **Explainability**
- Source document citations
- Confidence scores
- Retrieved chunk transparency
- Hallucination detection
- Retrieval reasoning

#### 9. **Analytics & Monitoring**
- Query logging and analysis
- Retrieval metrics
- Performance tracking
- User satisfaction metrics

### 🚀 Quick Start

#### Prerequisites
```bash
# Python 3.10+
# GPU support optional (CUDA 11.8+)
# Ollama for local LLMs (optional)
```

#### Installation

1. **Clone and setup**
```bash
cd project
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```

2. **Setup Ollama (for local LLMs)**
```bash
# Install Ollama from https://ollama.ai
# Pull a model
ollama pull mistral:7b-instruct
ollama serve  # Run in separate terminal
```

3. **Prepare data**
```bash
# Ensure raw_pdfs directory contains government scheme PDFs
# Directory structure:
# raw_pdfs/
#   ├── Agriculture/
#   ├── Business/
#   ├── Education/
#   └── ...
```

#### Usage

**Option 1: Interactive CLI**
```bash
python main.py --mode interactive --pdf-dir ../raw_pdfs
```

**Option 2: Streamlit Web UI**
```bash
streamlit run src/ui/app.py
# Open http://localhost:8501
```

**Option 3: Docker (Recommended)**
```bash
docker-compose up -d
# Access at http://localhost:8501
```

### 📖 Example Queries

```
Q: "What is PM-KISAN scheme and who is eligible?"
A: [Generates comprehensive answer with sources]

Q: "Show me schemes for women entrepreneurs"
A: [Filters by category and returns relevant schemes]

Q: "Compare agricultural schemes available in 2024"
A: [Compares multiple schemes with structured output]
```

### 📁 Project Structure

```
project/
├── src/
│   ├── core/                 # Configuration, logging, exceptions
│   ├── pdf_processing/       # PDF extraction & chunking
│   ├── embeddings/          # Embedding models
│   ├── vector_db/           # Vector database abstraction
│   ├── retrieval/           # Hybrid search & re-ranking
│   ├── llm/                 # LLM abstraction
│   ├── rag/                 # Main RAG pipeline
│   ├── ui/                  # Streamlit interface
│   ├── analytics/           # Analytics & monitoring (coming)
│   └── evaluation/          # Evaluation metrics (coming)
├── configs/                 # YAML configuration files
├── data/                    # Vector DB, cache, processed data
├── models/                  # Fine-tuned models
├── tests/                   # Unit & integration tests
├── deployment/              # Deployment configurations
├── docs/                    # Documentation
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── main.py
```

### ⚙️ Configuration

Edit `configs/config.yaml` to customize:
- Embedding models
- Vector DB backend
- LLM parameters
- Retrieval settings
- UI options

Environment variables override YAML config:
```bash
export EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
export LLM_MODEL=gpt-4
export VECTOR_DB_BACKEND=qdrant
```

### 🔬 Benchmarking

Compare embedding models:
```python
from src.embeddings import EmbeddingBenchmark, SentenceTransformerEmbedder

benchmark = EmbeddingBenchmark()
models = [
    "BAAI/bge-small-en-v1.5",
    "all-MiniLM-L6-v2"
]

for model in models:
    embedder = SentenceTransformerEmbedder(model)
    metrics = benchmark.benchmark_latency(embedder, test_texts)
    print(metrics)

print(benchmark.get_comparison_table())
```

### 📊 Evaluation

Measure RAG quality:
```python
from src.evaluation import RAGEvaluator

evaluator = RAGEvaluator()
metrics = evaluator.evaluate_pipeline(
    rag_pipeline=pipeline,
    test_dataset="./data/eval_dataset.json"
)
# Returns: Precision@K, Recall@K, MRR, NDCG, Hallucination rate
```

### 🔄 Deployment Options

#### Local Development
```bash
python main.py --mode interactive
```

#### Streamlit Cloud
```bash
# Push to GitHub and deploy from Streamlit dashboard
```

#### Docker Compose (Recommended for local)
```bash
docker-compose up -d
```

#### AWS EC2
```bash
# See deployment/aws_setup.sh
bash deployment/aws_setup.sh
```

#### Hugging Face Spaces
```bash
# Coming soon
```

### 🧪 Testing

```bash
# Run tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src
```

### 📈 Performance Metrics

- **Retrieval Latency**: ~100-200ms (FAISS CPU)
- **Generation Latency**: ~500-2000ms (Ollama local)
- **Throughput**: ~10-20 queries/second
- **Memory**: ~2GB (embeddings) + ~4GB (LLM)

### 🔒 Security & Privacy

- Local model support (no data sent to cloud)
- API key management via environment variables
- PDF processing on-device
- User query logging (can be disabled)

### 🤝 Contributing

Contributions welcome! Areas:
- [ ] Multilingual support
- [ ] ChromaDB/Qdrant backend completion
- [ ] Advanced re-ranking models
- [ ] Web search integration
- [ ] Knowledge graph integration

### 📚 Research Extensions

Potential publication opportunities:
1. **Hallucination-aware RAG**: Detectand mitigate hallucinations in government scheme explanations
2. **Multilingual Government Scheme Assistant**: Extend to Hindi, regional languages
3. **Explainable Retrieval**: Provide human-interpretable explanations for chunk selection

### 📞 Support

- **Documentation**: `/docs`
- **Issues**: GitHub Issues
- **Email**: [contact email]

### 📄 License

[Your License Here]

### 🙏 Acknowledgments

- SentenceTransformers for embeddings
- FAISS for vector search
- Ollama for local LLMs
- Streamlit for UI framework

### 📚 References

- [FAISS Documentation](https://faiss.ai/)
- [SentenceTransformers](https://www.sbert.net/)
- [Retrieval-Augmented Generation Paper](https://arxiv.org/abs/2005.11401)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Built with ❤️ for Indian citizens**
