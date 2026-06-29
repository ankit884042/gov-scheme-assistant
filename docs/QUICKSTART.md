# QUICK START GUIDE

Get up and running with Government Scheme Assistant 2.0 in 5 minutes!

## Prerequisites

- Python 3.10+
- 8GB RAM
- ~5GB disk space

## 5-Minute Setup

### Step 1: Install & Configure (2 minutes)

```bash
# Navigate to project
cd project

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt

# Copy configuration
cp .env.example .env
```

### Step 2: Download Models (1 minute)

```bash
# Download embedding models
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Download reranker
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')"
```

### Step 3: Setup Local LLM (Optional, 2 minutes)

```bash
# Install Ollama: https://ollama.ai
# Then pull a model:
ollama pull mistral:7b-instruct

# In another terminal, run:
ollama serve
```

### Step 4: Process PDFs (1 minute)

```bash
python scripts/process_data.py ../raw_pdfs --embedding-model BAAI/bge-small-en-v1.5
```

### Step 5: Launch UI (Immediate)

```bash
streamlit run src/ui/app.py
```

**Open browser**: http://localhost:8501

## Try These Queries

1. **"What is PM-KISAN scheme?"**
2. **"Who is eligible for MUDRA loan?"**
3. **"What are women entrepreneur schemes?"**
4. **"Compare agricultural schemes"**

## Next Steps

- **Run tests**: `pytest tests/ -v`
- **Check logs**: `tail -f logs/*.log`
- **View stats**: In Streamlit sidebar
- **Deploy**: See deployment/ directory

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Models too slow | Use `all-MiniLM-L6-v2` instead of BGE-large |
| Out of memory | Set `EMBEDDING_BATCH_SIZE=8` in .env |
| PDF errors | Check `/logs` directory for details |
| Ollama not found | Download from https://ollama.ai |

## System Info

```bash
python -c "
from src.core.config_manager import ConfigManager
from src.embeddings import EmbeddingManager
from src.rag import RAGPipeline

cfg = ConfigManager()
print(f'Config loaded: {cfg.get(\"project.name\")}')

em = EmbeddingManager()
em.create_embedder('BAAI/bge-small-en-v1.5')
print(f'Embedding model ready')

rag = RAGPipeline()
print(f'RAG Pipeline initialized')
print('✓ All systems ready!')
"
```

## API Usage (Python)

```python
from src.rag import RAGPipeline

# Initialize
pipeline = RAGPipeline()

# Ingest PDFs
docs = pipeline.ingest_pdf_directory("../raw_pdfs")
chunks = pipeline.process_documents(list(docs.values()))

# Ask questions
response = pipeline.answer_question(
    "What is PM-KISAN?",
    top_k=5,
    category_filter=["Agriculture"]
)

print(response.answer)
print(f"Confidence: {response.confidence_score}")
for chunk in response.retrieved_chunks:
    print(f"- {chunk.metadata.get('scheme_name')}: {chunk.score:.3f}")
```

## Docker Quick Start

```bash
# Start with Docker Compose
docker-compose up -d

# Wait for services
sleep 30

# Access UI
open http://localhost:8501

# View logs
docker-compose logs -f app
```

## Performance Tips

1. **Use smaller models**: `all-MiniLM-L6-v2` vs `BGE-large`
2. **Enable GPU**: Set `USE_GPU=true` in .env
3. **Batch embeddings**: Increase `EMBEDDING_BATCH_SIZE`
4. **Use FAISS IVF**: Fast for millions of vectors
5. **Enable caching**: Set `enable_result_caching=true`

## Need Help?

- **Logs**: Check `/logs` directory
- **Config**: Edit `configs/config.yaml`
- **Issues**: See TROUBLESHOOTING.md
- **Docs**: See `/docs` directory

---

**Enjoy exploring government schemes!** 🇮🇳
