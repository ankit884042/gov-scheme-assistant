# INSTALLATION GUIDE

## System Requirements

- **Python**: 3.10 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **Storage**: 10GB (for models and data)
- **GPU** (optional): CUDA 11.8+ for GPU acceleration

## Step 1: Clone and Setup

```bash
# Navigate to project directory
cd project

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\\Scripts\\activate
```

## Step 2: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

# For GPU support (optional):
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# pip install faiss-gpu
```

## Step 3: Setup Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your configuration
# Important:
# - OPENAI_API_KEY (if using GPT)
# - EMBEDDING_MODEL
# - LLM_MODEL
```

## Step 4: Setup Project

```bash
# Run setup script
python scripts/setup.py

# This will:
# - Create necessary directories
# - Download models
# - Configure environment
```

## Step 5: Process Data

```bash
# Ingest and process PDFs
python scripts/process_data.py ../raw_pdfs

# This will:
# - Extract text from PDFs
# - Create embeddings
# - Build vector index
# - Save pipeline state
```

## Step 6: Run Application

### Option A: Interactive CLI
```bash
python main.py --mode interactive
```

### Option B: Streamlit Web UI
```bash
streamlit run src/ui/app.py
```

### Option C: Docker (Recommended)
```bash
# Build and run with Docker Compose
docker-compose up -d

# Access at http://localhost:8501
```

## Troubleshooting

### Issue: CUDA not found
**Solution**: Install CPU version or check CUDA installation

```bash
pip install faiss-cpu
# or
pip install torch --no-cindex-url
```

### Issue: Ollama not running
**Solution**: Make sure Ollama is installed and running

```bash
# Install Ollama from https://ollama.ai
ollama serve
```

### Issue: Out of memory
**Solution**: Reduce batch size or use smaller models

```bash
# Edit config.yaml
# Set: embedding_batch_size: 8
# Use: all-MiniLM-L6-v2 instead of BGE-large
```

### Issue: Models not downloading
**Solution**: Manually download models

```python
from sentence_transformers import SentenceTransformer
SentenceTransformer("BAAI/bge-small-en-v1.5")
```

## Verification

```bash
# Test installation
python -c "from src.rag.pipeline import RAGPipeline; print('✓ Installation successful')"

# Run tests
pytest tests/ -v

# Check configuration
python -c "from src.core.config_manager import ConfigManager; c = ConfigManager(); print(c.get('embeddings.primary_model'))"
```

## Next Steps

1. **Process your data**: `python scripts/process_data.py ../raw_pdfs`
2. **Run the application**: `streamlit run src/ui/app.py`
3. **Ask questions**: Start querying in the UI
4. **Evaluate**: Check evaluation metrics
5. **Deploy**: Use Docker or cloud platforms

## Support

- **Documentation**: See `/docs` directory
- **Issues**: Check troubleshooting section
- **Logs**: Check `/logs` directory

---

For more information, see README.md
