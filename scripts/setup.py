#!/usr/bin/env python
"""
Setup script for Government Scheme Assistant 2.0
Configures environment and downloads models
"""

import os
import sys
from pathlib import Path

def create_directories():
    """Create necessary directories"""
    dirs = [
        "data",
        "data/processed",
        "data/vector_db",
        "data/cache",
        "logs",
        "models"
    ]
    
    for dir_name in dirs:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {dir_name}")


def setup_env():
    """Setup environment variables"""
    env_file = ".env"
    example_file = ".env.example"
    
    if not Path(env_file).exists() and Path(example_file).exists():
        import shutil
        shutil.copy(example_file, env_file)
        print(f"✓ Created .env from .env.example")
        print("  ⚠ Please configure .env with your settings")
    elif not Path(env_file).exists():
        print("⚠ .env file not found. Create one from .env.example")


def download_models():
    """Download required models"""
    print("\\nDownloading models...")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        models = [
            "BAAI/bge-small-en-v1.5",
            "cross-encoder/ms-marco-MiniLM-L-12-v2"
        ]
        
        for model_name in models:
            print(f"  Downloading {model_name}...")
            try:
                SentenceTransformer(model_name)
                print(f"  ✓ {model_name}")
            except Exception as e:
                print(f"  ✗ Failed to download {model_name}: {e}")
        
    except ImportError:
        print("⚠ sentence-transformers not installed. Run: pip install -r requirements.txt")


def main():
    """Main setup"""
    print("=" * 60)
    print("Government Scheme Assistant 2.0 - Setup")
    print("=" * 60)
    print()
    
    # Create directories
    print("Creating directories...")
    create_directories()
    print()
    
    # Setup environment
    print("Setting up environment...")
    setup_env()
    print()
    
    # Download models
    print("Downloading models...")
    download_models()
    print()
    
    print("=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("1. Configure .env file with your settings")
    print("2. Run: python scripts/process_data.py ../raw_pdfs")
    print("3. Run: streamlit run src/ui/app.py")


if __name__ == "__main__":
    main()
