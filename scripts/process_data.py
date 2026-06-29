#!/usr/bin/env python
"""
Data Processing Script for Government Scheme Assistant 2.0
Ingests PDFs, creates embeddings, and builds vector index
"""

import argparse
import sys
from pathlib import Path
import time

from src.rag.pipeline import RAGPipeline
from src.core.logger import get_logger

logger = get_logger(__name__)


def main():
    """Main data processing pipeline"""
    parser = argparse.ArgumentParser(
        description="Process government scheme PDFs"
    )
    
    parser.add_argument(
        "pdf_directory",
        help="Path to directory containing PDF files"
    )
    
    parser.add_argument(
        "--output-dir",
        default="./data",
        help="Output directory for processed data"
    )
    
    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-small-en-v1.5",
        help="Embedding model to use"
    )
    
    parser.add_argument(
        "--chunk-strategy",
        choices=["fixed", "semantic", "document-aware"],
        default="semantic",
        help="Chunking strategy"
    )
    
    parser.add_argument(
        "--save-embeddings",
        action="store_true",
        help="Save embeddings to disk"
    )
    
    args = parser.parse_args()
    
    pdf_dir = Path(args.pdf_directory)
    if not pdf_dir.exists():
        logger.error(f"PDF directory not found: {pdf_dir}")
        sys.exit(1)
    
    logger.info("=" * 80)
    logger.info("DATA PROCESSING PIPELINE")
    logger.info("=" * 80)
    logger.info("")
    
    try:
        # Initialize RAG pipeline
        logger.info(f"Initializing RAG pipeline with {args.embedding_model}...")
        rag_pipeline = RAGPipeline(embedding_model=args.embedding_model)
        
        # Ingest PDFs
        logger.info(f"Ingesting PDFs from {pdf_dir}...")
        start_time = time.time()
        
        documents = rag_pipeline.ingest_pdf_directory(str(pdf_dir))
        
        ingest_time = time.time() - start_time
        logger.info(f"✓ Ingested {len(documents)} documents in {ingest_time:.2f}s")
        
        # Process documents
        logger.info("Processing documents and creating embeddings...")
        start_time = time.time()
        
        doc_list = list(documents.values())
        chunks = rag_pipeline.process_documents(doc_list)
        
        process_time = time.time() - start_time
        logger.info(f"✓ Created {len(chunks)} chunks in {process_time:.2f}s")
        
        # Display statistics
        logger.info("")
        logger.info("STATISTICS")
        logger.info("-" * 80)
        
        stats = rag_pipeline.get_pipeline_stats()
        logger.info(f"Total Documents:     {len(documents)}")
        logger.info(f"Total Chunks:        {stats['total_chunks']}")
        logger.info(f"Embedding Model:     {stats['embedding_model']}")
        logger.info(f"Vector DB Backend:   {stats['vector_db']['backend']}")
        logger.info(f"Vector DB Size:      {stats['vector_db']['total_embeddings']}")
        logger.info(f"Categories:          {', '.join(stats['categories'])}")
        
        # Save pipeline state
        logger.info("")
        logger.info("Saving pipeline state...")
        rag_pipeline.save_pipeline_state(args.output_dir)
        logger.info("✓ Pipeline state saved")
        
        # Summary
        logger.info("")
        logger.info("=" * 80)
        logger.info("PROCESSING COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Total time: {ingest_time + process_time:.2f}s")
        logger.info(f"Output directory: {args.output_dir}")
        logger.info("")
        logger.info("Next steps:")
        logger.info("1. Run interactive Q&A: python main.py --mode interactive")
        logger.info("2. Run Streamlit UI: streamlit run src/ui/app.py")
        
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
