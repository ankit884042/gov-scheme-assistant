"""
Main entry point for Government Scheme Assistant 2.0
Demonstrates complete pipeline usage
"""

import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

from src.core.logger import get_logger
from src.core.config_manager import ConfigManager
from src.rag.pipeline import RAGPipeline
from src.pdf_processing import PDFProcessor


load_dotenv()
logger = get_logger(__name__)


def ingest_pdfs(rag_pipeline: RAGPipeline, pdf_directory: str) -> None:
    """
    Ingest all PDFs from directory
    
    Args:
        rag_pipeline: RAG pipeline instance
        pdf_directory: Path to PDF directory
    """
    logger.info("=" * 80)
    logger.info("DOCUMENT INGESTION PHASE")
    logger.info("=" * 80)
    
    try:
        # Process PDFs
        documents = rag_pipeline.ingest_pdf_directory(pdf_directory)
        logger.info(f"Ingested {len(documents)} documents")
        
        # Process chunks
        doc_list = list(documents.values())
        chunks = rag_pipeline.process_documents(doc_list)
        logger.info(f"Created {len(chunks)} chunks")
        
        # Display statistics
        stats = rag_pipeline.get_pipeline_stats()
        logger.info(f"Pipeline stats: {stats}")
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        sys.exit(1)


def interactive_mode(rag_pipeline: RAGPipeline) -> None:
    """
    Interactive Q&A mode
    
    Args:
        rag_pipeline: RAG pipeline instance
    """
    logger.info("=" * 80)
    logger.info("INTERACTIVE Q&A MODE")
    logger.info("=" * 80)
    logger.info("Type 'quit' to exit, 'stats' to see statistics")
    logger.info("")
    
    while True:
        try:
            query = input("Query: ").strip()
            
            if query.lower() == "quit":
                logger.info("Exiting...")
                break
            
            if query.lower() == "stats":
                stats = rag_pipeline.get_pipeline_stats()
                logger.info(f"Pipeline Statistics: {stats}")
                continue
            
            if not query:
                continue
            
            # Process query
            logger.info("Processing query...")
            response = rag_pipeline.answer_question(query, top_k=5)
            
            # Display response
            logger.info("")
            logger.info("=" * 80)
            logger.info("ANSWER")
            logger.info("=" * 80)
            print(response.answer)
            logger.info("")
            
            # Display metadata
            logger.info("METADATA")
            logger.info("-" * 80)
            logger.info(f"Retrieval latency: {response.latency_ms:.2f}ms")
            logger.info(f"Retrieved chunks: {len(response.retrieved_chunks)}")
            logger.info(f"Confidence: {response.confidence_score:.2f}")
            logger.info(f"Hallucinating: {response.is_hallucinatory}")
            logger.info("")
            
            # Display retrieved chunks
            if response.retrieved_chunks:
                logger.info("RETRIEVED SOURCES")
                logger.info("-" * 80)
                for i, chunk in enumerate(response.retrieved_chunks, 1):
                    logger.info(f"{i}. {chunk.metadata.get('scheme_name', 'Unknown')}")
                    logger.info(f"   Score: {chunk.score:.3f}")
                    logger.info(f"   Preview: {chunk.content[:100]}...")
            
            logger.info("")
            
        except KeyboardInterrupt:
            logger.info("\\nExiting...")
            break
        except Exception as e:
            logger.error(f"Error: {e}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Government Scheme Assistant 2.0 - RAG System"
    )
    
    parser.add_argument(
        "--pdf-dir",
        type=str,
        default="../raw_pdfs",
        help="Path to PDF directory"
    )
    
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        help="Embedding model name"
    )
    
    parser.add_argument(
        "--llm-model",
        type=str,
        default=os.getenv("LLM_MODEL", "llama3:latest"),
        help="LLM model name"
    )
    
    parser.add_argument(
        "--mode",
        choices=["ingest", "interactive", "api"],
        default="interactive",
        help="Operating mode"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 80)
    logger.info("Government Scheme Assistant 2.0 - RAG System")
    logger.info("=" * 80)
    logger.info("")
    
    try:
        # Initialize RAG pipeline
        logger.info("Initializing RAG pipeline...")
        rag_pipeline = RAGPipeline(
            embedding_model=args.embedding_model,
            llm_model=args.llm_model,
            vector_db_backend="faiss"
        )
        
        # Check if PDF directory exists
        pdf_dir = Path(args.pdf_dir)
        if not pdf_dir.exists():
            logger.error(f"PDF directory not found: {pdf_dir}")
            sys.exit(1)
        
        # Run in selected mode
        if args.mode == "ingest":
            ingest_pdfs(rag_pipeline, str(pdf_dir))
            
        elif args.mode == "interactive":
            # First ingest
            ingest_pdfs(rag_pipeline, str(pdf_dir))
            # Then run interactive
            interactive_mode(rag_pipeline)
        
        elif args.mode == "api":
            logger.info("API mode not yet implemented. Use Streamlit UI instead.")
            logger.info("Run: streamlit run src/ui/app.py")
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
