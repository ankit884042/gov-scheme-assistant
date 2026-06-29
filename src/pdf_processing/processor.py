"""
PDF Processing Pipeline for Government Scheme Assistant 2.0
Handles PDF extraction, OCR, and text preprocessing
"""

import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import logging

import PyPDF2
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io

from ..core.logger import get_logger
from ..core.exceptions import PDFProcessingError


class ExtractionMethod(Enum):
    """PDF extraction methods"""
    PYMUPDF = "pymupdf"
    PDFPLUMBER = "pdfplumber"
    PYPDF = "pypdf"


@dataclass
class ExtractedPage:
    """Represents a single extracted page"""
    page_number: int
    text: str
    images: List[Image.Image]
    metadata: Dict


@dataclass
class ProcessedDocument:
    """Represents a fully processed document"""
    file_path: str
    filename: str
    category: str
    scheme_name: str
    full_text: str
    pages: List[ExtractedPage]
    metadata: Dict
    processing_status: str
    error_message: Optional[str] = None


class PDFExtractor(ABC):
    """Abstract base class for PDF extraction"""
    
    @abstractmethod
    def extract(self, pdf_path: str) -> Tuple[str, List[ExtractedPage]]:
        """Extract text and pages from PDF"""
        pass


class PyMuPDFExtractor(PDFExtractor):
    """
    PDF extraction using PyMuPDF (fitz)
    
    Advantages:
        - Fast and efficient
        - Good for digital PDFs
        - Supports images and metadata
    """
    
    def __init__(self, enable_ocr: bool = True, enable_ocr_fallback: bool = True):
        self.enable_ocr = enable_ocr
        self.enable_ocr_fallback = enable_ocr_fallback
        self.logger = get_logger(__name__)
    
    def extract(self, pdf_path: str) -> Tuple[str, List[ExtractedPage]]:
        """
        Extract text and pages from PDF
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Tuple of (full_text, list_of_pages)
        """
        try:
            doc = fitz.open(pdf_path)
            full_text = ""
            pages = []
            
            for page_num, page in enumerate(doc):
                # Extract text
                text = page.get_text()
                
                # If text extraction fails or is minimal, use OCR
                if self.enable_ocr_fallback and len(text.strip()) < 100:
                    self.logger.info(
                        f"Low text extraction for page {page_num}, "
                        "attempting OCR"
                    )
                    text = self._extract_text_via_ocr(page)
                
                # Extract images
                images = self._extract_images(page)
                
                full_text += text + "\n"
                
                pages.append(ExtractedPage(
                    page_number=page_num,
                    text=text,
                    images=images,
                    metadata={
                        "width": page.rect.width,
                        "height": page.rect.height
                    }
                ))
            
            doc.close()
            return full_text, pages
            
        except Exception as e:
            raise PDFProcessingError(f"Failed to extract PDF: {e}")
    
    def _extract_text_via_ocr(self, page) -> str:
        """Extract text using OCR"""
        try:
            # Render page to image
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better OCR
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Run OCR
            text = pytesseract.image_to_string(image)
            return text
            
        except Exception as e:
            self.logger.warning(f"OCR failed: {e}")
            return ""
    
    def _extract_images(self, page) -> List[Image.Image]:
        """Extract images from page"""
        images = []
        try:
            image_list = page.get_images()
            for image_index in image_list:
                xref = image_list[image_index]
                pix = fitz.Pixmap(page.parent, xref)
                if pix.n - pix.alpha < 4:  # GRAY or RGB
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                else:  # CMYK
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                images.append(img)
        except Exception as e:
            self.logger.warning(f"Failed to extract images: {e}")
        
        return images


class TextPreprocessor:
    """
    Text preprocessing pipeline
    
    Handles:
        - Whitespace normalization
        - Special character removal
        - URL/email removal
        - Language detection
    """
    
    def __init__(self, 
                 remove_urls: bool = True,
                 remove_emails: bool = True,
                 normalize_whitespace: bool = True):
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.normalize_whitespace = normalize_whitespace
        self.logger = get_logger(__name__)
    
    def preprocess(self, text: str) -> str:
        """
        Apply preprocessing pipeline
        
        Args:
            text: Raw text
        
        Returns:
            Preprocessed text
        """
        import re
        
        # Remove URLs
        if self.remove_urls:
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove emails
        if self.remove_emails:
            text = re.sub(r'\S+@\S+', '', text)
        
        # Normalize whitespace
        if self.normalize_whitespace:
            text = re.sub(r'\s+', ' ', text).strip()
        
        return text


class PDFProcessor:
    """
    Complete PDF processing pipeline
    
    Purpose:
        - Coordinate extraction, preprocessing, and chunking
        - Handle errors gracefully
        - Preserve metadata
        - Support batch processing
    
    Design:
        - Uses strategy pattern for different extractors
        - Pipeline pattern for sequential processing
        - Factory pattern for component creation
    """
    
    def __init__(self,
                 extractor: Optional[PDFExtractor] = None,
                 preprocessor: Optional[TextPreprocessor] = None):
        self.extractor = extractor or PyMuPDFExtractor()
        self.preprocessor = preprocessor or TextPreprocessor()
        self.logger = get_logger(__name__)
    
    def process_file(self, 
                    pdf_path: str,
                    category: str = "General",
                    scheme_name: str = "Unknown") -> ProcessedDocument:
        """
        Process a single PDF file
        
        Args:
            pdf_path: Path to PDF
            category: Scheme category
            scheme_name: Scheme name
        
        Returns:
            ProcessedDocument
        """
        try:
            file_path = Path(pdf_path)
            
            if not file_path.exists():
                raise PDFProcessingError(f"File not found: {pdf_path}")
            
            self.logger.info(f"Processing {file_path.name}")
            
            # Extract
            full_text, pages = self.extractor.extract(str(file_path))
            
            # Preprocess
            full_text = self.preprocessor.preprocess(full_text)
            
            # Create document
            doc = ProcessedDocument(
                file_path=str(file_path),
                filename=file_path.name,
                category=category,
                scheme_name=scheme_name,
                full_text=full_text,
                pages=pages,
                metadata={
                    "file_size": file_path.stat().st_size,
                    "extracted_pages": len(pages),
                    "text_length": len(full_text)
                },
                processing_status="success"
            )
            
            self.logger.info(
                f"Successfully processed {file_path.name} "
                f"({len(pages)} pages, {len(full_text)} chars)"
            )
            
            return doc
            
        except Exception as e:
            self.logger.error(f"Failed to process {pdf_path}: {e}")
            return ProcessedDocument(
                file_path=pdf_path,
                filename=Path(pdf_path).name,
                category=category,
                scheme_name=scheme_name,
                full_text="",
                pages=[],
                metadata={},
                processing_status="failed",
                error_message=str(e)
            )
    
    def process_directory(self, 
                         directory: str,
                         pattern: str = "*.pdf") -> List[ProcessedDocument]:
        """
        Process all PDFs in a directory
        
        Args:
            directory: Directory path
            pattern: File pattern
        
        Returns:
            List of ProcessedDocuments
        """
        dir_path = Path(directory)
        documents = []
        
        pdf_files = list(dir_path.rglob(pattern))
        self.logger.info(f"Found {len(pdf_files)} PDF files")
        
        for pdf_file in pdf_files:
            # Extract category from directory structure
            category = pdf_file.parent.name
            scheme_name = pdf_file.stem
            
            doc = self.process_file(
                str(pdf_file),
                category=category,
                scheme_name=scheme_name
            )
            documents.append(doc)
        
        return documents
