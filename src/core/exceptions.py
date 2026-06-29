"""
Custom exceptions for Government Scheme Assistant 2.0
Provides clear error handling and debugging information
"""


class GovSchemeException(Exception):
    """Base exception for Government Scheme Assistant"""
    pass


class ConfigurationError(GovSchemeException):
    """Raised when configuration is invalid or missing"""
    pass


class PDFProcessingError(GovSchemeException):
    """Raised when PDF processing fails"""
    pass


class EmbeddingError(GovSchemeException):
    """Raised when embedding generation fails"""
    pass


class VectorDBError(GovSchemeException):
    """Raised when vector database operations fail"""
    pass


class RetrievalError(GovSchemeException):
    """Raised when document retrieval fails"""
    pass


class LLMError(GovSchemeException):
    """Raised when LLM operations fail"""
    pass


class RAGPipelineError(GovSchemeException):
    """Raised when RAG pipeline encounters errors"""
    pass


class EvaluationError(GovSchemeException):
    """Raised when evaluation fails"""
    pass


class InvalidInputError(GovSchemeException):
    """Raised when input validation fails"""
    pass


class ResourceNotFoundError(GovSchemeException):
    """Raised when required resource is not found"""
    pass
