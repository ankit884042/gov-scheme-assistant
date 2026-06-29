"""
LLM Abstraction Layer for Government Scheme Assistant 2.0
Support for local and API-based LLMs
"""

from typing import List, Dict, Optional
from abc import ABC, abstractmethod
from dataclasses import dataclass
import os

from ..core.logger import get_logger
from ..core.exceptions import LLMError


@dataclass
class GeneratedAnswer:
    """LLM Generated answer with metadata"""
    answer: str
    model: str
    tokens_used: Optional[int] = None
    confidence: Optional[float] = None
    metadata: Optional[Dict] = None


class BaseLLM(ABC):
    """Abstract base class for LLM implementations"""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> GeneratedAnswer:
        """Generate text from prompt"""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict:
        """Get model information"""
        pass


class OllamaLLM(BaseLLM):
    """
    Local LLM using Ollama
    
    Purpose:
        - Run open-source models locally
        - Privacy-preserving
        - No API costs
    
    Models:
        - Llama 2, Mistral, Gemma, etc.
    """
    
    def __init__(self,
                 model_name: str = "mistral:7b-instruct",
                 base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url
        self.logger = get_logger(__name__)
        
        try:
            import ollama
            self.client = ollama.Client(host=base_url)
        except ImportError:
            raise LLMError("Ollama not installed. Install with: pip install ollama")
    
    def generate(self,
                prompt: str,
                temperature: float = 0.2,
                top_p: float = 0.9,
                max_tokens: int = 1024,
                **kwargs) -> GeneratedAnswer:
        """
        Generate text using Ollama
        
        Args:
            prompt: Input prompt
            temperature: Generation temperature
            top_p: Top-p sampling parameter
            max_tokens: Maximum tokens
        
        Returns:
            GeneratedAnswer
        """
        try:
            response = self.client.generate(
                model=self.model_name,
                prompt=prompt,
                stream=False,
                options={
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": max_tokens
                }
            )
            
            return GeneratedAnswer(
                answer=response["response"],
                model=self.model_name,
                tokens_used=response.get("eval_count"),
                metadata={"provider": "ollama"}
            )
            
        except Exception as e:
            raise LLMError(f"Ollama generation failed: {e}")
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            "name": self.model_name,
            "provider": "ollama",
            "base_url": self.base_url
        }


class OpenAILLM(BaseLLM):
    """
    OpenAI LLM Backend
    
    Purpose:
        - Access to GPT-4, GPT-3.5-turbo
        - High quality generations
        - Latest models
    
    Requirements:
        - OPENAI_API_KEY environment variable
    """
    
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model_name = model_name
        self.logger = get_logger(__name__)
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise LLMError("OPENAI_API_KEY not set")
        
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key)
        except ImportError:
            raise LLMError("OpenAI library not installed. Install with: pip install openai")
    
    def generate(self,
                prompt: str,
                temperature: float = 0.2,
                top_p: float = 0.9,
                max_tokens: int = 1024,
                **kwargs) -> GeneratedAnswer:
        """
        Generate text using OpenAI
        
        Args:
            prompt: Input prompt
            temperature: Generation temperature
            top_p: Top-p sampling
            max_tokens: Max tokens
        
        Returns:
            GeneratedAnswer
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens
            )
            
            return GeneratedAnswer(
                answer=response.choices[0].message.content,
                model=self.model_name,
                tokens_used=response.usage.total_tokens,
                metadata={"provider": "openai"}
            )
            
        except Exception as e:
            raise LLMError(f"OpenAI generation failed: {e}")
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            "name": self.model_name,
            "provider": "openai"
        }


class OpenRouterLLM(BaseLLM):
    """
    OpenRouter LLM Backend

    Purpose:
        - Access many hosted models (Llama, Gemini, DeepSeek, GPT, etc.)
          through a single OpenAI-compatible API
        - Offloads generation to the cloud (no local GPU/CPU cost)

    Requirements:
        - OPENROUTER_API_KEY environment variable
        - openai python package (pip install openai)

    Model names use the "vendor/model" format, e.g.:
        - "meta-llama/llama-3.3-70b-instruct"
        - "google/gemini-2.0-flash-exp:free"
        - "deepseek/deepseek-chat"
    """

    def __init__(self,
                 model_name: str = "meta-llama/llama-3.3-70b-instruct",
                 base_url: str = None):
        self.model_name = model_name
        self.base_url = base_url or os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.logger = get_logger(__name__)

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise LLMError("OPENROUTER_API_KEY not set")

        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=api_key,
                base_url=self.base_url,
                default_headers={
                    "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501"),
                    "X-Title": os.getenv("OPENROUTER_APP_NAME", "Government Scheme Assistant"),
                },
            )
        except ImportError:
            raise LLMError("OpenAI library not installed. Install with: pip install openai")

    def generate(self,
                prompt: str,
                temperature: float = 0.2,
                top_p: float = 0.9,
                max_tokens: int = 1024,
                **kwargs) -> GeneratedAnswer:
        """
        Generate text using OpenRouter via the OpenAI-compatible API

        Args:
            prompt: Input prompt
            temperature: Generation temperature
            top_p: Top-p sampling
            max_tokens: Max tokens

        Returns:
            GeneratedAnswer
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens
            )

            return GeneratedAnswer(
                answer=response.choices[0].message.content,
                model=self.model_name,
                tokens_used=response.usage.total_tokens if response.usage else None,
                metadata={"provider": "openrouter"}
            )

        except Exception as e:
            raise LLMError(f"OpenRouter generation failed: {e}")

    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            "name": self.model_name,
            "provider": "openrouter",
            "base_url": self.base_url
        }


class LLMFactory:
    """
    Factory for creating LLM instances
    
    Purpose:
        - Centralized LLM creation
        - Support multiple backends
        - Easy model switching
    """
    
    @staticmethod
    def create_llm(model_name: str, provider: str = "auto") -> BaseLLM:
        """
        Create LLM instance
        
        Args:
            model_name: Model name
            provider: Provider (ollama, openai, auto)
        
        Returns:
            LLM instance
        """
        logger = get_logger(__name__)
        
        # Auto-detect provider
        if provider == "auto":
            name_lower = model_name.lower()
            if "/" in model_name:
                # OpenRouter models use the "vendor/model" naming format
                provider = "openrouter"
            elif "gpt" in name_lower:
                provider = "openai"
            else:
                provider = "ollama"
        
        if provider == "ollama":
            return OllamaLLM(model_name)
        elif provider == "openai":
            return OpenAILLM(model_name)
        elif provider == "openrouter":
            return OpenRouterLLM(model_name)
        else:
            raise LLMError(f"Unknown provider: {provider}")


class LLMManager:
    """
    Centralized LLM management
    
    Purpose:
        - Manage multiple LLM instances
        - Simple model switching
        - Caching and batching
    """
    
    def __init__(self, default_model: str = "mistral:7b-instruct"):
        self.default_model = default_model
        self.logger = get_logger(__name__)
        
        self._llms: Dict[str, BaseLLM] = {}
        self._current_llm = None
    
    def load_model(self, model_name: str, provider: str = "auto") -> BaseLLM:
        """Load an LLM model"""
        if model_name not in self._llms:
            llm = LLMFactory.create_llm(model_name, provider)
            self._llms[model_name] = llm
            self.logger.info(f"Loaded model: {model_name}")
        
        return self._llms[model_name]
    
    def set_current_model(self, model_name: str) -> None:
        """Set current model"""
        if model_name not in self._llms:
            self.load_model(model_name)
        
        self._current_llm = self._llms[model_name]
        self.logger.info(f"Current model set to: {model_name}")
    
    def generate(self, prompt: str, **kwargs) -> GeneratedAnswer:
        """Generate using current model"""
        if self._current_llm is None:
            self.set_current_model(self.default_model)
        
        return self._current_llm.generate(prompt, **kwargs)
    
    def get_current_model_name(self) -> str:
        """Get current model name"""
        if self._current_llm is None:
            return self.default_model
        return self._current_llm.model_name


class PromptTemplate:
    """
    Prompt templates for RAG
    
    Purpose:
        - Standardized prompt formats
        - Better answer quality
        - Consistent structure
    """
    
    @staticmethod
    def rag_prompt(query: str, context: str) -> str:
        """RAG prompt template"""
        return f"""You are a helpful assistant for Indian government schemes.

Based on the following context, answer the user's question accurately and concisely.

Context:
{context}

Question: {query}

Answer: """
    
    @staticmethod
    def factuality_check_prompt(statement: str, context: str) -> str:
        """Check if statement is supported by context"""
        return f"""Check if the following statement is supported by the given context.

Statement: {statement}

Context:
{context}

Is the statement supported by the context? Answer with YES or NO followed by explanation."""
    
    @staticmethod
    def question_answering_prompt(question: str, context: str) -> str:
        """QA prompt"""
        return f"""Answer the question based on the provided context. If the answer is not in the context, say "I don't know".

Question: {question}

Context:
{context}

Answer: """
