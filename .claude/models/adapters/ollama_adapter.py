import asyncio
import aiohttp
import json
from typing import Dict, List, Optional, Any, AsyncIterator
from .base_adapter import BaseModelAdapter, ModelConfig, ModelResponse, ModelType


class OllamaAdapter(BaseModelAdapter):
    """
    Adapter for Ollama local models including LLaMA, Mistral, and other open-source models.
    
    This adapter provides a unified interface for interacting with locally hosted models
    through Ollama, handling API communication and response formatting.
    """
    
    def __init__(self, endpoint: str = "http://localhost:11434", config: Optional[ModelConfig] = None):
        """
        Initialize the Ollama adapter.
        
        Args:
            endpoint: Ollama API endpoint URL
            config: Model configuration
        """
        super().__init__(None, config)
        self.endpoint = endpoint.rstrip("/")
        self.model_type = ModelType.CHAT
        
        # Map common model names to Ollama model tags
        self.model_mapping = {
            "llama3": "llama3.1:latest",
            "llama3.1": "llama3.1:latest",
            "llama3.1-8b": "llama3.1:8b",
            "llama3.1-70b": "llama3.1:70b",
            "llama2": "llama2:latest",
            "mistral": "mistral:latest",
            "mixtral": "mixtral:8x7b",
            "codellama": "codellama:latest",
            "phi": "phi3:latest",
            "gemma": "gemma:latest",
            "qwen": "qwen:latest"
        }
        
        # Session for connection pooling
        self.session = None
    
    async def _ensure_session(self):
        """Ensure aiohttp session exists."""
        if self.session is None:
            self.session = aiohttp.ClientSession()
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self._ensure_session()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        """
        Generate a response from the Ollama model.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional Ollama-specific parameters
        
        Returns:
            ModelResponse containing the generated text and metadata
        """
        await self._ensure_session()
        
        try:
            # Get model name
            model_name = self.model_mapping.get(
                self.config.model_name,
                self.config.model_name
            )
            
            # Prepare request payload
            payload = {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                    "num_predict": self.config.max_tokens,
                    "stop": self.config.stop_sequences or [],
                    "seed": self.config.seed
                }
            }
            
            # Add system prompt if configured
            if hasattr(self.config, "system_prompt") and self.config.system_prompt:
                payload["system"] = self.config.system_prompt
            
            # Add additional options from kwargs
            if "options" in kwargs:
                payload["options"].update(kwargs["options"])
            
            # Handle chat format if messages are provided
            if "messages" in kwargs:
                payload["messages"] = kwargs["messages"]
                del payload["prompt"]
                endpoint_url = f"{self.endpoint}/api/chat"
            else:
                endpoint_url = f"{self.endpoint}/api/generate"
            
            # Make API call
            async with self.session.post(endpoint_url, json=payload) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"Ollama API error: {response.status} - {error_text}")
                
                result = await response.json()
            
            # Extract response based on endpoint type
            if "messages" in kwargs:
                content = result.get("message", {}).get("content", "")
            else:
                content = result.get("response", "")
            
            # Build usage dict (Ollama provides limited token info)
            usage = {
                "input_tokens": len(prompt.split()) * 1.3,  # Approximation
                "output_tokens": len(content.split()) * 1.3,  # Approximation
                "total_tokens": 0
            }
            
            # Add actual token counts if available
            if "prompt_eval_count" in result:
                usage["input_tokens"] = result["prompt_eval_count"]
            if "eval_count" in result:
                usage["output_tokens"] = result["eval_count"]
            
            usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
            
            # Build metadata
            metadata = {
                "model": result.get("model", model_name),
                "created_at": result.get("created_at"),
                "done": result.get("done", True),
                "total_duration": result.get("total_duration"),
                "load_duration": result.get("load_duration"),
                "prompt_eval_duration": result.get("prompt_eval_duration"),
                "eval_duration": result.get("eval_duration")
            }
            
            return ModelResponse(
                content=content,
                model=model_name,
                usage=usage,
                finish_reason="stop" if result.get("done") else "length",
                metadata=metadata
            )
            
        except Exception as e:
            raise Exception(f"Ollama API error: {str(e)}")
    
    async def generate_stream(self, prompt: str, **kwargs) -> AsyncIterator[str]:
        """
        Generate a streaming response from the Ollama model.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters
        
        Yields:
            Response chunks as they become available
        """
        await self._ensure_session()
        
        try:
            # Get model name
            model_name = self.model_mapping.get(
                self.config.model_name,
                self.config.model_name
            )
            
            # Prepare request payload
            payload = {
                "model": model_name,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                    "num_predict": self.config.max_tokens,
                    "stop": self.config.stop_sequences or [],
                    "seed": self.config.seed
                }
            }
            
            # Add system prompt if configured
            if hasattr(self.config, "system_prompt") and self.config.system_prompt:
                payload["system"] = self.config.system_prompt
            
            # Handle chat format if messages are provided
            if "messages" in kwargs:
                payload["messages"] = kwargs["messages"]
                del payload["prompt"]
                endpoint_url = f"{self.endpoint}/api/chat"
            else:
                endpoint_url = f"{self.endpoint}/api/generate"
            
            # Make streaming API call
            async with self.session.post(endpoint_url, json=payload) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"Ollama API error: {response.status} - {error_text}")
                
                # Read streaming response
                async for line in response.content:
                    if line:
                        try:
                            chunk = json.loads(line)
                            if "messages" in kwargs:
                                content = chunk.get("message", {}).get("content", "")
                            else:
                                content = chunk.get("response", "")
                            
                            if content:
                                yield content
                            
                            if chunk.get("done", False):
                                break
                        except json.JSONDecodeError:
                            continue
                            
        except Exception as e:
            raise Exception(f"Ollama streaming error: {str(e)}")
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens for Ollama models.
        
        This is an approximation as different models use different tokenizers.
        
        Args:
            text: Text to count tokens for
        
        Returns:
            Approximate number of tokens
        """
        # Rough approximation: 1 token ≈ 4 characters for most models
        # This varies significantly between models
        return len(text) // 4
    
    async def embed(self, text: str) -> List[float]:
        """
        Generate embeddings for text using Ollama embedding models.
        
        Args:
            text: Text to generate embeddings for
        
        Returns:
            Embedding vector
        """
        await self._ensure_session()
        
        try:
            # Use specific embedding model or default model
            model_name = self.config.model_name
            if "embed" not in model_name:
                # Try to use an embedding variant if available
                model_name = f"{model_name}:embed"
            
            payload = {
                "model": model_name,
                "prompt": text
            }
            
            async with self.session.post(f"{self.endpoint}/api/embeddings", json=payload) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"Ollama embedding error: {response.status} - {error_text}")
                
                result = await response.json()
            
            return result.get("embedding", [])
            
        except Exception as e:
            raise Exception(f"Ollama embedding error: {str(e)}")
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """
        List all available models in Ollama.
        
        Returns:
            List of available models with their information
        """
        await self._ensure_session()
        
        try:
            async with self.session.get(f"{self.endpoint}/api/tags") as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"Ollama API error: {response.status} - {error_text}")
                
                result = await response.json()
            
            return result.get("models", [])
            
        except Exception as e:
            raise Exception(f"Ollama list models error: {str(e)}")
    
    async def pull_model(self, model_name: str) -> bool:
        """
        Pull a model from Ollama registry.
        
        Args:
            model_name: Name of the model to pull
        
        Returns:
            True if successful
        """
        await self._ensure_session()
        
        try:
            payload = {"name": model_name, "stream": False}
            
            async with self.session.post(f"{self.endpoint}/api/pull", json=payload) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"Ollama pull error: {response.status} - {error_text}")
                
                result = await response.json()
            
            return result.get("status") == "success"
            
        except Exception as e:
            raise Exception(f"Ollama pull model error: {str(e)}")
    
    async def delete_model(self, model_name: str) -> bool:
        """
        Delete a model from Ollama.
        
        Args:
            model_name: Name of the model to delete
        
        Returns:
            True if successful
        """
        await self._ensure_session()
        
        try:
            payload = {"name": model_name}
            
            async with self.session.delete(f"{self.endpoint}/api/delete", json=payload) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"Ollama delete error: {response.status} - {error_text}")
            
            return True
            
        except Exception as e:
            raise Exception(f"Ollama delete model error: {str(e)}")
    
    def get_capabilities(self) -> Dict[str, Any]:
        """
        Get the capabilities of the current model.
        
        Returns:
            Dictionary of model capabilities
        """
        model_name = self.config.model_name
        
        base_capabilities = {
            "supports_streaming": True,
            "supports_function_calling": False,
            "supports_vision": False,
            "supports_json_mode": False,
            "max_context_window": 4096,
            "is_local": True,
            "requires_gpu": False
        }
        
        # Model-specific capabilities
        if "llama3.1" in model_name:
            base_capabilities["max_context_window"] = 128000
            if "70b" in model_name:
                base_capabilities["requires_gpu"] = True
        elif "llama2" in model_name:
            base_capabilities["max_context_window"] = 4096
        elif "mixtral" in model_name:
            base_capabilities["max_context_window"] = 32768
            base_capabilities["requires_gpu"] = True
        elif "codellama" in model_name:
            base_capabilities["max_context_window"] = 16384
        elif "gemma" in model_name:
            base_capabilities["max_context_window"] = 8192
        
        # Some models support vision
        if "llava" in model_name or "bakllava" in model_name:
            base_capabilities["supports_vision"] = True
        
        return base_capabilities
    
    async def health_check(self) -> bool:
        """
        Check if the Ollama API is accessible.
        
        Returns:
            True if API is healthy
        """
        await self._ensure_session()
        
        try:
            async with self.session.get(f"{self.endpoint}/api/tags") as response:
                return response.status == 200
        except Exception:
            return False
    
    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Estimate the cost of a request.
        
        For Ollama (local models), the cost is always 0.
        
        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
        
        Returns:
            0.0 (local models are free to run)
        """
        return 0.0