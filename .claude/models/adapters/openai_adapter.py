import asyncio
import json
from typing import Dict, List, Optional, Any, AsyncIterator
from openai import AsyncOpenAI
from .base_adapter import BaseModelAdapter, ModelConfig, ModelResponse, ModelType


class OpenAIAdapter(BaseModelAdapter):
    """
    Adapter for OpenAI models including GPT-4, GPT-3.5-turbo, and embeddings.
    
    This adapter provides a unified interface for interacting with OpenAI's API,
    handling authentication, rate limiting, and response formatting.
    """
    
    def __init__(self, api_key: str, config: Optional[ModelConfig] = None):
        """
        Initialize the OpenAI adapter.
        
        Args:
            api_key: OpenAI API key
            config: Model configuration
        """
        super().__init__(api_key, config)
        self.client = AsyncOpenAI(api_key=api_key)
        self.model_type = ModelType.CHAT
        
        # Map model names to OpenAI model IDs
        self.model_mapping = {
            "gpt-4": "gpt-4",
            "gpt-4-turbo": "gpt-4-turbo-preview",
            "gpt-3.5": "gpt-3.5-turbo",
            "gpt-3.5-turbo": "gpt-3.5-turbo",
            "embedding": "text-embedding-3-small",
            "embedding-large": "text-embedding-3-large"
        }
    
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        """
        Generate a response from the OpenAI model.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional OpenAI-specific parameters
        
        Returns:
            ModelResponse containing the generated text and metadata
        """
        try:
            # Prepare messages
            messages = kwargs.get("messages", [])
            if not messages:
                messages = [{"role": "user", "content": prompt}]
            
            # Add system message if configured
            if hasattr(self.config, "system_prompt") and self.config.system_prompt:
                messages.insert(0, {"role": "system", "content": self.config.system_prompt})
            
            # Get model name
            model_name = self.model_mapping.get(
                self.config.model_name, 
                self.config.model_name
            )
            
            # Make API call
            response = await self.client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                top_p=self.config.top_p,
                frequency_penalty=self.config.frequency_penalty,
                presence_penalty=self.config.presence_penalty,
                stop=self.config.stop_sequences,
                seed=self.config.seed,
                **self._filter_kwargs(kwargs)
            )
            
            # Extract response
            choice = response.choices[0]
            content = choice.message.content
            
            # Build usage dict
            usage = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
            
            # Build metadata
            metadata = {
                "model_id": response.model,
                "created": response.created,
                "system_fingerprint": getattr(response, "system_fingerprint", None)
            }
            
            return ModelResponse(
                content=content,
                model=model_name,
                usage=usage,
                finish_reason=choice.finish_reason,
                metadata=metadata
            )
            
        except Exception as e:
            raise Exception(f"OpenAI API error: {str(e)}")
    
    async def generate_stream(self, prompt: str, **kwargs) -> AsyncIterator[str]:
        """
        Generate a streaming response from the OpenAI model.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters
        
        Yields:
            Response chunks as they become available
        """
        try:
            # Prepare messages
            messages = kwargs.get("messages", [])
            if not messages:
                messages = [{"role": "user", "content": prompt}]
            
            # Add system message if configured
            if hasattr(self.config, "system_prompt") and self.config.system_prompt:
                messages.insert(0, {"role": "system", "content": self.config.system_prompt})
            
            # Get model name
            model_name = self.model_mapping.get(
                self.config.model_name,
                self.config.model_name
            )
            
            # Make streaming API call
            stream = await self.client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                top_p=self.config.top_p,
                frequency_penalty=self.config.frequency_penalty,
                presence_penalty=self.config.presence_penalty,
                stop=self.config.stop_sequences,
                seed=self.config.seed,
                stream=True,
                **self._filter_kwargs(kwargs)
            )
            
            # Yield chunks
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            raise Exception(f"OpenAI streaming error: {str(e)}")
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens using tiktoken for OpenAI models.
        
        Args:
            text: Text to count tokens for
        
        Returns:
            Number of tokens
        """
        try:
            import tiktoken
            
            # Get appropriate encoding for model
            model_name = self.config.model_name
            if "gpt-4" in model_name:
                encoding = tiktoken.get_encoding("cl100k_base")
            elif "gpt-3.5" in model_name:
                encoding = tiktoken.get_encoding("cl100k_base")
            else:
                encoding = tiktoken.get_encoding("cl100k_base")
            
            return len(encoding.encode(text))
            
        except ImportError:
            # Fallback to approximate counting
            return len(text.split()) * 1.3  # Rough approximation
    
    async def embed(self, text: str) -> List[float]:
        """
        Generate embeddings for text using OpenAI's embedding models.
        
        Args:
            text: Text to generate embeddings for
        
        Returns:
            Embedding vector
        """
        try:
            model_name = self.model_mapping.get("embedding", "text-embedding-3-small")
            
            response = await self.client.embeddings.create(
                model=model_name,
                input=text
            )
            
            return response.data[0].embedding
            
        except Exception as e:
            raise Exception(f"OpenAI embedding error: {str(e)}")
    
    async def generate_with_functions(
        self, 
        prompt: str, 
        functions: List[Dict],
        **kwargs
    ) -> ModelResponse:
        """
        Generate a response with function calling capability.
        
        Args:
            prompt: Input prompt
            functions: List of function definitions
            **kwargs: Additional parameters
        
        Returns:
            ModelResponse with potential function calls
        """
        try:
            messages = [{"role": "user", "content": prompt}]
            
            # Get model name
            model_name = self.model_mapping.get(
                self.config.model_name,
                self.config.model_name
            )
            
            response = await self.client.chat.completions.create(
                model=model_name,
                messages=messages,
                functions=functions,
                function_call=kwargs.get("function_call", "auto"),
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            
            choice = response.choices[0]
            
            # Check if function was called
            if choice.message.function_call:
                content = json.dumps({
                    "function_call": {
                        "name": choice.message.function_call.name,
                        "arguments": json.loads(choice.message.function_call.arguments)
                    }
                })
            else:
                content = choice.message.content
            
            usage = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
            
            return ModelResponse(
                content=content,
                model=model_name,
                usage=usage,
                finish_reason=choice.finish_reason,
                metadata={"has_function_call": bool(choice.message.function_call)}
            )
            
        except Exception as e:
            raise Exception(f"OpenAI function calling error: {str(e)}")
    
    async def generate_with_vision(self, prompt: str, image_url: str, **kwargs) -> ModelResponse:
        """
        Generate a response for an image using GPT-4 Vision.
        
        Args:
            prompt: Text prompt
            image_url: URL of the image to analyze
            **kwargs: Additional parameters
        
        Returns:
            ModelResponse with image analysis
        """
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}}
                    ]
                }
            ]
            
            response = await self.client.chat.completions.create(
                model="gpt-4-vision-preview",
                messages=messages,
                max_tokens=self.config.max_tokens
            )
            
            choice = response.choices[0]
            
            usage = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
            
            return ModelResponse(
                content=choice.message.content,
                model="gpt-4-vision-preview",
                usage=usage,
                finish_reason=choice.finish_reason,
                metadata={"vision": True}
            )
            
        except Exception as e:
            raise Exception(f"OpenAI vision error: {str(e)}")
    
    def _filter_kwargs(self, kwargs: Dict) -> Dict:
        """
        Filter kwargs to only include OpenAI-supported parameters.
        
        Args:
            kwargs: Input keyword arguments
        
        Returns:
            Filtered kwargs
        """
        supported_params = {
            "response_format", "tools", "tool_choice", "user",
            "logit_bias", "logprobs", "top_logprobs", "n"
        }
        
        return {k: v for k, v in kwargs.items() if k in supported_params}
    
    def get_capabilities(self) -> Dict[str, Any]:
        """
        Get the capabilities of the current model.
        
        Returns:
            Dictionary of model capabilities
        """
        model_name = self.config.model_name
        
        base_capabilities = {
            "supports_streaming": True,
            "supports_function_calling": True,
            "supports_vision": False,
            "supports_json_mode": True,
            "max_context_window": 4096
        }
        
        # Model-specific capabilities
        if "gpt-4" in model_name:
            base_capabilities["max_context_window"] = 8192
            if "turbo" in model_name:
                base_capabilities["max_context_window"] = 128000
            if "vision" in model_name:
                base_capabilities["supports_vision"] = True
        elif "gpt-3.5" in model_name:
            base_capabilities["max_context_window"] = 16385
        
        return base_capabilities
    
    async def health_check(self) -> bool:
        """
        Check if the OpenAI API is accessible.
        
        Returns:
            True if API is healthy
        """
        try:
            # Try to list models as a health check
            await self.client.models.list()
            return True
        except Exception:
            return False