import asyncio
import json
from typing import Dict, List, Optional, Any, AsyncIterator
from anthropic import AsyncAnthropic
from .base_adapter import BaseModelAdapter, ModelConfig, ModelResponse, ModelType


class AnthropicAdapter(BaseModelAdapter):
    """
    Adapter for Anthropic Claude models including Claude 3 Opus, Sonnet, and Haiku.
    
    This adapter provides a unified interface for interacting with Anthropic's API,
    handling authentication, rate limiting, and response formatting.
    """
    
    def __init__(self, api_key: str, config: Optional[ModelConfig] = None):
        """
        Initialize the Anthropic adapter.
        
        Args:
            api_key: Anthropic API key
            config: Model configuration
        """
        super().__init__(api_key, config)
        self.client = AsyncAnthropic(api_key=api_key)
        self.model_type = ModelType.CHAT
        
        # Map model names to Anthropic model IDs
        self.model_mapping = {
            "claude-3-opus": "claude-3-opus-20240229",
            "claude-3-sonnet": "claude-3-sonnet-20240229",
            "claude-3-haiku": "claude-3-haiku-20240307",
            "claude-2.1": "claude-2.1",
            "claude-2": "claude-2.0",
            "claude-instant": "claude-instant-1.2"
        }
    
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        """
        Generate a response from the Claude model.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional Anthropic-specific parameters
        
        Returns:
            ModelResponse containing the generated text and metadata
        """
        try:
            # Get model name
            model_name = self.model_mapping.get(
                self.config.model_name,
                self.config.model_name
            )
            
            # Prepare messages
            messages = kwargs.get("messages", [])
            if not messages:
                messages = [{"role": "user", "content": prompt}]
            
            # Prepare system prompt
            system_prompt = None
            if hasattr(self.config, "system_prompt") and self.config.system_prompt:
                system_prompt = self.config.system_prompt
            elif kwargs.get("system"):
                system_prompt = kwargs.get("system")
            
            # Make API call
            response = await self.client.messages.create(
                model=model_name,
                messages=messages,
                system=system_prompt,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                stop_sequences=self.config.stop_sequences,
                **self._filter_kwargs(kwargs)
            )
            
            # Extract content
            content = ""
            for block in response.content:
                if block.type == "text":
                    content += block.text
            
            # Build usage dict
            usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens
            }
            
            # Build metadata
            metadata = {
                "model_id": response.model,
                "message_id": response.id,
                "stop_reason": response.stop_reason,
                "stop_sequence": response.stop_sequence
            }
            
            return ModelResponse(
                content=content,
                model=model_name,
                usage=usage,
                finish_reason=response.stop_reason,
                metadata=metadata
            )
            
        except Exception as e:
            raise Exception(f"Anthropic API error: {str(e)}")
    
    async def generate_stream(self, prompt: str, **kwargs) -> AsyncIterator[str]:
        """
        Generate a streaming response from the Claude model.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters
        
        Yields:
            Response chunks as they become available
        """
        try:
            # Get model name
            model_name = self.model_mapping.get(
                self.config.model_name,
                self.config.model_name
            )
            
            # Prepare messages
            messages = kwargs.get("messages", [])
            if not messages:
                messages = [{"role": "user", "content": prompt}]
            
            # Prepare system prompt
            system_prompt = None
            if hasattr(self.config, "system_prompt") and self.config.system_prompt:
                system_prompt = self.config.system_prompt
            elif kwargs.get("system"):
                system_prompt = kwargs.get("system")
            
            # Make streaming API call
            async with self.client.messages.stream(
                model=model_name,
                messages=messages,
                system=system_prompt,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                stop_sequences=self.config.stop_sequences,
                **self._filter_kwargs(kwargs)
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                    
        except Exception as e:
            raise Exception(f"Anthropic streaming error: {str(e)}")
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens for Claude models.
        
        Claude uses a different tokenization than OpenAI, but we can approximate.
        For more accurate counting, use Anthropic's tokenizer.
        
        Args:
            text: Text to count tokens for
        
        Returns:
            Approximate number of tokens
        """
        # Anthropic doesn't provide a public tokenizer yet
        # Using approximation based on character count
        # Claude tokens are roughly 4 characters each
        return len(text) // 4
    
    async def embed(self, text: str) -> List[float]:
        """
        Generate embeddings for text.
        
        Note: Anthropic doesn't currently offer embedding models.
        This method raises NotImplementedError.
        
        Args:
            text: Text to generate embeddings for
        
        Returns:
            Embedding vector
        
        Raises:
            NotImplementedError: Anthropic doesn't support embeddings
        """
        raise NotImplementedError(
            "Anthropic doesn't currently offer embedding models. "
            "Consider using OpenAI or another provider for embeddings."
        )
    
    async def generate_with_vision(
        self, 
        prompt: str, 
        image_data: str,
        image_media_type: str = "image/jpeg",
        **kwargs
    ) -> ModelResponse:
        """
        Generate a response for an image using Claude 3 vision capabilities.
        
        Args:
            prompt: Text prompt
            image_data: Base64 encoded image data
            image_media_type: MIME type of the image
            **kwargs: Additional parameters
        
        Returns:
            ModelResponse with image analysis
        """
        try:
            # Only Claude 3 models support vision
            model_name = self.model_mapping.get(
                self.config.model_name,
                self.config.model_name
            )
            
            if not any(model in model_name for model in ["claude-3-opus", "claude-3-sonnet", "claude-3-haiku"]):
                raise ValueError(f"Model {model_name} doesn't support vision")
            
            # Prepare message with image
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": image_media_type,
                                "data": image_data
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
            
            response = await self.client.messages.create(
                model=model_name,
                messages=messages,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature
            )
            
            # Extract content
            content = ""
            for block in response.content:
                if block.type == "text":
                    content += block.text
            
            usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens
            }
            
            return ModelResponse(
                content=content,
                model=model_name,
                usage=usage,
                finish_reason=response.stop_reason,
                metadata={"vision": True}
            )
            
        except Exception as e:
            raise Exception(f"Anthropic vision error: {str(e)}")
    
    async def generate_with_tools(
        self,
        prompt: str,
        tools: List[Dict],
        **kwargs
    ) -> ModelResponse:
        """
        Generate a response with tool use capability (Claude 3 only).
        
        Args:
            prompt: Input prompt
            tools: List of tool definitions
            **kwargs: Additional parameters
        
        Returns:
            ModelResponse with potential tool calls
        """
        try:
            model_name = self.model_mapping.get(
                self.config.model_name,
                self.config.model_name
            )
            
            messages = [{"role": "user", "content": prompt}]
            
            response = await self.client.messages.create(
                model=model_name,
                messages=messages,
                tools=tools,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature
            )
            
            # Process response
            content = ""
            tool_calls = []
            
            for block in response.content:
                if block.type == "text":
                    content += block.text
                elif block.type == "tool_use":
                    tool_calls.append({
                        "id": block.id,
                        "name": block.name,
                        "input": block.input
                    })
            
            # Format response
            if tool_calls:
                content = json.dumps({"tool_calls": tool_calls})
            
            usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens
            }
            
            return ModelResponse(
                content=content,
                model=model_name,
                usage=usage,
                finish_reason=response.stop_reason,
                metadata={"has_tool_calls": bool(tool_calls)}
            )
            
        except Exception as e:
            raise Exception(f"Anthropic tool use error: {str(e)}")
    
    def _filter_kwargs(self, kwargs: Dict) -> Dict:
        """
        Filter kwargs to only include Anthropic-supported parameters.
        
        Args:
            kwargs: Input keyword arguments
        
        Returns:
            Filtered kwargs
        """
        supported_params = {
            "metadata", "stop_sequences", "stream", "top_k"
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
            "supports_function_calling": False,
            "supports_vision": False,
            "supports_json_mode": False,
            "supports_tools": False,
            "max_context_window": 100000
        }
        
        # Claude 3 models support vision and tools
        if "claude-3" in model_name:
            base_capabilities["supports_vision"] = True
            base_capabilities["supports_tools"] = True
            base_capabilities["max_context_window"] = 200000
        
        # Claude 2.1 has 200K context
        elif "claude-2.1" in model_name:
            base_capabilities["max_context_window"] = 200000
        
        # Claude Instant has smaller context
        elif "claude-instant" in model_name:
            base_capabilities["max_context_window"] = 100000
        
        return base_capabilities
    
    async def health_check(self) -> bool:
        """
        Check if the Anthropic API is accessible.
        
        Returns:
            True if API is healthy
        """
        try:
            # Try a minimal API call
            await self.client.messages.create(
                model="claude-3-haiku-20240307",
                messages=[{"role": "user", "content": "Hi"}],
                max_tokens=1
            )
            return True
        except Exception:
            return False
    
    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Estimate the cost of a request based on token usage.
        
        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
        
        Returns:
            Estimated cost in dollars
        """
        model_name = self.config.model_name
        
        # Pricing per 1M tokens (as of 2024)
        pricing = {
            "claude-3-opus": {"input": 15.0, "output": 75.0},
            "claude-3-sonnet": {"input": 3.0, "output": 15.0},
            "claude-3-haiku": {"input": 0.25, "output": 1.25},
            "claude-2.1": {"input": 8.0, "output": 24.0},
            "claude-2": {"input": 8.0, "output": 24.0},
            "claude-instant": {"input": 0.8, "output": 2.4}
        }
        
        model_key = None
        for key in pricing.keys():
            if key in model_name:
                model_key = key
                break
        
        if not model_key:
            return 0.0
        
        input_cost = (input_tokens / 1_000_000) * pricing[model_key]["input"]
        output_cost = (output_tokens / 1_000_000) * pricing[model_key]["output"]
        
        return input_cost + output_cost