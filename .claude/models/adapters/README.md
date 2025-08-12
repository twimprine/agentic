# Model Adapters Directory

## Overview

The `adapters` directory contains the abstraction layer that enables seamless integration with multiple Large Language Model (LLM) providers. This design pattern implements the Adapter Pattern, allowing the agentic AI system to interact with different LLM APIs through a unified interface. This abstraction is crucial for vendor-agnostic AI systems that need to switch between models based on cost, performance, or capability requirements.

## Architecture Philosophy

In an agentic AI infrastructure, model adapters serve as the bridge between your agent orchestration logic and the underlying LLM providers. This separation of concerns provides several critical benefits:

1. **Provider Independence**: Agents can switch between models without code changes
2. **Failover Capability**: Automatic fallback to alternative models if primary fails
3. **Cost Optimization**: Dynamic model selection based on task requirements
4. **A/B Testing**: Compare model performance without refactoring
5. **Future-Proofing**: Easy integration of new models as they become available

## File Structure and Components

### `base_adapter.py` - Abstract Base Class

This file defines the contract that all model adapters must implement. It serves as the foundation for the entire model integration layer.

#### Key Components:

**ModelType Enum**
```python
class ModelType(Enum):
    CHAT = "chat"           # Conversational models (GPT-4, Claude)
    COMPLETION = "completion" # Text completion models
    EMBEDDING = "embedding"   # Vector embedding models
    VISION = "vision"        # Multimodal models with image understanding
    CODE = "code"            # Specialized code generation models
```

**ModelConfig Dataclass**
- `model_name`: Identifier for the specific model version
- `temperature`: Controls randomness (0.0 = deterministic, 2.0 = very creative)
- `max_tokens`: Maximum length of generated response
- `top_p`: Nucleus sampling parameter for controlling diversity
- `frequency_penalty`: Reduces repetition of frequently used tokens
- `presence_penalty`: Reduces repetition of any tokens that appear
- `stop_sequences`: List of strings that will halt generation
- `seed`: For reproducible outputs (when supported)

**ModelResponse Dataclass**
- `content`: The actual generated text
- `model`: Model identifier used for generation
- `usage`: Token consumption metrics (input/output/total)
- `finish_reason`: Why generation stopped (length/stop_sequence/complete)
- `metadata`: Additional provider-specific information

**Abstract Methods** (must be implemented by all adapters):
- `generate()`: Synchronous text generation
- `generate_stream()`: Streaming text generation for real-time output
- `count_tokens()`: Calculate token usage before API calls
- `embed()`: Generate vector embeddings for semantic search/RAG

**Utility Methods** (inherited by all adapters):
- `validate_config()`: Ensures configuration parameters are valid
- `generate_batch()`: Parallel processing of multiple prompts
- `update_config()`: Runtime configuration updates

### Implementing New Adapters

When adding support for a new LLM provider, create a new file following this pattern:

```python
# openai_adapter.py
from .base_adapter import BaseModelAdapter, ModelResponse
import openai

class OpenAIAdapter(BaseModelAdapter):
    def __init__(self, api_key: str, config: ModelConfig):
        super().__init__(api_key, config)
        self.client = openai.Client(api_key=api_key)
    
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        # Implementation specific to OpenAI's API
        response = await self.client.chat.completions.create(
            model=self.config.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **kwargs
        )
        
        return ModelResponse(
            content=response.choices[0].message.content,
            model=response.model,
            usage={
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            },
            finish_reason=response.choices[0].finish_reason
        )
```

## Integration Patterns

### 1. Direct Usage
```python
adapter = OpenAIAdapter(api_key="...", config=config)
response = await adapter.generate("Explain quantum computing")
```

### 2. Factory Pattern
```python
class ModelAdapterFactory:
    @staticmethod
    def create_adapter(provider: str, config: ModelConfig):
        if provider == "openai":
            return OpenAIAdapter(config=config)
        elif provider == "anthropic":
            return AnthropicAdapter(config=config)
        # ... more providers
```

### 3. Strategy Pattern for Dynamic Selection
```python
class ModelSelector:
    def select_model_for_task(self, task_type: str, context_length: int):
        if task_type == "code" and context_length > 100000:
            return self.adapters["claude-3-opus"]  # Best for long context
        elif task_type == "chat" and context_length < 4000:
            return self.adapters["gpt-3.5-turbo"]  # Cost-effective
        # ... more selection logic
```

## Error Handling and Resilience

Model adapters should implement robust error handling:

1. **Rate Limiting**: Exponential backoff with jitter
2. **Timeout Handling**: Configurable timeouts with graceful degradation
3. **Token Limit Validation**: Pre-flight checks to avoid API errors
4. **Response Validation**: Ensure responses meet expected schema
5. **Fallback Chains**: Automatic failover to alternative models

```python
async def generate_with_fallback(self, prompt: str):
    primary_adapter = self.adapters["gpt-4"]
    fallback_adapter = self.adapters["claude-3-sonnet"]
    
    try:
        return await primary_adapter.generate(prompt)
    except (RateLimitError, TimeoutError) as e:
        logger.warning(f"Primary model failed: {e}, using fallback")
        return await fallback_adapter.generate(prompt)
```

## Performance Considerations

### Token Optimization
- Pre-calculate token counts to avoid exceeding limits
- Implement prompt compression for long contexts
- Cache embeddings for frequently used text

### Latency Reduction
- Use streaming for user-facing interactions
- Implement request batching for bulk operations
- Maintain persistent connections to API endpoints

### Cost Management
- Route simple queries to cheaper models
- Implement token budgets per request type
- Monitor and alert on unusual usage patterns

## Testing Adapters

Each adapter should have comprehensive tests:

1. **Unit Tests**: Mock API responses, test error handling
2. **Integration Tests**: Verify actual API communication
3. **Performance Tests**: Measure latency and throughput
4. **Compatibility Tests**: Ensure adapter interface consistency

```python
# test_adapter.py
import pytest
from adapters.openai_adapter import OpenAIAdapter

@pytest.mark.asyncio
async def test_generate_response():
    adapter = OpenAIAdapter(api_key="test", config=test_config)
    response = await adapter.generate("Test prompt")
    assert response.content
    assert response.usage["total_tokens"] > 0
    assert response.finish_reason in ["stop", "length"]
```

## Security Considerations

1. **API Key Management**: Never hardcode keys, use environment variables or secret managers
2. **Input Sanitization**: Validate and sanitize prompts before sending to APIs
3. **Output Filtering**: Screen responses for sensitive information
4. **Audit Logging**: Track all model interactions for compliance
5. **Rate Limiting**: Implement client-side rate limiting to prevent abuse

## Future Extensibility

The adapter pattern allows for easy extension:

- **Local Model Support**: Integrate Ollama, llama.cpp, or GGML models
- **Specialized Models**: Add domain-specific models (legal, medical, financial)
- **Multi-Modal Support**: Extend for image, audio, and video generation
- **Fine-Tuned Models**: Support for custom fine-tuned model endpoints
- **Model Routing**: Intelligent routing based on query analysis

## Monitoring and Observability

Implement comprehensive monitoring:

```python
class MonitoredAdapter(BaseModelAdapter):
    async def generate(self, prompt: str, **kwargs):
        start_time = time.time()
        
        try:
            response = await super().generate(prompt, **kwargs)
            
            # Log successful generation
            metrics.record_generation(
                model=self.config.model_name,
                latency=time.time() - start_time,
                tokens=response.usage,
                success=True
            )
            
            return response
        except Exception as e:
            # Log failure
            metrics.record_generation(
                model=self.config.model_name,
                latency=time.time() - start_time,
                error=str(e),
                success=False
            )
            raise
```

## Best Practices

1. **Always use async/await** for I/O operations to prevent blocking
2. **Implement circuit breakers** to prevent cascade failures
3. **Version your adapters** to handle API changes gracefully
4. **Document model-specific quirks** and limitations
5. **Maintain a model capability matrix** for informed selection
6. **Use dependency injection** for testability
7. **Implement proper logging** at appropriate verbosity levels
8. **Cache responses** when appropriate (deterministic queries)
9. **Validate responses** against expected schemas
10. **Handle streaming gracefully** with proper cleanup on interruption