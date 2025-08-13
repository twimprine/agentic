# Agentic AI System - API Reference

## Table of Contents
1. [BaseModelAdapter](#basemodeladapter)
2. [ModelConfig](#modelconfig)
3. [ResponseParser](#responseparser)
4. [TokenManager](#tokenmanager)
5. [ModelEvaluator](#modelevaluator)
6. [Adapter Implementations](#adapter-implementations)
7. [Utility Functions](#utility-functions)
8. [Configuration Schemas](#configuration-schemas)

---

## BaseModelAdapter

Base abstract class for all model adapters. Provides a unified interface for interacting with different LLM providers.

### Class Definition

```python
from models.adapters.base_adapter import BaseModelAdapter, ModelConfig, ModelResponse
```

### Constructor

```python
BaseModelAdapter(api_key: Optional[str] = None, config: Optional[ModelConfig] = None)
```

**Parameters:**
- `api_key` (str, optional): API key for the model provider
- `config` (ModelConfig, optional): Configuration object for the model

### Methods

#### generate

```python
async def generate(self, prompt: str, **kwargs) -> ModelResponse
```

Generate a response from the model.

**Parameters:**
- `prompt` (str): The input prompt
- `**kwargs`: Additional provider-specific parameters

**Returns:**
- `ModelResponse`: Response object containing the generated text and metadata

**Example:**
```python
adapter = OpenAIAdapter(api_key="sk-...")
response = await adapter.generate("Explain quantum computing")
print(response.content)
```

#### generate_stream

```python
async def generate_stream(self, prompt: str, **kwargs) -> AsyncIterator[str]
```

Generate a streaming response from the model.

**Parameters:**
- `prompt` (str): The input prompt
- `**kwargs`: Additional provider-specific parameters

**Returns:**
- `AsyncIterator[str]`: Async iterator yielding response chunks

**Example:**
```python
async for chunk in adapter.generate_stream("Write a story"):
    print(chunk, end="")
```

#### count_tokens

```python
def count_tokens(self, text: str) -> int
```

Count the number of tokens in a text string.

**Parameters:**
- `text` (str): Text to count tokens for

**Returns:**
- `int`: Number of tokens

**Example:**
```python
token_count = adapter.count_tokens("Hello, world!")
print(f"Token count: {token_count}")
```

#### embed

```python
async def embed(self, text: str) -> List[float]
```

Generate embeddings for the given text.

**Parameters:**
- `text` (str): Text to generate embeddings for

**Returns:**
- `List[float]`: Embedding vector

**Example:**
```python
embeddings = await adapter.embed("Machine learning concepts")
```

#### generate_batch

```python
async def generate_batch(self, prompts: List[str], **kwargs) -> List[ModelResponse]
```

Generate responses for multiple prompts concurrently.

**Parameters:**
- `prompts` (List[str]): List of prompts
- `**kwargs`: Additional parameters

**Returns:**
- `List[ModelResponse]`: List of responses

**Example:**
```python
prompts = ["Question 1", "Question 2", "Question 3"]
responses = await adapter.generate_batch(prompts)
```

#### validate_config

```python
def validate_config(self) -> bool
```

Validate the model configuration.

**Returns:**
- `bool`: True if configuration is valid

**Raises:**
- `ValueError`: If configuration is invalid

#### update_config

```python
def update_config(self, **kwargs) -> None
```

Update model configuration parameters.

**Parameters:**
- `**kwargs`: Configuration parameters to update

**Example:**
```python
adapter.update_config(temperature=0.5, max_tokens=1000)
```

---

## ModelConfig

Configuration dataclass for model parameters.

### Class Definition

```python
@dataclass
class ModelConfig:
    model_name: str
    temperature: float = 0.7
    max_tokens: int = 2048
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop_sequences: Optional[List[str]] = None
    seed: Optional[int] = None
```

### Attributes

- `model_name` (str): Name of the model to use
- `temperature` (float): Sampling temperature (0.0 to 2.0)
- `max_tokens` (int): Maximum number of tokens to generate
- `top_p` (float): Nucleus sampling parameter
- `frequency_penalty` (float): Penalty for token frequency
- `presence_penalty` (float): Penalty for token presence
- `stop_sequences` (List[str], optional): Sequences that stop generation
- `seed` (int, optional): Random seed for reproducibility

### Example Usage

```python
config = ModelConfig(
    model_name="gpt-4",
    temperature=0.3,
    max_tokens=1000,
    stop_sequences=["###", "END"]
)
```

---

## ModelResponse

Response dataclass containing model output and metadata.

### Class Definition

```python
@dataclass
class ModelResponse:
    content: str
    model: str
    usage: Dict[str, int]
    finish_reason: str
    metadata: Optional[Dict[str, Any]] = None
```

### Attributes

- `content` (str): Generated text content
- `model` (str): Model used for generation
- `usage` (Dict[str, int]): Token usage statistics
- `finish_reason` (str): Reason for completion (e.g., "stop", "length")
- `metadata` (Dict[str, Any], optional): Additional metadata

### Example

```python
response = ModelResponse(
    content="Generated text here",
    model="gpt-4",
    usage={"input_tokens": 50, "output_tokens": 100},
    finish_reason="stop",
    metadata={"latency_ms": 1250}
)
```

---

## ResponseParser

Utility class for parsing and extracting structured information from LLM responses.

### Class Definition

```python
from models.utils.response_parser import ResponseParser, OutputFormat, ParsedResponse
```

### Constructor

```python
ResponseParser()
```

### Methods

#### parse

```python
def parse(self, response: str, expected_format: Optional[OutputFormat] = None) -> ParsedResponse
```

Parse a response string into structured format.

**Parameters:**
- `response` (str): Response text to parse
- `expected_format` (OutputFormat, optional): Expected format of the response

**Returns:**
- `ParsedResponse`: Parsed response object

**Example:**
```python
parser = ResponseParser()
result = parser.parse(llm_response, OutputFormat.JSON)
print(f"Format: {result.format}")
print(f"Content: {result.content}")
```

#### extract_function_calls

```python
def extract_function_calls(self, text: str) -> List[Dict]
```

Extract function calls from response text.

**Parameters:**
- `text` (str): Text containing function calls

**Returns:**
- `List[Dict]`: List of function calls with names and arguments

**Example:**
```python
text = "function: search(query='machine learning', limit=10)"
calls = parser.extract_function_calls(text)
# [{"function": "search", "arguments": {"query": "machine learning", "limit": "10"}}]
```

### OutputFormat Enum

```python
class OutputFormat(Enum):
    TEXT = "text"
    JSON = "json"
    MARKDOWN = "markdown"
    CODE = "code"
    STRUCTURED = "structured"
```

### ParsedResponse

```python
@dataclass
class ParsedResponse:
    content: Any
    format: OutputFormat
    metadata: Optional[Dict] = None
    confidence: float = 1.0
```

---

## TokenManager

Manages token counting, cost estimation, and text splitting for different models.

### Class Definition

```python
from models.utils.tokenizer import TokenManager
```

### Constructor

```python
TokenManager()
```

### Methods

#### count_tokens

```python
def count_tokens(self, text: str, model: str = "gpt-4") -> int
```

Count tokens in text for a specific model.

**Parameters:**
- `text` (str): Text to count tokens for
- `model` (str): Model name for tokenization

**Returns:**
- `int`: Number of tokens

**Example:**
```python
manager = TokenManager()
tokens = manager.count_tokens("Hello world", "gpt-4")
```

#### count_messages_tokens

```python
def count_messages_tokens(self, messages: List[Dict], model: str = "gpt-4") -> int
```

Count tokens in a list of messages.

**Parameters:**
- `messages` (List[Dict]): List of message dictionaries
- `model` (str): Model name

**Returns:**
- `int`: Total token count

**Example:**
```python
messages = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!"}
]
tokens = manager.count_messages_tokens(messages, "gpt-4")
```

#### truncate_to_tokens

```python
def truncate_to_tokens(self, text: str, max_tokens: int, model: str = "gpt-4") -> str
```

Truncate text to fit within token limit.

**Parameters:**
- `text` (str): Text to truncate
- `max_tokens` (int): Maximum number of tokens
- `model` (str): Model name

**Returns:**
- `str`: Truncated text

**Example:**
```python
truncated = manager.truncate_to_tokens(long_text, 1000, "gpt-4")
```

#### split_text_by_tokens

```python
def split_text_by_tokens(
    self, 
    text: str, 
    chunk_size: int, 
    overlap: int = 0, 
    model: str = "gpt-4"
) -> List[str]
```

Split text into chunks based on token count.

**Parameters:**
- `text` (str): Text to split
- `chunk_size` (int): Size of each chunk in tokens
- `overlap` (int): Number of overlapping tokens
- `model` (str): Model name

**Returns:**
- `List[str]`: List of text chunks

**Example:**
```python
chunks = manager.split_text_by_tokens(
    long_document, 
    chunk_size=2000, 
    overlap=200, 
    model="gpt-4"
)
```

#### estimate_cost

```python
def estimate_cost(self, input_tokens: int, output_tokens: int, model: str) -> float
```

Estimate the cost of a model call.

**Parameters:**
- `input_tokens` (int): Number of input tokens
- `output_tokens` (int): Number of output tokens
- `model` (str): Model name

**Returns:**
- `float`: Estimated cost in dollars

**Example:**
```python
cost = manager.estimate_cost(1000, 500, "gpt-4")
print(f"Estimated cost: ${cost:.4f}")
```

#### fits_in_context

```python
def fits_in_context(self, text: str, model: str, buffer: int = 100) -> bool
```

Check if text fits within model's context window.

**Parameters:**
- `text` (str): Text to check
- `model` (str): Model name
- `buffer` (int): Safety buffer in tokens

**Returns:**
- `bool`: True if text fits

**Example:**
```python
if manager.fits_in_context(prompt, "gpt-4", buffer=200):
    response = await adapter.generate(prompt)
```

---

## ModelEvaluator

Evaluates model performance and tracks metrics.

### Class Definition

```python
from models.evaluation.metrics import ModelEvaluator, EvaluationResult
```

### Constructor

```python
ModelEvaluator()
```

### Methods

#### measure_latency

```python
def measure_latency(self, func: Callable, *args, **kwargs) -> Tuple[Any, float]
```

Measure the latency of a function call.

**Parameters:**
- `func` (Callable): Function to measure
- `*args`: Function arguments
- `**kwargs`: Function keyword arguments

**Returns:**
- `Tuple[Any, float]`: Function result and latency in milliseconds

**Example:**
```python
evaluator = ModelEvaluator()
response, latency_ms = evaluator.measure_latency(
    adapter.generate, 
    "Test prompt"
)
```

#### evaluate_response_quality

```python
def evaluate_response_quality(
    self, 
    response: str, 
    expected: Optional[str] = None, 
    criteria: Optional[Dict] = None
) -> float
```

Evaluate the quality of a response.

**Parameters:**
- `response` (str): Response to evaluate
- `expected` (str, optional): Expected response for comparison
- `criteria` (Dict, optional): Evaluation criteria

**Returns:**
- `float`: Quality score (0.0 to 1.0)

**Example:**
```python
criteria = {
    "min_length": 100,
    "required_keywords": ["machine", "learning"],
    "format": "json"
}
score = evaluator.evaluate_response_quality(response, criteria=criteria)
```

#### calculate_metrics

```python
def calculate_metrics(self, results: List[EvaluationResult]) -> Dict
```

Calculate aggregate metrics from evaluation results.

**Parameters:**
- `results` (List[EvaluationResult]): List of evaluation results

**Returns:**
- `Dict`: Calculated metrics

**Example:**
```python
metrics = evaluator.calculate_metrics(evaluator.results)
print(f"Success rate: {metrics['success_rate']:.2%}")
print(f"Average latency: {metrics['average_latency_ms']:.0f}ms")
```

#### run_benchmark

```python
async def run_benchmark(
    self, 
    models: List[str], 
    test_cases: List[Dict], 
    adapter_factory: Callable
) -> Dict
```

Run benchmarks across multiple models.

**Parameters:**
- `models` (List[str]): List of model names
- `test_cases` (List[Dict]): Test cases to run
- `adapter_factory` (Callable): Factory function to create adapters

**Returns:**
- `Dict`: Benchmark results

**Example:**
```python
test_cases = [
    {"prompt": "Test 1", "expected": "Answer 1"},
    {"prompt": "Test 2", "expected": "Answer 2"}
]
results = await evaluator.run_benchmark(
    ["gpt-4", "claude-3-opus"],
    test_cases,
    create_adapter
)
```

#### compare_models

```python
def compare_models(self, models: List[str]) -> Dict
```

Compare performance across models.

**Parameters:**
- `models` (List[str]): Models to compare

**Returns:**
- `Dict`: Comparison results with winner

**Example:**
```python
comparison = evaluator.compare_models(["gpt-4", "claude-3-opus"])
print(f"Winner: {comparison['winner']}")
```

#### export_results

```python
def export_results(self, filepath: str) -> None
```

Export evaluation results to JSON file.

**Parameters:**
- `filepath` (str): Path to save results

**Example:**
```python
evaluator.export_results("evaluation_results.json")
```

### EvaluationResult

```python
@dataclass
class EvaluationResult:
    model: str
    task_type: str
    latency_ms: float
    tokens_input: int
    tokens_output: int
    cost: float
    success: bool
    quality_score: Optional[float] = None
    error: Optional[str] = None
    timestamp: str = None
```

---

## Adapter Implementations

### OpenAIAdapter

Implementation for OpenAI models (GPT-4, GPT-3.5, etc.).

```python
from models.adapters.openai_adapter import OpenAIAdapter

class OpenAIAdapter(BaseModelAdapter):
    def __init__(self, api_key: str, config: Optional[ModelConfig] = None):
        super().__init__(api_key, config)
        self.client = OpenAI(api_key=api_key)
    
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        # OpenAI-specific implementation
        pass
```

**Example Usage:**
```python
adapter = OpenAIAdapter(
    api_key="sk-...",
    config=ModelConfig(model_name="gpt-4", temperature=0.7)
)
response = await adapter.generate("Explain neural networks")
```

### AnthropicAdapter

Implementation for Anthropic Claude models.

```python
from models.adapters.anthropic_adapter import AnthropicAdapter

class AnthropicAdapter(BaseModelAdapter):
    def __init__(self, api_key: str, config: Optional[ModelConfig] = None):
        super().__init__(api_key, config)
        self.client = Anthropic(api_key=api_key)
    
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        # Anthropic-specific implementation
        pass
```

**Example Usage:**
```python
adapter = AnthropicAdapter(
    api_key="sk-ant-...",
    config=ModelConfig(model_name="claude-3-opus-20240229")
)
response = await adapter.generate("Write a poem about AI")
```

### OllamaAdapter

Implementation for local Ollama models.

```python
from models.adapters.ollama_adapter import OllamaAdapter

class OllamaAdapter(BaseModelAdapter):
    def __init__(self, endpoint: str = "http://localhost:11434", 
                 config: Optional[ModelConfig] = None):
        super().__init__(None, config)
        self.endpoint = endpoint
    
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        # Ollama-specific implementation
        pass
```

**Example Usage:**
```python
adapter = OllamaAdapter(
    endpoint="http://localhost:11434",
    config=ModelConfig(model_name="llama3.1:8b")
)
response = await adapter.generate("Explain containerization")
```

---

## Utility Functions

### Rate Limiter

```python
from models.utils.rate_limiter import RateLimiter

class RateLimiter:
    def __init__(self, requests_per_minute: int, tokens_per_minute: int):
        self.rpm_limit = requests_per_minute
        self.tpm_limit = tokens_per_minute
    
    async def acquire(self, tokens: int = 0) -> None:
        # Wait if necessary to respect rate limits
        pass
```

**Example:**
```python
limiter = RateLimiter(requests_per_minute=60, tokens_per_minute=90000)
await limiter.acquire(tokens=500)
response = await adapter.generate(prompt)
```

### Error Handler

```python
from models.utils.error_handler import ErrorHandler, RetryConfig

class ErrorHandler:
    def __init__(self, config: RetryConfig):
        self.config = config
    
    async def with_retry(self, func: Callable, *args, **kwargs) -> Any:
        # Execute with exponential backoff retry
        pass
```

**Example:**
```python
handler = ErrorHandler(
    RetryConfig(max_attempts=3, base_delay=1.0, max_delay=10.0)
)
response = await handler.with_retry(adapter.generate, prompt)
```

### Cache Manager

```python
from models.utils.cache_manager import CacheManager

class CacheManager:
    def __init__(self, ttl: int = 3600):
        self.ttl = ttl
        self.cache = {}
    
    async def get_or_compute(self, key: str, func: Callable) -> Any:
        # Return cached value or compute and cache
        pass
```

**Example:**
```python
cache = CacheManager(ttl=3600)
response = await cache.get_or_compute(
    f"prompt:{prompt_hash}",
    lambda: adapter.generate(prompt)
)
```

---

## Configuration Schemas

### Model Registry Schema

```json
{
  "models": {
    "<model_name>": {
      "provider": "string",
      "type": ["array", "of", "types"],
      "context_window": "integer",
      "max_output": "integer",
      "cost_per_1k_input": "float",
      "cost_per_1k_output": "float",
      "capabilities": ["array", "of", "capabilities"],
      "latency": "string",
      "quality": "string"
    }
  },
  "providers": {
    "<provider_name>": {
      "endpoint": "string",
      "auth_type": "string",
      "rate_limits": {
        "requests_per_minute": "integer",
        "tokens_per_minute": "integer"
      }
    }
  }
}
```

### System Prompts Schema

```json
{
  "<agent_type>": {
    "role": "system|user|assistant",
    "content": "string"
  }
}
```

### Chain of Thought Schema

```yaml
<pattern_name>:
  template: |
    Template string with {placeholders}
  variables:
    - placeholder1
    - placeholder2
```

### Base Model Config Schema

```yaml
<config_name>:
  temperature: float
  max_tokens: integer
  top_p: float
  frequency_penalty: float
  presence_penalty: float
  stop_sequences:
    - string
    - string
```

---

## Error Handling

### Common Exceptions

```python
class ModelError(Exception):
    """Base exception for model-related errors"""
    pass

class ModelUnavailable(ModelError):
    """Raised when model is unavailable"""
    pass

class RateLimitExceeded(ModelError):
    """Raised when rate limit is exceeded"""
    pass

class TokenLimitExceeded(ModelError):
    """Raised when token limit is exceeded"""
    pass

class InvalidConfiguration(ModelError):
    """Raised when configuration is invalid"""
    pass
```

### Error Handling Example

```python
try:
    response = await adapter.generate(prompt)
except RateLimitExceeded as e:
    print(f"Rate limit exceeded: {e}")
    await asyncio.sleep(60)
    response = await adapter.generate(prompt)
except ModelUnavailable as e:
    print(f"Model unavailable: {e}")
    # Use fallback model
    fallback_adapter = get_fallback_adapter()
    response = await fallback_adapter.generate(prompt)
except Exception as e:
    print(f"Unexpected error: {e}")
    raise
```

---

## Complete Usage Example

```python
import asyncio
from models.adapters import AdapterFactory
from models.utils.tokenizer import TokenManager
from models.utils.response_parser import ResponseParser, OutputFormat
from models.evaluation.metrics import ModelEvaluator, EvaluationResult

async def main():
    # Initialize components
    adapter = AdapterFactory.create(
        provider="openai",
        api_key="sk-...",
        config=ModelConfig(
            model_name="gpt-4",
            temperature=0.7,
            max_tokens=2000
        )
    )
    
    token_manager = TokenManager()
    parser = ResponseParser()
    evaluator = ModelEvaluator()
    
    # Prepare prompt
    prompt = "Generate a JSON object with user information"
    
    # Check token count and estimate cost
    input_tokens = token_manager.count_tokens(prompt, "gpt-4")
    estimated_cost = token_manager.estimate_cost(
        input_tokens, 
        500,  # estimated output
        "gpt-4"
    )
    
    print(f"Input tokens: {input_tokens}")
    print(f"Estimated cost: ${estimated_cost:.4f}")
    
    # Generate response with latency measurement
    response, latency_ms = evaluator.measure_latency(
        adapter.generate,
        prompt
    )
    
    # Parse response
    parsed = parser.parse(response.content, OutputFormat.JSON)
    
    # Evaluate quality
    quality_score = evaluator.evaluate_response_quality(
        response.content,
        criteria={
            "format": "json",
            "min_length": 50,
            "required_keywords": ["name", "email", "id"]
        }
    )
    
    # Record evaluation
    result = EvaluationResult(
        model="gpt-4",
        task_type="json_generation",
        latency_ms=latency_ms,
        tokens_input=input_tokens,
        tokens_output=response.usage["output_tokens"],
        cost=estimated_cost,
        success=True,
        quality_score=quality_score
    )
    
    evaluator.results.append(result)
    
    # Print results
    print(f"\nResponse format: {parsed.format}")
    print(f"Parsed content: {parsed.content}")
    print(f"Quality score: {quality_score:.2f}")
    print(f"Latency: {latency_ms:.0f}ms")
    
    # Calculate metrics
    metrics = evaluator.calculate_metrics(evaluator.results)
    print(f"\nMetrics:")
    print(f"  Success rate: {metrics['success_rate']:.2%}")
    print(f"  Average latency: {metrics['average_latency_ms']:.0f}ms")
    print(f"  Total cost: ${metrics['total_cost']:.4f}")

if __name__ == "__main__":
    asyncio.run(main())
```

---

*This API reference provides comprehensive documentation for all components of the agentic AI system, enabling developers to effectively integrate and utilize the platform's capabilities.*