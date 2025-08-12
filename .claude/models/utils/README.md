# Model Utilities Directory

## Overview

The `utils` directory contains essential utility functions and helper classes that support the entire model infrastructure. These utilities handle critical operations like tokenization, response parsing, rate limiting, and other cross-cutting concerns that enable robust, production-ready AI agent systems. Think of this directory as the Swiss Army knife of your model operations—providing reusable, well-tested components that ensure consistency and reliability across all model interactions.

## The Foundation of Model Operations

### Why Utilities Matter in Agentic AI

In agentic AI systems, utilities serve as:

1. **Abstraction Layers**: Hide complexity of token management and API interactions
2. **Performance Optimizers**: Implement caching, batching, and efficient processing
3. **Reliability Enhancers**: Handle retries, rate limiting, and error recovery
4. **Cost Controllers**: Monitor and optimize token usage and API costs
5. **Quality Assurers**: Parse and validate model outputs consistently

These utilities are the unsung heroes that make the difference between a prototype and a production system.

## Core Components

### `tokenizer.py` - Token Management System

This module handles all aspects of tokenization—the process of converting text into tokens that LLMs can process. Understanding tokenization is crucial for managing costs, handling context limits, and optimizing performance.

#### TokenManager Class - Deep Dive

**Architecture and Design:**

```python
class TokenManager:
    def __init__(self):
        self.encoders: Dict[str, tiktoken.Encoding] = {}  # Cache encoders
        self.model_encoding_map = {
            "gpt-4": "cl100k_base",      # 100k vocab size
            "gpt-3.5-turbo": "cl100k_base",
            "claude-3-opus": "claude",    # Anthropic's tokenizer
        }
```

**Key Concepts Explained:**

1. **Token vs. Word**: Tokens are not words. "Understanding" might be 3 tokens: ["Under", "stand", "ing"]
2. **Model-Specific Tokenization**: Different models use different tokenizers, affecting token counts
3. **Token Budgets**: Critical for staying within context limits and managing costs

**Core Functions:**

**`count_tokens(text, model)`**
- Purpose: Accurately count tokens for cost estimation and context management
- Why it matters: Prevents exceeding context limits and unexpected costs
- Implementation detail: Caches encoders for performance

```python
def count_tokens(self, text: str, model: str = "gpt-4") -> int:
    encoder = self.get_encoder(model)  # Cached for efficiency
    return len(encoder.encode(text))
```

**`count_messages_tokens(messages, model)`**
- Purpose: Count tokens in conversation format (system, user, assistant messages)
- Complexity: Accounts for message formatting overhead (typically 3-4 tokens per message)
- Critical for: Chat applications where conversation history accumulates

**`truncate_to_tokens(text, max_tokens, model)`**
- Purpose: Intelligently truncate text to fit token limits
- Challenge: Must decode at token boundaries to avoid breaking words
- Use case: Fitting user input into context windows

**`split_text_by_tokens(text, chunk_size, overlap, model)`**
- Purpose: Split large documents for processing in chunks
- Overlap parameter: Maintains context between chunks
- Essential for: RAG systems, document analysis, long-form content processing

```python
# Example: Processing a large document
chunks = token_manager.split_text_by_tokens(
    long_document,
    chunk_size=2000,    # 2000 tokens per chunk
    overlap=200,        # 200 token overlap for context
    model="gpt-4"
)
```

**`estimate_cost(input_tokens, output_tokens, model)`**
- Purpose: Calculate API costs before making calls
- Integration: Reads from model_registry.json for current pricing
- Business value: Budget control and cost optimization

**Advanced Token Management Patterns:**

```python
class AdvancedTokenManager(TokenManager):
    def optimize_prompt_for_tokens(self, prompt: str, max_tokens: int, model: str):
        """Intelligently compress prompt to fit token budget"""
        
        current_tokens = self.count_tokens(prompt, model)
        
        if current_tokens <= max_tokens:
            return prompt
        
        # Progressive compression strategies
        strategies = [
            self._remove_examples,        # Remove few-shot examples
            self._compress_whitespace,     # Normalize whitespace
            self._abbreviate_context,      # Shorten context
            self._summarize_content       # AI-powered summarization
        ]
        
        for strategy in strategies:
            prompt = strategy(prompt)
            if self.count_tokens(prompt, model) <= max_tokens:
                break
        
        return prompt
    
    def token_aware_batching(self, items: List[str], max_batch_tokens: int, model: str):
        """Create batches that respect token limits"""
        
        batches = []
        current_batch = []
        current_tokens = 0
        
        for item in items:
            item_tokens = self.count_tokens(item, model)
            
            if current_tokens + item_tokens > max_batch_tokens:
                batches.append(current_batch)
                current_batch = [item]
                current_tokens = item_tokens
            else:
                current_batch.append(item)
                current_tokens += item_tokens
        
        if current_batch:
            batches.append(current_batch)
        
        return batches
```

### `response_parser.py` - Output Processing System

This module transforms raw LLM outputs into structured, actionable data. It's the bridge between unstructured text generation and structured application logic.

#### ResponseParser Class - Comprehensive Analysis

**Output Format Detection:**

The parser automatically detects and handles multiple output formats:

```python
class OutputFormat(Enum):
    TEXT = "text"          # Plain text responses
    JSON = "json"          # Structured JSON data
    MARKDOWN = "markdown"  # Formatted markdown
    CODE = "code"          # Code blocks with language hints
    STRUCTURED = "structured"  # Custom structured format
```

**Core Parsing Functions:**

**`parse(response, expected_format=None)`**
- Purpose: Universal entry point for response parsing
- Strategy: Auto-detect format if not specified
- Returns: ParsedResponse object with content, format, and confidence

**`_try_parse_json(text)`**
- Challenge: LLMs often embed JSON in explanatory text
- Solution: Uses regex to extract JSON from surrounding text
- Fallback: Multiple extraction strategies for robustness

```python
def _try_parse_json(self, text: str) -> Optional[Union[Dict, List]]:
    # Direct parsing attempt
    try:
        return json.loads(text)
    except:
        pass
    
    # Extract JSON from markdown code blocks
    json_in_markdown = re.search(r'```json\n(.*?)\n```', text, re.DOTALL)
    if json_in_markdown:
        try:
            return json.loads(json_in_markdown.group(1))
        except:
            pass
    
    # Find JSON-like structures
    matches = self.json_pattern.findall(text)
    for match in matches:
        try:
            return json.loads(match)
        except:
            continue
    
    return None
```

**`_extract_code_blocks(text)`**
- Purpose: Extract code with language identification
- Handles: Multiple code blocks, nested blocks, language detection
- Output: List of dictionaries with code and language metadata

**`_parse_markdown(text)`**
- Extracts: Headers, lists, links, code blocks
- Structure: Hierarchical representation of markdown content
- Use case: Documentation generation, report parsing

**`extract_function_calls(text)`**
- Purpose: Parse function/tool calls from LLM responses
- Critical for: Agent systems that use tools
- Handles: Various function call formats

**Advanced Parsing Patterns:**

```python
class AdvancedResponseParser(ResponseParser):
    def parse_chain_of_thought(self, response: str) -> Dict:
        """Parse step-by-step reasoning"""
        
        steps = []
        step_pattern = re.compile(r'Step (\d+):\s*(.*?)(?=Step \d+:|$)', re.DOTALL)
        
        for match in step_pattern.finditer(response):
            step_num = int(match.group(1))
            content = match.group(2).strip()
            
            # Extract reasoning and conclusion
            reasoning_match = re.search(r'Reasoning:\s*(.*?)(?=Conclusion:|$)', content, re.DOTALL)
            conclusion_match = re.search(r'Conclusion:\s*(.*?)$', content, re.DOTALL)
            
            steps.append({
                "step": step_num,
                "content": content,
                "reasoning": reasoning_match.group(1).strip() if reasoning_match else None,
                "conclusion": conclusion_match.group(1).strip() if conclusion_match else None
            })
        
        return {"steps": steps, "final_answer": self._extract_final_answer(response)}
    
    def parse_structured_output(self, response: str, schema: Dict) -> Dict:
        """Parse response according to a predefined schema"""
        
        result = {}
        
        for field, field_config in schema.items():
            field_type = field_config["type"]
            required = field_config.get("required", False)
            
            if field_type == "string":
                pattern = field_config.get("pattern", f"{field}:\s*(.*?)(?=\n|$)")
                match = re.search(pattern, response, re.IGNORECASE)
                if match:
                    result[field] = match.group(1).strip()
                elif required:
                    raise ValueError(f"Required field '{field}' not found")
            
            elif field_type == "list":
                # Extract list items
                list_pattern = field_config.get("pattern", f"{field}:.*?(?=\n\n|$)")
                list_match = re.search(list_pattern, response, re.DOTALL | re.IGNORECASE)
                if list_match:
                    items = re.findall(r'[-*]\s*(.*?)(?=\n[-*]|$)', list_match.group(0))
                    result[field] = items
            
            elif field_type == "number":
                pattern = field_config.get("pattern", f"{field}:\s*([\d.]+)")
                match = re.search(pattern, response)
                if match:
                    result[field] = float(match.group(1))
        
        return result
```

### Additional Utility Modules (Recommended)

#### `rate_limiter.py` - API Rate Management

```python
import asyncio
from collections import deque
from datetime import datetime, timedelta

class RateLimiter:
    def __init__(self, requests_per_minute: int, tokens_per_minute: int):
        self.rpm_limit = requests_per_minute
        self.tpm_limit = tokens_per_minute
        self.request_times = deque()
        self.token_usage = deque()
        self._lock = asyncio.Lock()
    
    async def acquire(self, estimated_tokens: int):
        """Wait if necessary to respect rate limits"""
        
        async with self._lock:
            now = datetime.now()
            
            # Clean old entries
            cutoff = now - timedelta(minutes=1)
            while self.request_times and self.request_times[0] < cutoff:
                self.request_times.popleft()
            while self.token_usage and self.token_usage[0][0] < cutoff:
                self.token_usage.popleft()
            
            # Check request limit
            if len(self.request_times) >= self.rpm_limit:
                wait_time = 60 - (now - self.request_times[0]).total_seconds()
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
                    return await self.acquire(estimated_tokens)  # Retry
            
            # Check token limit
            current_tokens = sum(tokens for _, tokens in self.token_usage)
            if current_tokens + estimated_tokens > self.tpm_limit:
                wait_time = 60 - (now - self.token_usage[0][0]).total_seconds()
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
                    return await self.acquire(estimated_tokens)  # Retry
            
            # Record usage
            self.request_times.append(now)
            self.token_usage.append((now, estimated_tokens))
    
    def update_actual_usage(self, actual_tokens: int):
        """Update with actual token usage after API call"""
        
        if self.token_usage:
            # Update the last entry with actual usage
            timestamp, estimated = self.token_usage[-1]
            self.token_usage[-1] = (timestamp, actual_tokens)
```

#### `model_selector.py` - Intelligent Model Selection

```python
class ModelSelector:
    def __init__(self, model_registry: Dict):
        self.registry = model_registry
        self.performance_history = defaultdict(list)
    
    def select_model(self, 
                    task_type: str,
                    context_length: int,
                    quality_requirement: str = "high",
                    max_latency_ms: Optional[int] = None,
                    max_cost: Optional[float] = None) -> str:
        """Select optimal model based on requirements"""
        
        candidates = []
        
        for model_id, model_info in self.registry["models"].items():
            # Check if model supports task type
            if task_type not in model_info["type"]:
                continue
            
            # Check context window
            if context_length > model_info["context_window"]:
                continue
            
            # Check quality requirement
            if quality_requirement == "high" and model_info["quality"] in ["low", "medium"]:
                continue
            
            # Check latency requirement
            if max_latency_ms:
                avg_latency = self._get_average_latency(model_id)
                if avg_latency and avg_latency > max_latency_ms:
                    continue
            
            # Estimate cost
            if max_cost:
                estimated_cost = self._estimate_cost(model_id, context_length)
                if estimated_cost > max_cost:
                    continue
            
            # Calculate score
            score = self._calculate_model_score(model_id, task_type, quality_requirement)
            candidates.append((score, model_id))
        
        if not candidates:
            raise ValueError("No suitable model found for requirements")
        
        # Return best scoring model
        candidates.sort(reverse=True)
        return candidates[0][1]
    
    def _calculate_model_score(self, model_id: str, task_type: str, quality_req: str) -> float:
        """Score model based on multiple factors"""
        
        model_info = self.registry["models"][model_id]
        score = 0.0
        
        # Quality score
        quality_scores = {"very_high": 1.0, "high": 0.8, "medium": 0.6, "low": 0.4}
        score += quality_scores.get(model_info["quality"], 0.5) * 0.4
        
        # Cost efficiency score
        cost = model_info["cost_per_1k_input"] + model_info["cost_per_1k_output"]
        cost_score = 1.0 / (1.0 + cost)  # Lower cost = higher score
        score += cost_score * 0.3
        
        # Latency score
        latency_scores = {"very_low": 1.0, "low": 0.8, "medium": 0.6, "high": 0.4}
        score += latency_scores.get(model_info["latency"], 0.5) * 0.2
        
        # Historical performance
        if model_id in self.performance_history:
            avg_success = sum(self.performance_history[model_id][-10:]) / len(self.performance_history[model_id][-10:])
            score += avg_success * 0.1
        
        return score
```

#### `cache_manager.py` - Response Caching

```python
import hashlib
import pickle
from typing import Optional, Any
from datetime import datetime, timedelta

class CacheManager:
    def __init__(self, cache_dir: Path, ttl_hours: int = 24):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(exist_ok=True)
        self.ttl = timedelta(hours=ttl_hours)
        self.memory_cache = {}  # In-memory cache for hot data
    
    def _generate_cache_key(self, prompt: str, model: str, params: Dict) -> str:
        """Generate deterministic cache key"""
        
        cache_input = f"{prompt}|{model}|{json.dumps(params, sort_keys=True)}"
        return hashlib.sha256(cache_input.encode()).hexdigest()
    
    def get(self, prompt: str, model: str, params: Dict) -> Optional[Any]:
        """Retrieve from cache if available and not expired"""
        
        cache_key = self._generate_cache_key(prompt, model, params)
        
        # Check memory cache first
        if cache_key in self.memory_cache:
            entry = self.memory_cache[cache_key]
            if datetime.now() - entry["timestamp"] < self.ttl:
                return entry["response"]
        
        # Check disk cache
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        if cache_file.exists():
            with open(cache_file, "rb") as f:
                entry = pickle.load(f)
            
            if datetime.now() - entry["timestamp"] < self.ttl:
                # Load into memory cache
                self.memory_cache[cache_key] = entry
                return entry["response"]
            else:
                # Expired, remove
                cache_file.unlink()
        
        return None
    
    def set(self, prompt: str, model: str, params: Dict, response: Any):
        """Store response in cache"""
        
        cache_key = self._generate_cache_key(prompt, model, params)
        
        entry = {
            "prompt": prompt,
            "model": model,
            "params": params,
            "response": response,
            "timestamp": datetime.now()
        }
        
        # Store in memory
        self.memory_cache[cache_key] = entry
        
        # Store on disk
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        with open(cache_file, "wb") as f:
            pickle.dump(entry, f)
        
        # Manage cache size
        self._cleanup_old_entries()
    
    def _cleanup_old_entries(self):
        """Remove expired cache entries"""
        
        cutoff = datetime.now() - self.ttl
        
        # Clean memory cache
        self.memory_cache = {
            k: v for k, v in self.memory_cache.items()
            if v["timestamp"] > cutoff
        }
        
        # Clean disk cache
        for cache_file in self.cache_dir.glob("*.pkl"):
            try:
                with open(cache_file, "rb") as f:
                    entry = pickle.load(f)
                if entry["timestamp"] < cutoff:
                    cache_file.unlink()
            except:
                # Corrupted file, remove
                cache_file.unlink()
```

#### `retry_handler.py` - Robust Error Recovery

```python
import asyncio
from typing import Callable, Any, Optional
import random

class RetryHandler:
    def __init__(self, 
                max_retries: int = 3,
                base_delay: float = 1.0,
                max_delay: float = 60.0,
                exponential_base: float = 2.0):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
    
    async def execute_with_retry(self, 
                                 func: Callable,
                                 *args,
                                 retry_on: tuple = (Exception,),
                                 **kwargs) -> Any:
        """Execute function with exponential backoff retry"""
        
        last_exception = None
        
        for attempt in range(self.max_retries + 1):
            try:
                return await func(*args, **kwargs)
            
            except retry_on as e:
                last_exception = e
                
                if attempt == self.max_retries:
                    break
                
                # Calculate delay with jitter
                delay = min(
                    self.base_delay * (self.exponential_base ** attempt),
                    self.max_delay
                )
                jitter = random.uniform(0, delay * 0.1)
                total_delay = delay + jitter
                
                print(f"Attempt {attempt + 1} failed: {e}. Retrying in {total_delay:.2f}s...")
                await asyncio.sleep(total_delay)
        
        raise last_exception
    
    def with_circuit_breaker(self, 
                            func: Callable,
                            failure_threshold: int = 5,
                            recovery_timeout: float = 60.0):
        """Wrap function with circuit breaker pattern"""
        
        failures = 0
        last_failure_time = None
        circuit_open = False
        
        async def wrapped(*args, **kwargs):
            nonlocal failures, last_failure_time, circuit_open
            
            # Check if circuit should be closed
            if circuit_open:
                if time.time() - last_failure_time > recovery_timeout:
                    circuit_open = False
                    failures = 0
                else:
                    raise CircuitBreakerOpen("Circuit breaker is open")
            
            try:
                result = await func(*args, **kwargs)
                failures = 0  # Reset on success
                return result
            
            except Exception as e:
                failures += 1
                last_failure_time = time.time()
                
                if failures >= failure_threshold:
                    circuit_open = True
                    raise CircuitBreakerOpen(f"Circuit opened after {failures} failures")
                
                raise e
        
        return wrapped
```

## Integration Examples

### Complete Pipeline Example

```python
class ModelPipeline:
    def __init__(self, config_dir: Path):
        self.token_manager = TokenManager()
        self.response_parser = ResponseParser()
        self.rate_limiter = RateLimiter(100, 90000)  # 100 RPM, 90k TPM
        self.cache_manager = CacheManager(config_dir / "cache")
        self.retry_handler = RetryHandler()
        self.model_selector = ModelSelector(load_model_registry())
    
    async def process_request(self, 
                             prompt: str,
                             task_type: str,
                             use_cache: bool = True) -> ParsedResponse:
        """Complete processing pipeline"""
        
        # Check cache
        if use_cache:
            cached = self.cache_manager.get(prompt, task_type, {})
            if cached:
                return cached
        
        # Select optimal model
        context_length = self.token_manager.count_tokens(prompt)
        model = self.model_selector.select_model(
            task_type=task_type,
            context_length=context_length
        )
        
        # Respect rate limits
        estimated_tokens = context_length + 500  # Estimate output
        await self.rate_limiter.acquire(estimated_tokens)
        
        # Execute with retry
        response = await self.retry_handler.execute_with_retry(
            self._call_model,
            model,
            prompt,
            retry_on=(APIError, TimeoutError)
        )
        
        # Update rate limiter with actual usage
        actual_tokens = response.usage["total_tokens"]
        self.rate_limiter.update_actual_usage(actual_tokens)
        
        # Parse response
        parsed = self.response_parser.parse(response.content)
        
        # Cache result
        if use_cache:
            self.cache_manager.set(prompt, task_type, {}, parsed)
        
        return parsed
```

## Performance Optimization

### Batching for Efficiency

```python
class BatchProcessor:
    def __init__(self, token_manager: TokenManager):
        self.token_manager = token_manager
    
    async def process_batch(self, 
                           items: List[str],
                           model: str,
                           max_batch_size: int = 10) -> List[Any]:
        """Process items in optimal batches"""
        
        # Create token-aware batches
        batches = self.token_manager.token_aware_batching(
            items,
            max_batch_tokens=4000,
            model=model
        )
        
        # Process batches in parallel
        tasks = []
        for batch in batches:
            task = self._process_single_batch(batch, model)
            tasks.append(task)
        
        # Gather results
        batch_results = await asyncio.gather(*tasks)
        
        # Flatten results
        return [item for batch in batch_results for item in batch]
```

## Testing Utilities

```python
import pytest
from unittest.mock import Mock, patch

class TestTokenManager:
    def test_token_counting_accuracy(self):
        manager = TokenManager()
        
        # Known token counts for GPT-4
        test_cases = [
            ("Hello, world!", 4),
            ("The quick brown fox", 5),
            ("🦊", 1),  # Emoji handling
        ]
        
        for text, expected in test_cases:
            assert manager.count_tokens(text, "gpt-4") == expected
    
    def test_text_splitting(self):
        manager = TokenManager()
        text = "a " * 1000  # 1000 tokens
        
        chunks = manager.split_text_by_tokens(
            text,
            chunk_size=100,
            overlap=10,
            model="gpt-4"
        )
        
        assert len(chunks) == 11  # 1000/90 ≈ 11 chunks with overlap
        
        # Verify overlap
        for i in range(len(chunks) - 1):
            assert chunks[i][-20:] in chunks[i+1]  # Some overlap exists

class TestResponseParser:
    def test_json_extraction(self):
        parser = ResponseParser()
        
        response = """
        Here's the JSON you requested:
        ```json
        {"name": "test", "value": 123}
        ```
        That's the data structure.
        """
        
        parsed = parser.parse(response)
        assert parsed.format == OutputFormat.JSON
        assert parsed.content == {"name": "test", "value": 123}
    
    def test_code_block_extraction(self):
        parser = ResponseParser()
        
        response = """
        Here's the Python code:
        ```python
        def hello():
            print("Hello, world!")
        ```
        And here's JavaScript:
        ```javascript
        console.log("Hello!");
        ```
        """
        
        parsed = parser.parse(response)
        assert parsed.format == OutputFormat.CODE
        assert len(parsed.content) == 2
        assert parsed.content[0]["language"] == "python"
        assert parsed.content[1]["language"] == "javascript"
```

## Best Practices

1. **Cache Encoders**: Tokenizer encoders are expensive to initialize, cache them
2. **Validate Early**: Check token counts before API calls to prevent errors
3. **Handle Edge Cases**: Account for empty responses, malformed JSON, etc.
4. **Monitor Performance**: Track parsing success rates and latencies
5. **Graceful Degradation**: Fallback strategies when parsing fails
6. **Type Safety**: Use type hints and validation for all utilities
7. **Async by Default**: Design for concurrent operations
8. **Error Context**: Include relevant context in error messages
9. **Resource Management**: Clean up resources (caches, connections) properly
10. **Documentation**: Document expected formats and edge cases thoroughly