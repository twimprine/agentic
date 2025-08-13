"""
Basic Usage Examples for the Agentic AI System

This file demonstrates fundamental usage patterns for the agentic AI system,
including model initialization, response generation, token management, and parsing.
"""

import asyncio
import json
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from models.adapters.base_adapter import ModelConfig
from models.adapters.openai_adapter import OpenAIAdapter
from models.adapters.anthropic_adapter import AnthropicAdapter
from models.adapters.ollama_adapter import OllamaAdapter
from models.utils.tokenizer import TokenManager
from models.utils.response_parser import ResponseParser, OutputFormat


async def example_basic_generation():
    """Example 1: Basic text generation with different models."""
    print("\n=== Example 1: Basic Text Generation ===\n")
    
    # OpenAI Example
    openai_config = ModelConfig(
        model_name="gpt-3.5-turbo",
        temperature=0.7,
        max_tokens=150
    )
    
    # Note: Replace with your actual API key
    openai_adapter = OpenAIAdapter(api_key="your-openai-key", config=openai_config)
    
    prompt = "Explain the concept of machine learning in simple terms."
    
    try:
        response = await openai_adapter.generate(prompt)
        print(f"OpenAI Response:\n{response.content}\n")
        print(f"Tokens used: {response.usage['total_tokens']}")
        print(f"Finish reason: {response.finish_reason}\n")
    except Exception as e:
        print(f"OpenAI error: {e}\n")
    
    # Anthropic Example
    anthropic_config = ModelConfig(
        model_name="claude-3-haiku",
        temperature=0.5,
        max_tokens=150
    )
    
    anthropic_adapter = AnthropicAdapter(api_key="your-anthropic-key", config=anthropic_config)
    
    try:
        response = await anthropic_adapter.generate(prompt)
        print(f"Anthropic Response:\n{response.content}\n")
        print(f"Tokens used: {response.usage['total_tokens']}")
    except Exception as e:
        print(f"Anthropic error: {e}\n")
    
    # Ollama Example (Local)
    ollama_config = ModelConfig(
        model_name="llama3.1-8b",
        temperature=0.7,
        max_tokens=150
    )
    
    ollama_adapter = OllamaAdapter(config=ollama_config)
    
    try:
        # Check if Ollama is running
        if await ollama_adapter.health_check():
            response = await ollama_adapter.generate(prompt)
            print(f"Ollama Response:\n{response.content}\n")
            print(f"Tokens used: {response.usage['total_tokens']}")
        else:
            print("Ollama is not running. Start it with: ollama serve\n")
    except Exception as e:
        print(f"Ollama error: {e}\n")


async def example_token_management():
    """Example 2: Token counting and cost estimation."""
    print("\n=== Example 2: Token Management ===\n")
    
    token_manager = TokenManager()
    
    # Sample texts of different lengths
    short_text = "Hello, world!"
    medium_text = """Machine learning is a subset of artificial intelligence that enables 
    systems to learn and improve from experience without being explicitly programmed."""
    long_text = medium_text * 10
    
    # Count tokens for different models
    models = ["gpt-4", "gpt-3.5-turbo", "claude-3-opus"]
    
    for model in models:
        print(f"\n{model}:")
        short_tokens = token_manager.count_tokens(short_text, model)
        medium_tokens = token_manager.count_tokens(medium_text, model)
        long_tokens = token_manager.count_tokens(long_text, model)
        
        print(f"  Short text: {short_tokens} tokens")
        print(f"  Medium text: {medium_tokens} tokens")
        print(f"  Long text: {long_tokens} tokens")
        
        # Estimate costs
        cost = token_manager.estimate_cost(
            input_tokens=medium_tokens,
            output_tokens=100,
            model=model
        )
        print(f"  Estimated cost for medium text + 100 output tokens: ${cost:.4f}")
    
    # Text truncation example
    print("\n--- Text Truncation ---")
    truncated = token_manager.truncate_to_tokens(long_text, max_tokens=50, model="gpt-4")
    print(f"Original length: {len(long_text)} chars")
    print(f"Truncated text: {truncated}")
    
    # Text splitting example
    print("\n--- Text Splitting ---")
    chunks = token_manager.split_text_by_tokens(
        long_text,
        chunk_size=100,
        overlap=20,
        model="gpt-4"
    )
    print(f"Split into {len(chunks)} chunks with 20-token overlap")
    print(f"First chunk preview: {chunks[0][:100]}...")


async def example_response_parsing():
    """Example 3: Parsing different response formats."""
    print("\n=== Example 3: Response Parsing ===\n")
    
    parser = ResponseParser()
    
    # JSON response
    json_response = """
    {
        "name": "John Doe",
        "age": 30,
        "skills": ["Python", "Machine Learning", "Data Science"],
        "experience": 5
    }
    """
    
    parsed = parser.parse(json_response, OutputFormat.JSON)
    print(f"JSON Parse Result:")
    print(f"  Format: {parsed.format}")
    print(f"  Content: {json.dumps(parsed.content, indent=2)}")
    print(f"  Confidence: {parsed.confidence}\n")
    
    # Code response
    code_response = """
    Here's a Python function to calculate factorial:
    
    ```python
    def factorial(n):
        if n <= 1:
            return 1
        return n * factorial(n - 1)
    ```
    
    And here's the iterative version:
    
    ```python
    def factorial_iterative(n):
        result = 1
        for i in range(2, n + 1):
            result *= i
        return result
    ```
    """
    
    parsed = parser.parse(code_response, OutputFormat.CODE)
    print(f"Code Parse Result:")
    print(f"  Format: {parsed.format}")
    print(f"  Number of code blocks: {len(parsed.content)}")
    for i, block in enumerate(parsed.content):
        print(f"  Block {i+1} language: {block['language']}")
    print()
    
    # Markdown response
    markdown_response = """
    # Machine Learning Overview
    
    ## Key Concepts
    
    1. **Supervised Learning**: Learning from labeled data
    2. **Unsupervised Learning**: Finding patterns in unlabeled data
    3. **Reinforcement Learning**: Learning through rewards
    
    ### Important Algorithms
    
    - Linear Regression
    - Decision Trees
    - Neural Networks
    
    [Learn more](https://example.com/ml)
    """
    
    parsed = parser.parse(markdown_response, OutputFormat.MARKDOWN)
    print(f"Markdown Parse Result:")
    print(f"  Format: {parsed.format}")
    print(f"  Headers found: {len(parsed.content['headers'])}")
    print(f"  Lists found: {len(parsed.content['lists'])}")
    print(f"  Links found: {len(parsed.content['links'])}")
    
    # Function call extraction
    function_text = """
    I'll help you search for that information.
    
    function: search(query='machine learning algorithms', limit=10)
    
    And then we can analyze the results:
    
    function: analyze_data(data=search_results, method='statistical')
    """
    
    function_calls = parser.extract_function_calls(function_text)
    print(f"\nFunction Calls Extracted: {len(function_calls)}")
    for call in function_calls:
        print(f"  - {call['function']}({call['arguments']})")


async def example_streaming():
    """Example 4: Streaming responses for real-time output."""
    print("\n=== Example 4: Streaming Responses ===\n")
    
    config = ModelConfig(
        model_name="gpt-3.5-turbo",
        temperature=0.7,
        max_tokens=200
    )
    
    adapter = OpenAIAdapter(api_key="your-openai-key", config=config)
    
    prompt = "Write a short story about a robot learning to paint."
    
    print("Streaming response:")
    print("-" * 50)
    
    try:
        async for chunk in adapter.generate_stream(prompt):
            print(chunk, end="", flush=True)
        print("\n" + "-" * 50)
    except Exception as e:
        print(f"Streaming error: {e}")


async def example_context_management():
    """Example 5: Managing conversation context."""
    print("\n=== Example 5: Context Management ===\n")
    
    config = ModelConfig(
        model_name="gpt-3.5-turbo",
        temperature=0.7,
        max_tokens=150
    )
    
    adapter = OpenAIAdapter(api_key="your-openai-key", config=config)
    token_manager = TokenManager()
    
    # Build a conversation
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "What is its population?"}
    ]
    
    # Check if conversation fits in context
    total_tokens = token_manager.count_messages_tokens(messages, "gpt-3.5-turbo")
    print(f"Conversation tokens: {total_tokens}")
    
    if token_manager.fits_in_context(json.dumps(messages), "gpt-3.5-turbo", buffer=500):
        print("Conversation fits in context window")
        
        try:
            response = await adapter.generate("", messages=messages)
            print(f"\nResponse: {response.content}")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Conversation too long, need to truncate or summarize")


async def example_error_handling():
    """Example 6: Proper error handling and fallbacks."""
    print("\n=== Example 6: Error Handling ===\n")
    
    primary_config = ModelConfig(model_name="gpt-4", temperature=0.7)
    fallback_config = ModelConfig(model_name="gpt-3.5-turbo", temperature=0.7)
    
    primary_adapter = OpenAIAdapter(api_key="your-openai-key", config=primary_config)
    fallback_adapter = OpenAIAdapter(api_key="your-openai-key", config=fallback_config)
    
    prompt = "Explain quantum computing"
    
    async def generate_with_fallback(prompt: str):
        try:
            print("Trying primary model (GPT-4)...")
            response = await primary_adapter.generate(prompt)
            return response, "primary"
        except Exception as e:
            print(f"Primary model failed: {e}")
            print("Falling back to GPT-3.5-turbo...")
            try:
                response = await fallback_adapter.generate(prompt)
                return response, "fallback"
            except Exception as e2:
                print(f"Fallback also failed: {e2}")
                return None, "failed"
    
    response, status = await generate_with_fallback(prompt)
    
    if response:
        print(f"\nSuccess with {status} model")
        print(f"Response preview: {response.content[:200]}...")
    else:
        print("\nAll models failed. Consider using cached response or default message.")


async def example_cost_optimization():
    """Example 7: Optimizing costs with smart model selection."""
    print("\n=== Example 7: Cost Optimization ===\n")
    
    token_manager = TokenManager()
    
    # Define tasks with different complexity levels
    tasks = [
        {
            "prompt": "What is 2+2?",
            "complexity": "simple",
            "max_cost": 0.001
        },
        {
            "prompt": "Explain the theory of relativity",
            "complexity": "medium",
            "max_cost": 0.01
        },
        {
            "prompt": "Write a detailed business plan for a AI startup",
            "complexity": "complex",
            "max_cost": 0.10
        }
    ]
    
    def select_model_for_task(task):
        """Select the most appropriate model based on task requirements."""
        if task["complexity"] == "simple":
            return "gpt-3.5-turbo"  # Cheapest
        elif task["complexity"] == "medium":
            if task["max_cost"] < 0.005:
                return "claude-3-haiku"  # Good balance
            else:
                return "gpt-4"  # Better quality
        else:  # complex
            if task["max_cost"] >= 0.05:
                return "claude-3-opus"  # Best quality
            else:
                return "gpt-4"  # Good quality, moderate cost
    
    for task in tasks:
        model = select_model_for_task(task)
        
        # Estimate cost
        input_tokens = token_manager.count_tokens(task["prompt"], model)
        estimated_output_tokens = 200 if task["complexity"] == "simple" else 500
        
        cost = token_manager.estimate_cost(
            input_tokens,
            estimated_output_tokens,
            model
        )
        
        print(f"\nTask: {task['prompt'][:50]}...")
        print(f"  Complexity: {task['complexity']}")
        print(f"  Selected model: {model}")
        print(f"  Estimated cost: ${cost:.4f}")
        print(f"  Within budget: {'Yes' if cost <= task['max_cost'] else 'No'}")


async def main():
    """Run all examples."""
    examples = [
        ("Basic Generation", example_basic_generation),
        ("Token Management", example_token_management),
        ("Response Parsing", example_response_parsing),
        ("Streaming", example_streaming),
        ("Context Management", example_context_management),
        ("Error Handling", example_error_handling),
        ("Cost Optimization", example_cost_optimization)
    ]
    
    print("\n" + "="*60)
    print("AGENTIC AI SYSTEM - BASIC USAGE EXAMPLES")
    print("="*60)
    
    for name, example_func in examples:
        try:
            await example_func()
        except Exception as e:
            print(f"\nError in {name}: {e}")
        
        print("\n" + "-"*60)
    
    print("\n✅ All examples completed!")
    print("\nNote: Remember to replace 'your-openai-key' and 'your-anthropic-key' with actual API keys.")
    print("For Ollama examples, ensure Ollama is running locally with: ollama serve")


if __name__ == "__main__":
    asyncio.run(main())