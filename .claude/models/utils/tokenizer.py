import tiktoken
from typing import Dict, List, Optional
import json


class TokenManager:
    
    def __init__(self):
        self.encoders: Dict[str, tiktoken.Encoding] = {}
        self.model_encoding_map = {
            "gpt-4": "cl100k_base",
            "gpt-4-turbo": "cl100k_base",
            "gpt-3.5-turbo": "cl100k_base",
            "text-embedding-3-small": "cl100k_base",
            "text-embedding-3-large": "cl100k_base",
            "claude-3-opus": "claude",
            "claude-3-sonnet": "claude",
            "claude-3-haiku": "claude"
        }
        
    def get_encoder(self, model: str) -> tiktoken.Encoding:
        if model not in self.encoders:
            encoding_name = self.model_encoding_map.get(model, "cl100k_base")
            if encoding_name == "claude":
                # Approximate tokenization for Claude models
                self.encoders[model] = tiktoken.get_encoding("cl100k_base")
            else:
                self.encoders[model] = tiktoken.get_encoding(encoding_name)
        return self.encoders[model]
    
    def count_tokens(self, text: str, model: str = "gpt-4") -> int:
        encoder = self.get_encoder(model)
        return len(encoder.encode(text))
    
    def count_messages_tokens(self, messages: List[Dict], model: str = "gpt-4") -> int:
        encoder = self.get_encoder(model)
        
        # Token counts for message formatting
        if "gpt" in model:
            tokens_per_message = 3
            tokens_per_name = 1
        else:
            tokens_per_message = 4
            tokens_per_name = -1
            
        total_tokens = 0
        for message in messages:
            total_tokens += tokens_per_message
            for key, value in message.items():
                total_tokens += len(encoder.encode(str(value)))
                if key == "name":
                    total_tokens += tokens_per_name
                    
        total_tokens += 3  # Every reply is primed with assistant
        return total_tokens
    
    def truncate_to_tokens(self, text: str, max_tokens: int, model: str = "gpt-4") -> str:
        encoder = self.get_encoder(model)
        tokens = encoder.encode(text)
        if len(tokens) <= max_tokens:
            return text
        truncated = encoder.decode(tokens[:max_tokens])
        return truncated + "..."
    
    def split_text_by_tokens(self, text: str, chunk_size: int, overlap: int = 0, model: str = "gpt-4") -> List[str]:
        encoder = self.get_encoder(model)
        tokens = encoder.encode(text)
        
        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunks.append(encoder.decode(chunk_tokens))
            start += chunk_size - overlap
            
        return chunks
    
    def estimate_cost(self, input_tokens: int, output_tokens: int, model: str) -> float:
        # Load pricing from model registry
        with open("../model_registry.json", "r") as f:
            registry = json.load(f)
            
        model_info = registry["models"].get(model, {})
        input_cost = model_info.get("cost_per_1k_input", 0) * (input_tokens / 1000)
        output_cost = model_info.get("cost_per_1k_output", 0) * (output_tokens / 1000)
        
        return input_cost + output_cost
    
    def fits_in_context(self, text: str, model: str, buffer: int = 100) -> bool:
        with open("../model_registry.json", "r") as f:
            registry = json.load(f)
            
        model_info = registry["models"].get(model, {})
        context_window = model_info.get("context_window", 4096)
        
        token_count = self.count_tokens(text, model)
        return token_count + buffer < context_window