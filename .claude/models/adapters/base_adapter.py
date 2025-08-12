from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import asyncio
from enum import Enum


class ModelType(Enum):
    CHAT = "chat"
    COMPLETION = "completion"
    EMBEDDING = "embedding"
    VISION = "vision"
    CODE = "code"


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
    
    
@dataclass
class ModelResponse:
    content: str
    model: str
    usage: Dict[str, int]
    finish_reason: str
    metadata: Optional[Dict[str, Any]] = None


class BaseModelAdapter(ABC):
    
    def __init__(self, api_key: Optional[str] = None, config: Optional[ModelConfig] = None):
        self.api_key = api_key
        self.config = config or ModelConfig(model_name="default")
        self.model_type = ModelType.CHAT
        
    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> ModelResponse:
        pass
    
    @abstractmethod
    async def generate_stream(self, prompt: str, **kwargs):
        pass
    
    @abstractmethod
    def count_tokens(self, text: str) -> int:
        pass
    
    @abstractmethod
    async def embed(self, text: str) -> List[float]:
        pass
    
    def validate_config(self) -> bool:
        if not self.config.model_name:
            raise ValueError("Model name is required")
        if self.config.temperature < 0 or self.config.temperature > 2:
            raise ValueError("Temperature must be between 0 and 2")
        if self.config.max_tokens < 1:
            raise ValueError("Max tokens must be positive")
        return True
    
    async def generate_batch(self, prompts: List[str], **kwargs) -> List[ModelResponse]:
        tasks = [self.generate(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)
    
    def update_config(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)