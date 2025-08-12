# Model Weights Directory

## Overview

The `weights` directory serves as the persistent storage layer for machine learning model artifacts in your agentic AI system. This includes fine-tuned model parameters, LoRA (Low-Rank Adaptation) adapters, pre-computed embeddings, and other learned representations. Understanding how to properly manage, version, and deploy model weights is crucial for building production-grade AI systems that can evolve and improve over time while maintaining reproducibility and performance.

## The Strategic Importance of Model Weights Management

### Why Separate Weights Storage Matters

In agentic AI systems, model weights represent:

1. **Intellectual Property**: Custom fine-tuned models encoding proprietary knowledge
2. **Performance Optimizations**: Task-specific adaptations that improve quality
3. **Cost Reductions**: Local models eliminating API dependencies
4. **Privacy Compliance**: On-premise models for sensitive data processing
5. **Versioning Requirements**: Ability to rollback or A/B test model versions
6. **Edge Deployment**: Models optimized for specific hardware constraints

### Architecture Considerations

Model weights management intersects with several architectural concerns:

- **Storage**: Gigabytes to terabytes of binary data
- **Versioning**: Tracking model lineage and performance
- **Distribution**: Efficiently serving models to multiple agents
- **Security**: Protecting proprietary model assets
- **Performance**: Optimizing loading and inference times

## Directory Structure

```
weights/
├── fine_tuned_models/     # Complete fine-tuned model checkpoints
│   ├── domain_expert_v1/  # Domain-specific models
│   ├── task_specific/     # Task-optimized models
│   └── multilingual/      # Language-specific models
├── lora_adapters/         # Lightweight LoRA adaptations
│   ├── style_adapters/    # Writing style modifications
│   ├── domain_adapters/   # Domain knowledge injections
│   └── task_adapters/     # Task-specific behaviors
├── embeddings/            # Pre-computed vector embeddings
│   ├── document_embeddings/
│   ├── code_embeddings/
│   └── knowledge_base/
└── quantized/            # Optimized models for deployment
    ├── onnx/             # ONNX format for cross-platform
    ├── tensorrt/         # NVIDIA TensorRT optimized
    └── coreml/           # Apple Silicon optimized
```

## Fine-Tuned Models Management

### Storage Format and Organization

Fine-tuned models are typically stored in framework-specific formats:

```python
# model_metadata.json
{
  "model_id": "domain_expert_v1",
  "base_model": "llama-2-7b",
  "fine_tuning_dataset": "proprietary_dataset_v3",
  "training_config": {
    "epochs": 3,
    "learning_rate": 2e-5,
    "batch_size": 32,
    "gradient_accumulation_steps": 4,
    "warmup_steps": 500,
    "weight_decay": 0.01
  },
  "performance_metrics": {
    "validation_loss": 0.842,
    "task_accuracy": 0.923,
    "inference_speed_ms": 45
  },
  "created_date": "2024-01-15",
  "framework": "transformers",
  "format": "safetensors",
  "size_gb": 13.5,
  "checksum": "sha256:a7b9c2d4e5f6..."
}
```

### Loading and Serving Fine-Tuned Models

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
import json

class FineTunedModelManager:
    def __init__(self, weights_dir: Path):
        self.weights_dir = weights_dir
        self.loaded_models = {}
        self.model_metadata = self._load_metadata()
    
    def load_model(self, model_id: str, device: str = "cuda"):
        """Load a fine-tuned model with memory management"""
        
        if model_id in self.loaded_models:
            return self.loaded_models[model_id]
        
        model_path = self.weights_dir / "fine_tuned_models" / model_id
        metadata = self.model_metadata[model_id]
        
        # Load based on format
        if metadata["format"] == "safetensors":
            model = self._load_safetensors(model_path, device)
        elif metadata["format"] == "pytorch":
            model = self._load_pytorch(model_path, device)
        else:
            raise ValueError(f"Unsupported format: {metadata['format']}")
        
        # Cache with memory management
        self._manage_model_cache(model_id, model)
        
        return model
    
    def _manage_model_cache(self, model_id: str, model):
        """Implement LRU cache with memory limits"""
        
        # Check memory usage
        total_memory_gb = self._get_total_model_memory()
        
        if total_memory_gb > 32:  # 32GB limit
            # Evict least recently used model
            lru_model_id = self._get_lru_model()
            self._unload_model(lru_model_id)
        
        self.loaded_models[model_id] = {
            "model": model,
            "last_used": time.time()
        }
    
    def _load_safetensors(self, model_path: Path, device: str):
        """Load model from safetensors format (faster, safer)"""
        from safetensors.torch import load_file
        
        model_config = json.load(open(model_path / "config.json"))
        model = AutoModelForCausalLM.from_config(model_config)
        
        state_dict = load_file(model_path / "model.safetensors")
        model.load_state_dict(state_dict)
        
        return model.to(device)
```

### Version Control for Model Weights

Implementing version control for large binary files:

```python
class ModelVersionControl:
    def __init__(self, storage_backend: str = "s3"):
        self.storage = self._init_storage(storage_backend)
        self.version_registry = {}
    
    def save_model_version(self, model, version_tag: str, metadata: dict):
        """Save model with versioning"""
        
        # Generate unique version ID
        version_id = f"{metadata['model_id']}__{version_tag}__{int(time.time())}"
        
        # Save model files
        model_path = self._save_model_files(model, version_id)
        
        # Calculate checksums
        checksum = self._calculate_checksum(model_path)
        
        # Upload to storage backend
        remote_path = self.storage.upload(model_path, version_id)
        
        # Update registry
        self.version_registry[version_id] = {
            "local_path": model_path,
            "remote_path": remote_path,
            "checksum": checksum,
            "metadata": metadata,
            "created_at": datetime.now(),
            "tag": version_tag
        }
        
        # Create git LFS pointer (for git integration)
        self._create_lfs_pointer(model_path, checksum)
        
        return version_id
    
    def rollback_to_version(self, version_id: str):
        """Rollback to a specific model version"""
        
        version_info = self.version_registry[version_id]
        
        # Download if not local
        if not Path(version_info["local_path"]).exists():
            self.storage.download(version_info["remote_path"], 
                                 version_info["local_path"])
        
        # Verify integrity
        if self._calculate_checksum(version_info["local_path"]) != version_info["checksum"]:
            raise ValueError("Model corruption detected!")
        
        # Update symlink to current version
        current_link = self.weights_dir / "current"
        current_link.unlink(missing_ok=True)
        current_link.symlink_to(version_info["local_path"])
        
        return version_info
```

## LoRA Adapters

### Understanding LoRA in Agentic Systems

LoRA (Low-Rank Adaptation) enables efficient fine-tuning by training only small adapter weights:

```python
class LoRAManager:
    def __init__(self, base_model):
        self.base_model = base_model
        self.active_adapters = {}
    
    def load_adapter(self, adapter_path: Path, adapter_name: str):
        """Load a LoRA adapter"""
        
        # Load adapter config
        with open(adapter_path / "adapter_config.json") as f:
            config = json.load(f)
        
        # Initialize LoRA layers
        lora_weights = torch.load(adapter_path / "adapter_model.bin")
        
        # Apply to base model
        self._apply_lora_weights(lora_weights, config)
        
        self.active_adapters[adapter_name] = {
            "weights": lora_weights,
            "config": config,
            "path": adapter_path
        }
    
    def merge_adapters(self, adapter_names: list, weights: list = None):
        """Merge multiple LoRA adapters with optional weighting"""
        
        if weights is None:
            weights = [1.0 / len(adapter_names)] * len(adapter_names)
        
        merged_weights = {}
        
        for adapter_name, weight in zip(adapter_names, weights):
            adapter = self.active_adapters[adapter_name]
            
            for key, value in adapter["weights"].items():
                if key not in merged_weights:
                    merged_weights[key] = value * weight
                else:
                    merged_weights[key] += value * weight
        
        return merged_weights
    
    def switch_adapter(self, adapter_name: str):
        """Hot-swap adapters without reloading base model"""
        
        # Remove current adapter
        self._remove_current_adapter()
        
        # Apply new adapter
        adapter = self.active_adapters[adapter_name]
        self._apply_lora_weights(adapter["weights"], adapter["config"])
        
        self.current_adapter = adapter_name
```

### LoRA Adapter Training Pipeline

```python
from peft import LoraConfig, get_peft_model, TaskType
import transformers

class LoRATrainer:
    def __init__(self, base_model_name: str):
        self.base_model = AutoModelForCausalLM.from_pretrained(base_model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    
    def train_adapter(self, 
                     training_data,
                     adapter_name: str,
                     task_type: TaskType = TaskType.CAUSAL_LM):
        """Train a new LoRA adapter"""
        
        # Configure LoRA
        lora_config = LoraConfig(
            r=16,                    # Rank
            lora_alpha=32,          # Scaling parameter
            target_modules=["q_proj", "v_proj"],  # Which layers to adapt
            lora_dropout=0.1,       # Dropout for regularization
            bias="none",
            task_type=task_type
        )
        
        # Create PEFT model
        model = get_peft_model(self.base_model, lora_config)
        
        # Training configuration
        training_args = transformers.TrainingArguments(
            output_dir=f"./weights/lora_adapters/{adapter_name}",
            num_train_epochs=3,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            warmup_steps=100,
            logging_steps=10,
            save_strategy="epoch",
            evaluation_strategy="epoch",
            learning_rate=3e-4,
            fp16=True,              # Mixed precision training
            push_to_hub=False
        )
        
        # Train
        trainer = transformers.Trainer(
            model=model,
            args=training_args,
            train_dataset=training_data,
            tokenizer=self.tokenizer,
            data_collator=transformers.DataCollatorForLanguageModeling(
                self.tokenizer, mlm=False
            )
        )
        
        trainer.train()
        
        # Save adapter only (not the base model)
        model.save_pretrained(f"./weights/lora_adapters/{adapter_name}")
        
        return model
```

## Embeddings Management

### Pre-computed Embeddings Storage

Efficiently store and retrieve vector embeddings:

```python
import numpy as np
import faiss
import pickle
from typing import List, Tuple

class EmbeddingStore:
    def __init__(self, dimension: int, weights_dir: Path):
        self.dimension = dimension
        self.weights_dir = weights_dir / "embeddings"
        self.weights_dir.mkdir(exist_ok=True)
        
        # Initialize FAISS index for similarity search
        self.index = faiss.IndexFlatIP(dimension)  # Inner product
        self.metadata = []
    
    def add_embeddings(self, 
                       embeddings: np.ndarray,
                       texts: List[str],
                       metadata: List[dict] = None):
        """Add embeddings to the store"""
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to index
        self.index.add(embeddings)
        
        # Store metadata
        for i, text in enumerate(texts):
            self.metadata.append({
                "text": text,
                "metadata": metadata[i] if metadata else {},
                "embedding_id": len(self.metadata)
            })
        
        # Persist to disk
        self._save_index()
    
    def search(self, 
              query_embedding: np.ndarray,
              k: int = 10) -> List[Tuple[float, dict]]:
        """Search for similar embeddings"""
        
        # Normalize query
        faiss.normalize_L2(query_embedding.reshape(1, -1))
        
        # Search
        distances, indices = self.index.search(query_embedding.reshape(1, -1), k)
        
        # Return results with metadata
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.metadata):
                results.append((float(dist), self.metadata[idx]))
        
        return results
    
    def _save_index(self):
        """Persist index and metadata to disk"""
        
        # Save FAISS index
        faiss.write_index(self.index, 
                         str(self.weights_dir / "embeddings.index"))
        
        # Save metadata
        with open(self.weights_dir / "metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)
    
    def load_index(self):
        """Load persisted index from disk"""
        
        index_path = self.weights_dir / "embeddings.index"
        metadata_path = self.weights_dir / "metadata.pkl"
        
        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
        
        if metadata_path.exists():
            with open(metadata_path, "rb") as f:
                self.metadata = pickle.load(f)
```

### Embedding Versioning and Updates

```python
class EmbeddingVersionManager:
    def __init__(self, weights_dir: Path):
        self.weights_dir = weights_dir / "embeddings"
        self.versions = {}
    
    def create_version(self, version_name: str, embedding_model: str):
        """Create a new embedding version"""
        
        version_dir = self.weights_dir / version_name
        version_dir.mkdir(exist_ok=True)
        
        # Store version metadata
        metadata = {
            "version": version_name,
            "embedding_model": embedding_model,
            "dimension": self._get_model_dimension(embedding_model),
            "created_at": datetime.now().isoformat(),
            "document_count": 0,
            "total_embeddings": 0
        }
        
        with open(version_dir / "version_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        self.versions[version_name] = metadata
        
        return version_dir
    
    def migrate_embeddings(self, 
                          from_version: str,
                          to_version: str,
                          new_model):
        """Migrate embeddings to a new model"""
        
        old_store = EmbeddingStore(
            self.versions[from_version]["dimension"],
            self.weights_dir / from_version
        )
        old_store.load_index()
        
        new_store = EmbeddingStore(
            self.versions[to_version]["dimension"],
            self.weights_dir / to_version
        )
        
        # Re-embed all texts with new model
        batch_size = 100
        for i in range(0, len(old_store.metadata), batch_size):
            batch_metadata = old_store.metadata[i:i+batch_size]
            texts = [m["text"] for m in batch_metadata]
            
            # Generate new embeddings
            new_embeddings = new_model.encode(texts)
            
            # Add to new store
            new_store.add_embeddings(
                new_embeddings,
                texts,
                [m["metadata"] for m in batch_metadata]
            )
        
        print(f"Migrated {len(old_store.metadata)} embeddings")
```

## Model Quantization and Optimization

### Quantization for Deployment

Reduce model size and improve inference speed:

```python
class ModelQuantizer:
    def __init__(self, weights_dir: Path):
        self.weights_dir = weights_dir / "quantized"
        self.weights_dir.mkdir(exist_ok=True)
    
    def quantize_to_onnx(self, model, sample_input, output_name: str):
        """Convert and quantize model to ONNX format"""
        
        import torch.onnx
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        onnx_path = self.weights_dir / "onnx" / f"{output_name}.onnx"
        onnx_path.parent.mkdir(exist_ok=True)
        
        # Export to ONNX
        torch.onnx.export(
            model,
            sample_input,
            onnx_path,
            export_params=True,
            opset_version=14,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size", 1: "sequence"},
                "output": {0: "batch_size", 1: "sequence"}
            }
        )
        
        # Quantize
        quantized_path = self.weights_dir / "onnx" / f"{output_name}_quantized.onnx"
        quantize_dynamic(
            str(onnx_path),
            str(quantized_path),
            weight_type=QuantType.QInt8
        )
        
        # Calculate compression ratio
        original_size = onnx_path.stat().st_size
        quantized_size = quantized_path.stat().st_size
        compression_ratio = original_size / quantized_size
        
        print(f"Compression ratio: {compression_ratio:.2f}x")
        print(f"Original: {original_size / 1e9:.2f}GB")
        print(f"Quantized: {quantized_size / 1e9:.2f}GB")
        
        return quantized_path
    
    def quantize_with_llama_cpp(self, model_path: Path, quantization: str = "Q4_K_M"):
        """Quantize for llama.cpp inference"""
        
        import subprocess
        
        output_path = self.weights_dir / "gguf" / f"model_{quantization}.gguf"
        output_path.parent.mkdir(exist_ok=True)
        
        # Convert to GGUF format
        subprocess.run([
            "python", "convert.py",
            str(model_path),
            "--outfile", str(output_path),
            "--outtype", quantization
        ])
        
        return output_path
```

## Security and Access Control

### Protecting Model Weights

```python
import hashlib
from cryptography.fernet import Fernet

class ModelSecurity:
    def __init__(self, weights_dir: Path):
        self.weights_dir = weights_dir
        self.key = self._load_or_generate_key()
    
    def encrypt_model(self, model_path: Path) -> Path:
        """Encrypt model weights for storage"""
        
        cipher = Fernet(self.key)
        
        # Read model file
        with open(model_path, "rb") as f:
            model_data = f.read()
        
        # Encrypt
        encrypted_data = cipher.encrypt(model_data)
        
        # Save encrypted version
        encrypted_path = model_path.with_suffix(".encrypted")
        with open(encrypted_path, "wb") as f:
            f.write(encrypted_data)
        
        # Remove original
        model_path.unlink()
        
        return encrypted_path
    
    def decrypt_model(self, encrypted_path: Path) -> bytes:
        """Decrypt model weights for use"""
        
        cipher = Fernet(self.key)
        
        with open(encrypted_path, "rb") as f:
            encrypted_data = f.read()
        
        return cipher.decrypt(encrypted_data)
    
    def verify_integrity(self, model_path: Path, expected_hash: str) -> bool:
        """Verify model hasn't been tampered with"""
        
        sha256_hash = hashlib.sha256()
        
        with open(model_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        
        return sha256_hash.hexdigest() == expected_hash
```

## Deployment Strategies

### Model Serving Architecture

```python
class ModelServingManager:
    def __init__(self, weights_dir: Path):
        self.weights_dir = weights_dir
        self.model_registry = {}
        self.serving_endpoints = {}
    
    def deploy_model(self, 
                    model_id: str,
                    deployment_type: str = "rest_api",
                    replicas: int = 1):
        """Deploy model for serving"""
        
        if deployment_type == "rest_api":
            return self._deploy_rest_api(model_id, replicas)
        elif deployment_type == "grpc":
            return self._deploy_grpc(model_id, replicas)
        elif deployment_type == "triton":
            return self._deploy_triton(model_id, replicas)
    
    def _deploy_triton(self, model_id: str, replicas: int):
        """Deploy using NVIDIA Triton Inference Server"""
        
        # Create model repository structure
        model_repo = self.weights_dir / "triton_models" / model_id
        model_repo.mkdir(parents=True, exist_ok=True)
        
        # Create config.pbtxt
        config = f"""
        name: "{model_id}"
        platform: "pytorch_libtorch"
        max_batch_size: 8
        input [
          {{
            name: "input_ids"
            data_type: TYPE_INT32
            dims: [-1]
          }}
        ]
        output [
          {{
            name: "output"
            data_type: TYPE_FP32
            dims: [-1, -1]
          }}
        ]
        instance_group [
          {{
            count: {replicas}
            kind: KIND_GPU
          }}
        ]
        """
        
        (model_repo / "config.pbtxt").write_text(config)
        
        # Copy model weights
        model_version = model_repo / "1"
        model_version.mkdir(exist_ok=True)
        
        # Start Triton server
        import subprocess
        process = subprocess.Popen([
            "tritonserver",
            "--model-repository", str(self.weights_dir / "triton_models")
        ])
        
        return {"endpoint": "localhost:8001", "process": process}
```

## Monitoring and Metrics

### Model Performance Tracking

```python
class ModelMetrics:
    def __init__(self):
        self.metrics = defaultdict(list)
    
    def record_inference(self, 
                        model_id: str,
                        latency_ms: float,
                        tokens_processed: int,
                        memory_mb: float):
        """Record inference metrics"""
        
        self.metrics[model_id].append({
            "timestamp": time.time(),
            "latency_ms": latency_ms,
            "tokens_per_second": tokens_processed / (latency_ms / 1000),
            "memory_mb": memory_mb
        })
    
    def get_statistics(self, model_id: str):
        """Calculate performance statistics"""
        
        data = self.metrics[model_id]
        if not data:
            return {}
        
        latencies = [m["latency_ms"] for m in data]
        throughputs = [m["tokens_per_second"] for m in data]
        
        return {
            "avg_latency_ms": statistics.mean(latencies),
            "p95_latency_ms": np.percentile(latencies, 95),
            "p99_latency_ms": np.percentile(latencies, 99),
            "avg_throughput": statistics.mean(throughputs),
            "total_inferences": len(data)
        }
```

## Best Practices

1. **Version Everything**: Track model versions with training configs and datasets
2. **Checksum Verification**: Always verify model integrity before loading
3. **Lazy Loading**: Load models on-demand to optimize memory usage
4. **Cache Management**: Implement LRU caching for frequently used models
5. **Compression**: Use quantization for deployment when possible
6. **Security**: Encrypt sensitive models and verify signatures
7. **Monitoring**: Track inference metrics and model drift
8. **Documentation**: Document model provenance and training procedures
9. **Testing**: Validate model outputs after loading or migration
10. **Backup Strategy**: Maintain redundant copies of critical models