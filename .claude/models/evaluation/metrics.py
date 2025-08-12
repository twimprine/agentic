import time
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import statistics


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
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()


class ModelEvaluator:
    
    def __init__(self):
        self.results: List[EvaluationResult] = []
        self.benchmarks: Dict[str, Any] = {}
        
    def measure_latency(self, func, *args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000
        return result, latency_ms
    
    def evaluate_response_quality(self, response: str, expected: Optional[str] = None, criteria: Optional[Dict] = None) -> float:
        score = 0.0
        max_score = 0.0
        
        # Length check
        if criteria and "min_length" in criteria:
            max_score += 1
            if len(response) >= criteria["min_length"]:
                score += 1
                
        if criteria and "max_length" in criteria:
            max_score += 1
            if len(response) <= criteria["max_length"]:
                score += 1
        
        # Content checks
        if criteria and "required_keywords" in criteria:
            max_score += len(criteria["required_keywords"])
            for keyword in criteria["required_keywords"]:
                if keyword.lower() in response.lower():
                    score += 1
        
        # Format checks
        if criteria and "format" in criteria:
            max_score += 1
            if criteria["format"] == "json":
                try:
                    json.loads(response)
                    score += 1
                except:
                    pass
            elif criteria["format"] == "list":
                if response.count('\n') > 0 or response.count('- ') > 0:
                    score += 1
        
        # Similarity to expected (if provided)
        if expected:
            max_score += 1
            # Simple word overlap similarity
            response_words = set(response.lower().split())
            expected_words = set(expected.lower().split())
            if len(expected_words) > 0:
                overlap = len(response_words & expected_words) / len(expected_words)
                score += overlap
        
        return score / max_score if max_score > 0 else 0.0
    
    def calculate_metrics(self, results: List[EvaluationResult]) -> Dict:
        if not results:
            return {}
        
        latencies = [r.latency_ms for r in results if r.success]
        costs = [r.cost for r in results]
        quality_scores = [r.quality_score for r in results if r.quality_score is not None]
        
        metrics = {
            "total_evaluations": len(results),
            "success_rate": sum(1 for r in results if r.success) / len(results),
            "average_latency_ms": statistics.mean(latencies) if latencies else 0,
            "median_latency_ms": statistics.median(latencies) if latencies else 0,
            "p95_latency_ms": self._percentile(latencies, 95) if latencies else 0,
            "p99_latency_ms": self._percentile(latencies, 99) if latencies else 0,
            "total_cost": sum(costs),
            "average_cost": statistics.mean(costs) if costs else 0,
            "average_quality": statistics.mean(quality_scores) if quality_scores else None,
            "total_input_tokens": sum(r.tokens_input for r in results),
            "total_output_tokens": sum(r.tokens_output for r in results)
        }
        
        # Group by model
        model_metrics = {}
        for result in results:
            if result.model not in model_metrics:
                model_metrics[result.model] = []
            model_metrics[result.model].append(result)
        
        metrics["by_model"] = {}
        for model, model_results in model_metrics.items():
            metrics["by_model"][model] = self.calculate_metrics(model_results)
        
        return metrics
    
    def _percentile(self, data: List[float], percentile: float) -> float:
        if not data:
            return 0
        sorted_data = sorted(data)
        index = (len(sorted_data) - 1) * (percentile / 100)
        lower = int(index)
        upper = lower + 1
        
        if upper >= len(sorted_data):
            return sorted_data[lower]
        
        weight = index - lower
        return sorted_data[lower] * (1 - weight) + sorted_data[upper] * weight
    
    def run_benchmark(self, models: List[str], test_cases: List[Dict], adapter_factory) -> Dict:
        benchmark_results = []
        
        for model in models:
            adapter = adapter_factory(model)
            
            for test_case in test_cases:
                prompt = test_case["prompt"]
                expected = test_case.get("expected")
                criteria = test_case.get("criteria", {})
                task_type = test_case.get("type", "general")
                
                try:
                    # Measure performance
                    response, latency_ms = self.measure_latency(
                        adapter.generate,
                        prompt
                    )
                    
                    # Calculate quality
                    quality_score = self.evaluate_response_quality(
                        response.content,
                        expected,
                        criteria
                    )
                    
                    result = EvaluationResult(
                        model=model,
                        task_type=task_type,
                        latency_ms=latency_ms,
                        tokens_input=response.usage.get("input_tokens", 0),
                        tokens_output=response.usage.get("output_tokens", 0),
                        cost=self._calculate_cost(response.usage, model),
                        success=True,
                        quality_score=quality_score
                    )
                    
                except Exception as e:
                    result = EvaluationResult(
                        model=model,
                        task_type=task_type,
                        latency_ms=0,
                        tokens_input=0,
                        tokens_output=0,
                        cost=0,
                        success=False,
                        error=str(e)
                    )
                
                benchmark_results.append(result)
                self.results.append(result)
        
        # Calculate and store benchmark metrics
        metrics = self.calculate_metrics(benchmark_results)
        self.benchmarks[datetime.now().isoformat()] = metrics
        
        return metrics
    
    def _calculate_cost(self, usage: Dict, model: str) -> float:
        # Load pricing from model registry
        try:
            with open("../model_registry.json", "r") as f:
                registry = json.load(f)
                model_info = registry["models"].get(model, {})
                
            input_cost = model_info.get("cost_per_1k_input", 0) * (usage.get("input_tokens", 0) / 1000)
            output_cost = model_info.get("cost_per_1k_output", 0) * (usage.get("output_tokens", 0) / 1000)
            
            return input_cost + output_cost
        except:
            return 0.0
    
    def compare_models(self, models: List[str]) -> Dict:
        comparison = {
            "models": models,
            "winner": None,
            "comparison": {}
        }
        
        model_results = {}
        for model in models:
            model_results[model] = [r for r in self.results if r.model == model]
        
        # Compare key metrics
        for model in models:
            if not model_results[model]:
                continue
                
            metrics = self.calculate_metrics(model_results[model])
            comparison["comparison"][model] = {
                "success_rate": metrics["success_rate"],
                "avg_latency": metrics["average_latency_ms"],
                "avg_cost": metrics["average_cost"],
                "avg_quality": metrics.get("average_quality")
            }
        
        # Determine winner based on weighted score
        best_score = -1
        for model, metrics in comparison["comparison"].items():
            score = (
                metrics["success_rate"] * 0.3 +
                (1 / (metrics["avg_latency"] / 1000)) * 0.2 +  # Lower latency is better
                (1 / (metrics["avg_cost"] + 0.001)) * 0.2 +  # Lower cost is better
                (metrics["avg_quality"] or 0) * 0.3
            )
            if score > best_score:
                best_score = score
                comparison["winner"] = model
        
        return comparison
    
    def export_results(self, filepath: str):
        export_data = {
            "timestamp": datetime.now().isoformat(),
            "results": [asdict(r) for r in self.results],
            "benchmarks": self.benchmarks,
            "summary": self.calculate_metrics(self.results)
        }
        
        with open(filepath, "w") as f:
            json.dump(export_data, f, indent=2)