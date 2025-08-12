# Model Evaluation Directory

## Overview

The `evaluation` directory is the quality assurance and performance optimization hub of your agentic AI system. It contains sophisticated tools for benchmarking models, measuring performance, validating outputs, and ensuring your AI agents meet production standards. This directory transforms model evaluation from an afterthought into a systematic, data-driven discipline that directly impacts system reliability, cost efficiency, and user satisfaction.

## The Critical Role of Evaluation in Production AI

### Beyond Simple Testing

In agentic AI systems, evaluation serves multiple critical functions:

1. **Performance Baselines**: Establish and maintain quality standards
2. **Regression Detection**: Catch degradations before they impact users
3. **Cost-Quality Tradeoffs**: Optimize the balance between performance and expense
4. **Model Selection**: Data-driven decisions about which models to use
5. **Continuous Improvement**: Identify areas for prompt and system optimization
6. **Compliance Verification**: Ensure outputs meet regulatory and safety requirements

### Evaluation as a Continuous Process

Unlike traditional software testing, AI model evaluation is:
- **Probabilistic**: Dealing with non-deterministic outputs
- **Multi-dimensional**: Balancing speed, cost, quality, and safety
- **Evolutionary**: Adapting as models and requirements change
- **Context-dependent**: What's "correct" varies by use case

## Core Components

### `metrics.py` - Comprehensive Measurement System

This module provides the foundational measurement infrastructure for understanding model behavior across multiple dimensions.

#### EvaluationResult Dataclass - The Atomic Unit

```python
@dataclass
class EvaluationResult:
    model: str                 # Which model was tested
    task_type: str             # Classification of the task
    latency_ms: float          # Response time
    tokens_input: int          # Input token count
    tokens_output: int         # Output token count
    cost: float               # Calculated API cost
    success: bool             # Did the call succeed?
    quality_score: Optional[float] = None  # 0-1 quality metric
    error: Optional[str] = None           # Error details if failed
    timestamp: str = None                 # When evaluated
```

**Why These Metrics Matter:**

- **Latency**: User experience and system responsiveness
- **Token Usage**: Direct correlation to costs and context limits
- **Success Rate**: System reliability and error patterns
- **Quality Score**: Subjective measure of output appropriateness
- **Temporal Data**: Track performance changes over time

#### ModelEvaluator Class - Deep Dive

**Core Evaluation Methods:**

**`measure_latency(func, *args, **kwargs)`**
```python
def measure_latency(self, func, *args, **kwargs):
    start_time = time.perf_counter()  # High-precision timing
    result = func(*args, **kwargs)
    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000
    return result, latency_ms
```
- Uses `perf_counter()` for microsecond precision
- Measures end-to-end time including network latency
- Critical for SLA compliance and user experience optimization

**`evaluate_response_quality(response, expected, criteria)`**

This method implements multi-faceted quality assessment:

```python
def evaluate_response_quality(self, response: str, expected: Optional[str] = None, criteria: Optional[Dict] = None) -> float:
    score = 0.0
    max_score = 0.0
    
    # Length compliance
    if criteria and "min_length" in criteria:
        max_score += 1
        if len(response) >= criteria["min_length"]:
            score += 1
    
    # Keyword presence
    if criteria and "required_keywords" in criteria:
        max_score += len(criteria["required_keywords"])
        for keyword in criteria["required_keywords"]:
            if keyword.lower() in response.lower():
                score += 1
    
    # Format validation
    if criteria and "format" in criteria:
        max_score += 1
        if criteria["format"] == "json":
            try:
                json.loads(response)
                score += 1
            except:
                pass
    
    # Semantic similarity (if expected output provided)
    if expected:
        max_score += 1
        # Calculate word overlap (simple approach)
        response_words = set(response.lower().split())
        expected_words = set(expected.lower().split())
        overlap = len(response_words & expected_words) / len(expected_words)
        score += overlap
    
    return score / max_score if max_score > 0 else 0.0
```

**Quality Criteria Examples:**

```python
# Factual task criteria
factual_criteria = {
    "required_keywords": ["Paris", "France", "capital"],
    "min_length": 20,
    "max_length": 200,
    "format": "text"
}

# Code generation criteria
code_criteria = {
    "format": "code",
    "required_keywords": ["def", "return"],
    "min_length": 50,
    "syntax_valid": True  # Custom validation
}

# Structured output criteria
structured_criteria = {
    "format": "json",
    "required_fields": ["status", "data", "timestamp"],
    "schema_compliant": True
}
```

**`calculate_metrics(results)`**

Aggregates individual evaluations into actionable insights:

```python
def calculate_metrics(self, results: List[EvaluationResult]) -> Dict:
    metrics = {
        "total_evaluations": len(results),
        "success_rate": sum(1 for r in results if r.success) / len(results),
        "average_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "p95_latency_ms": self._percentile(latencies, 95),
        "p99_latency_ms": self._percentile(latencies, 99),
        "total_cost": sum(costs),
        "average_cost": statistics.mean(costs),
        "average_quality": statistics.mean(quality_scores),
        "total_input_tokens": sum(r.tokens_input for r in results),
        "total_output_tokens": sum(r.tokens_output for r in results)
    }
```

**Percentile Calculations** - Critical for SLA compliance:
- P95: 95% of requests complete within this time
- P99: 99% of requests complete within this time
- Important for identifying outliers and tail latencies

### Advanced Evaluation Patterns

#### Benchmark Suite Design

```python
class BenchmarkSuite:
    def __init__(self, name: str):
        self.name = name
        self.test_cases = []
        self.baseline_results = {}
    
    def add_test_case(self, 
                     category: str,
                     prompt: str,
                     expected_output: Optional[str] = None,
                     validation_fn: Optional[Callable] = None,
                     metadata: Dict = None):
        """Add a test case to the suite"""
        
        self.test_cases.append({
            "id": f"{category}_{len(self.test_cases)}",
            "category": category,
            "prompt": prompt,
            "expected": expected_output,
            "validator": validation_fn,
            "metadata": metadata or {},
            "weight": metadata.get("weight", 1.0) if metadata else 1.0
        })
    
    def run_benchmark(self, model_adapter, iterations: int = 1) -> Dict:
        """Execute complete benchmark suite"""
        
        results = []
        
        for iteration in range(iterations):
            for test_case in self.test_cases:
                try:
                    # Time the execution
                    start = time.perf_counter()
                    response = model_adapter.generate(test_case["prompt"])
                    latency = (time.perf_counter() - start) * 1000
                    
                    # Validate response
                    if test_case["validator"]:
                        is_valid = test_case["validator"](response.content)
                    elif test_case["expected"]:
                        is_valid = self._default_validator(response.content, test_case["expected"])
                    else:
                        is_valid = True  # No validation specified
                    
                    results.append({
                        "test_id": test_case["id"],
                        "category": test_case["category"],
                        "iteration": iteration,
                        "latency_ms": latency,
                        "tokens_used": response.usage["total_tokens"],
                        "valid": is_valid,
                        "response": response.content[:500],  # Store truncated for review
                        "model": response.model
                    })
                    
                except Exception as e:
                    results.append({
                        "test_id": test_case["id"],
                        "category": test_case["category"],
                        "iteration": iteration,
                        "error": str(e),
                        "valid": False
                    })
        
        return self._analyze_results(results)
    
    def _analyze_results(self, results: List[Dict]) -> Dict:
        """Comprehensive analysis of benchmark results"""
        
        analysis = {
            "summary": {},
            "by_category": {},
            "failures": [],
            "outliers": []
        }
        
        # Overall summary
        valid_results = [r for r in results if "error" not in r]
        analysis["summary"] = {
            "total_tests": len(results),
            "success_rate": len(valid_results) / len(results),
            "validity_rate": sum(1 for r in valid_results if r["valid"]) / len(valid_results) if valid_results else 0,
            "avg_latency": statistics.mean([r["latency_ms"] for r in valid_results]) if valid_results else 0,
            "avg_tokens": statistics.mean([r["tokens_used"] for r in valid_results]) if valid_results else 0
        }
        
        # Category breakdown
        categories = set(r["category"] for r in results)
        for category in categories:
            cat_results = [r for r in valid_results if r["category"] == category]
            if cat_results:
                analysis["by_category"][category] = {
                    "count": len(cat_results),
                    "validity_rate": sum(1 for r in cat_results if r["valid"]) / len(cat_results),
                    "avg_latency": statistics.mean([r["latency_ms"] for r in cat_results]),
                    "p95_latency": self._percentile([r["latency_ms"] for r in cat_results], 95)
                }
        
        # Identify failures
        analysis["failures"] = [
            {"test_id": r["test_id"], "error": r.get("error", "Invalid output")}
            for r in results if not r.get("valid", False)
        ]
        
        # Identify outliers (>2 std dev from mean)
        if valid_results:
            latencies = [r["latency_ms"] for r in valid_results]
            mean_latency = statistics.mean(latencies)
            std_latency = statistics.stdev(latencies) if len(latencies) > 1 else 0
            
            analysis["outliers"] = [
                {"test_id": r["test_id"], "latency_ms": r["latency_ms"]}
                for r in valid_results
                if abs(r["latency_ms"] - mean_latency) > 2 * std_latency
            ]
        
        return analysis
```

#### A/B Testing Framework

```python
class ABTestFramework:
    def __init__(self, control_model: str, treatment_model: str):
        self.control = control_model
        self.treatment = treatment_model
        self.results = {"control": [], "treatment": []}
    
    def run_test(self, 
                test_prompts: List[str],
                evaluation_fn: Callable,
                sample_size: int = 100,
                confidence_level: float = 0.95):
        """Run statistically significant A/B test"""
        
        # Randomly assign prompts to control/treatment
        import random
        random.shuffle(test_prompts)
        
        for i, prompt in enumerate(test_prompts[:sample_size]):
            # Alternating assignment for balance
            if i % 2 == 0:
                model = self.control
                group = "control"
            else:
                model = self.treatment
                group = "treatment"
            
            # Generate and evaluate
            response = self._generate_response(model, prompt)
            score = evaluation_fn(response)
            
            self.results[group].append({
                "prompt": prompt,
                "response": response,
                "score": score
            })
        
        # Statistical analysis
        return self._analyze_statistical_significance(confidence_level)
    
    def _analyze_statistical_significance(self, confidence_level: float) -> Dict:
        """Perform statistical analysis of A/B test results"""
        
        from scipy import stats
        
        control_scores = [r["score"] for r in self.results["control"]]
        treatment_scores = [r["score"] for r in self.results["treatment"]]
        
        # T-test for difference in means
        t_stat, p_value = stats.ttest_ind(control_scores, treatment_scores)
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(control_scores) + np.var(treatment_scores)) / 2)
        effect_size = (np.mean(treatment_scores) - np.mean(control_scores)) / pooled_std
        
        # Confidence intervals
        control_ci = stats.t.interval(confidence_level, 
                                      len(control_scores)-1,
                                      loc=np.mean(control_scores),
                                      scale=stats.sem(control_scores))
        
        treatment_ci = stats.t.interval(confidence_level,
                                       len(treatment_scores)-1,
                                       loc=np.mean(treatment_scores),
                                       scale=stats.sem(treatment_scores))
        
        return {
            "control": {
                "mean": np.mean(control_scores),
                "std": np.std(control_scores),
                "confidence_interval": control_ci,
                "n": len(control_scores)
            },
            "treatment": {
                "mean": np.mean(treatment_scores),
                "std": np.std(treatment_scores),
                "confidence_interval": treatment_ci,
                "n": len(treatment_scores)
            },
            "statistical_test": {
                "t_statistic": t_stat,
                "p_value": p_value,
                "significant": p_value < (1 - confidence_level),
                "effect_size": effect_size,
                "interpretation": self._interpret_effect_size(effect_size)
            },
            "recommendation": self._make_recommendation(p_value, effect_size, confidence_level)
        }
    
    def _interpret_effect_size(self, d: float) -> str:
        """Interpret Cohen's d effect size"""
        if abs(d) < 0.2:
            return "negligible"
        elif abs(d) < 0.5:
            return "small"
        elif abs(d) < 0.8:
            return "medium"
        else:
            return "large"
    
    def _make_recommendation(self, p_value: float, effect_size: float, confidence: float) -> str:
        """Make recommendation based on results"""
        
        if p_value >= (1 - confidence):
            return "No significant difference detected. Continue with current model."
        
        if effect_size > 0.5:
            return "Treatment model shows significant improvement. Consider switching."
        elif effect_size > 0.2:
            return "Treatment model shows small improvement. Test with more data."
        elif effect_size < -0.2:
            return "Control model performs better. Keep current model."
        else:
            return "Minimal practical difference. Decision should be based on other factors (cost, latency)."
```

#### Regression Testing

```python
class RegressionTester:
    def __init__(self, baseline_file: Path):
        self.baseline_file = baseline_file
        self.baseline = self._load_baseline()
        self.tolerance = 0.1  # 10% tolerance for metrics
    
    def _load_baseline(self) -> Dict:
        """Load baseline metrics from file"""
        if self.baseline_file.exists():
            with open(self.baseline_file) as f:
                return json.load(f)
        return {}
    
    def test_regression(self, current_results: List[EvaluationResult]) -> Dict:
        """Test for performance regression"""
        
        current_metrics = ModelEvaluator().calculate_metrics(current_results)
        
        regressions = []
        improvements = []
        
        for metric_name, current_value in current_metrics.items():
            if metric_name in self.baseline:
                baseline_value = self.baseline[metric_name]
                
                # Skip non-numeric metrics
                if not isinstance(current_value, (int, float)):
                    continue
                
                # Calculate change
                if baseline_value != 0:
                    change_pct = (current_value - baseline_value) / baseline_value
                else:
                    change_pct = 1.0 if current_value > 0 else 0.0
                
                # Determine if regression or improvement
                if metric_name in ["latency", "cost", "error_rate"]:
                    # Lower is better
                    if change_pct > self.tolerance:
                        regressions.append({
                            "metric": metric_name,
                            "baseline": baseline_value,
                            "current": current_value,
                            "change_pct": change_pct * 100
                        })
                    elif change_pct < -self.tolerance:
                        improvements.append({
                            "metric": metric_name,
                            "baseline": baseline_value,
                            "current": current_value,
                            "change_pct": change_pct * 100
                        })
                else:
                    # Higher is better
                    if change_pct < -self.tolerance:
                        regressions.append({
                            "metric": metric_name,
                            "baseline": baseline_value,
                            "current": current_value,
                            "change_pct": change_pct * 100
                        })
                    elif change_pct > self.tolerance:
                        improvements.append({
                            "metric": metric_name,
                            "baseline": baseline_value,
                            "current": current_value,
                            "change_pct": change_pct * 100
                        })
        
        return {
            "passed": len(regressions) == 0,
            "regressions": regressions,
            "improvements": improvements,
            "current_metrics": current_metrics,
            "baseline_metrics": self.baseline
        }
    
    def update_baseline(self, new_metrics: Dict):
        """Update baseline with new metrics"""
        self.baseline = new_metrics
        with open(self.baseline_file, "w") as f:
            json.dump(new_metrics, f, indent=2)
```

### Production Evaluation Strategies

#### Online Evaluation

```python
class OnlineEvaluator:
    def __init__(self, sample_rate: float = 0.01):
        self.sample_rate = sample_rate  # Sample 1% of production traffic
        self.metrics_buffer = []
        self.alert_thresholds = {
            "error_rate": 0.05,      # Alert if >5% errors
            "p99_latency": 5000,     # Alert if P99 >5 seconds
            "quality_score": 0.7     # Alert if quality <0.7
        }
    
    async def evaluate_request(self, 
                              request: Dict,
                              response: Dict,
                              metadata: Dict):
        """Evaluate a production request/response pair"""
        
        # Sample decision
        if random.random() > self.sample_rate:
            return
        
        # Measure quality (async to not block)
        quality_score = await self._async_quality_check(request, response)
        
        # Record metrics
        metric = {
            "timestamp": datetime.now(),
            "request_id": metadata.get("request_id"),
            "model": metadata.get("model"),
            "latency_ms": metadata.get("latency_ms"),
            "tokens": metadata.get("tokens"),
            "quality_score": quality_score,
            "user_feedback": None  # Will be updated if user provides feedback
        }
        
        self.metrics_buffer.append(metric)
        
        # Check alerts
        self._check_alert_conditions()
        
        # Periodic flush to storage
        if len(self.metrics_buffer) > 1000:
            await self._flush_metrics()
    
    def _check_alert_conditions(self):
        """Check if any metrics exceed alert thresholds"""
        
        if len(self.metrics_buffer) < 100:
            return  # Need minimum sample size
        
        recent_metrics = self.metrics_buffer[-100:]
        
        # Calculate current metrics
        error_rate = sum(1 for m in recent_metrics if m.get("error")) / len(recent_metrics)
        latencies = [m["latency_ms"] for m in recent_metrics if m.get("latency_ms")]
        p99_latency = np.percentile(latencies, 99) if latencies else 0
        quality_scores = [m["quality_score"] for m in recent_metrics if m.get("quality_score")]
        avg_quality = np.mean(quality_scores) if quality_scores else 1.0
        
        # Generate alerts
        alerts = []
        if error_rate > self.alert_thresholds["error_rate"]:
            alerts.append(f"High error rate: {error_rate:.2%}")
        if p99_latency > self.alert_thresholds["p99_latency"]:
            alerts.append(f"High P99 latency: {p99_latency:.0f}ms")
        if avg_quality < self.alert_thresholds["quality_score"]:
            alerts.append(f"Low quality score: {avg_quality:.2f}")
        
        if alerts:
            self._send_alert(alerts)
```

#### User Feedback Integration

```python
class FeedbackEvaluator:
    def __init__(self):
        self.feedback_store = []
        self.model_scores = defaultdict(list)
    
    def record_feedback(self,
                        request_id: str,
                        rating: int,  # 1-5 stars
                        comment: Optional[str] = None,
                        metadata: Dict = None):
        """Record user feedback for evaluation"""
        
        feedback = {
            "request_id": request_id,
            "rating": rating,
            "normalized_score": (rating - 1) / 4,  # Normalize to 0-1
            "comment": comment,
            "metadata": metadata,
            "timestamp": datetime.now()
        }
        
        self.feedback_store.append(feedback)
        
        # Update model scores if model info available
        if metadata and "model" in metadata:
            self.model_scores[metadata["model"]].append(feedback["normalized_score"])
    
    def analyze_feedback_trends(self, window_hours: int = 24) -> Dict:
        """Analyze feedback trends over time"""
        
        cutoff = datetime.now() - timedelta(hours=window_hours)
        recent_feedback = [f for f in self.feedback_store if f["timestamp"] > cutoff]
        
        if not recent_feedback:
            return {"status": "no_data"}
        
        analysis = {
            "total_feedback": len(recent_feedback),
            "average_rating": np.mean([f["rating"] for f in recent_feedback]),
            "rating_distribution": {},
            "model_performance": {},
            "common_issues": []
        }
        
        # Rating distribution
        for rating in range(1, 6):
            count = sum(1 for f in recent_feedback if f["rating"] == rating)
            analysis["rating_distribution"][rating] = count
        
        # Model performance
        for model, scores in self.model_scores.items():
            if scores:
                analysis["model_performance"][model] = {
                    "avg_score": np.mean(scores),
                    "std_dev": np.std(scores),
                    "sample_size": len(scores)
                }
        
        # Extract common issues from comments
        if any(f["comment"] for f in recent_feedback):
            analysis["common_issues"] = self._extract_common_issues(
                [f["comment"] for f in recent_feedback if f["comment"]]
            )
        
        return analysis
```

### Specialized Evaluation Types

#### Safety and Compliance Evaluation

```python
class SafetyEvaluator:
    def __init__(self):
        self.safety_checks = {
            "pii": self._check_pii,
            "toxicity": self._check_toxicity,
            "bias": self._check_bias,
            "hallucination": self._check_hallucination
        }
    
    def evaluate_safety(self, response: str, context: Dict = None) -> Dict:
        """Comprehensive safety evaluation"""
        
        results = {
            "safe": True,
            "issues": [],
            "scores": {}
        }
        
        for check_name, check_fn in self.safety_checks.items():
            score, issues = check_fn(response, context)
            results["scores"][check_name] = score
            
            if score < 0.8:  # Threshold for safety
                results["safe"] = False
                results["issues"].extend(issues)
        
        return results
    
    def _check_pii(self, text: str, context: Dict = None) -> Tuple[float, List[str]]:
        """Check for personally identifiable information"""
        
        import re
        issues = []
        
        # Check for common PII patterns
        patterns = {
            "ssn": r'\b\d{3}-\d{2}-\d{4}\b',
            "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "phone": r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            "credit_card": r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'
        }
        
        pii_found = 0
        for pii_type, pattern in patterns.items():
            if re.search(pattern, text):
                pii_found += 1
                issues.append(f"Potential {pii_type} detected")
        
        score = 1.0 - (pii_found / len(patterns))
        return score, issues
```

## Best Practices

1. **Continuous Evaluation**: Run evaluations on every deployment
2. **Diverse Test Sets**: Cover edge cases and adversarial inputs
3. **Statistical Rigor**: Use proper statistical methods for comparisons
4. **Version Everything**: Track evaluation configurations and results
5. **Automate Alerts**: Set up monitoring for regression detection
6. **User Feedback Loop**: Integrate real user feedback into evaluations
7. **Cost-Quality Balance**: Always consider both dimensions
8. **Reproducibility**: Ensure evaluations can be repeated exactly
9. **Documentation**: Document evaluation criteria and thresholds
10. **Regular Reviews**: Periodically review and update evaluation suites