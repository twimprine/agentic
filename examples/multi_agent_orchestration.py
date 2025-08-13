"""
Multi-Agent Orchestration Examples for the Agentic AI System

This file demonstrates advanced multi-agent coordination patterns including
sequential processing, parallel execution, hierarchical delegation, and consensus building.
"""

import asyncio
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from models.adapters.base_adapter import ModelConfig, BaseModelAdapter
from models.utils.response_parser import ResponseParser, OutputFormat


# Agent Type Definitions
class AgentRole(Enum):
    PLANNER = "planner"
    EXECUTOR = "executor"
    VALIDATOR = "validator"
    RESEARCHER = "researcher"
    CODE_REVIEWER = "code_reviewer"
    DOCUMENTER = "documenter"
    OPTIMIZER = "optimizer"


@dataclass
class Task:
    """Represents a task to be processed by agents."""
    id: str
    description: str
    type: str
    priority: int
    dependencies: List[str] = None
    metadata: Dict[str, Any] = None


@dataclass
class TaskResult:
    """Represents the result of a task execution."""
    task_id: str
    success: bool
    output: Any
    agent: str
    execution_time: float
    error: Optional[str] = None


class BaseAgent:
    """Base class for all agent types."""
    
    def __init__(self, name: str, role: AgentRole, adapter: BaseModelAdapter):
        self.name = name
        self.role = role
        self.adapter = adapter
        self.parser = ResponseParser()
        
        # Load system prompt based on role
        self.system_prompt = self._get_system_prompt()
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for the agent's role."""
        prompts = {
            AgentRole.PLANNER: "You are a strategic planning agent. Break down complex tasks into actionable steps.",
            AgentRole.EXECUTOR: "You are an execution agent. Complete tasks efficiently and report results clearly.",
            AgentRole.VALIDATOR: "You are a validation agent. Verify task completion and ensure quality standards.",
            AgentRole.RESEARCHER: "You are a research agent. Gather and analyze information comprehensively.",
            AgentRole.CODE_REVIEWER: "You are a code review agent. Analyze code for bugs and improvements.",
            AgentRole.DOCUMENTER: "You are a documentation agent. Create clear and comprehensive documentation.",
            AgentRole.OPTIMIZER: "You are an optimization agent. Identify and implement improvements."
        }
        return prompts.get(self.role, "You are a helpful AI assistant.")
    
    async def process(self, task: Task) -> TaskResult:
        """Process a task and return the result."""
        start_time = asyncio.get_event_loop().time()
        
        try:
            # Build prompt with system context
            prompt = f"{self.system_prompt}\n\nTask: {task.description}"
            if task.metadata:
                prompt += f"\nContext: {json.dumps(task.metadata)}"
            
            # Generate response
            response = await self.adapter.generate(prompt)
            
            # Parse response
            parsed = self.parser.parse(response.content)
            
            execution_time = asyncio.get_event_loop().time() - start_time
            
            return TaskResult(
                task_id=task.id,
                success=True,
                output=parsed.content,
                agent=self.name,
                execution_time=execution_time
            )
            
        except Exception as e:
            execution_time = asyncio.get_event_loop().time() - start_time
            return TaskResult(
                task_id=task.id,
                success=False,
                output=None,
                agent=self.name,
                execution_time=execution_time,
                error=str(e)
            )


class PlanningAgent(BaseAgent):
    """Agent specialized in breaking down complex tasks into steps."""
    
    async def create_plan(self, objective: str) -> List[Task]:
        """Create a plan of tasks to achieve the objective."""
        prompt = f"""
        {self.system_prompt}
        
        Objective: {objective}
        
        Create a detailed plan with specific tasks. Return as JSON:
        {{
            "tasks": [
                {{
                    "id": "task_1",
                    "description": "...",
                    "type": "research|code|document|review",
                    "priority": 1-5,
                    "dependencies": []
                }}
            ]
        }}
        """
        
        response = await self.adapter.generate(prompt)
        parsed = self.parser.parse(response.content, OutputFormat.JSON)
        
        if parsed.content and "tasks" in parsed.content:
            tasks = []
            for task_data in parsed.content["tasks"]:
                tasks.append(Task(**task_data))
            return tasks
        
        return []


class ExecutionAgent(BaseAgent):
    """Agent specialized in executing specific tasks."""
    
    async def execute(self, task: Task, context: Dict = None) -> TaskResult:
        """Execute a specific task with given context."""
        prompt = f"""
        {self.system_prompt}
        
        Task: {task.description}
        Type: {task.type}
        Priority: {task.priority}
        """
        
        if context:
            prompt += f"\nPrevious Results: {json.dumps(context)}"
        
        return await self.process(task)


class ValidationAgent(BaseAgent):
    """Agent specialized in validating task results."""
    
    async def validate(self, result: TaskResult, criteria: Dict = None) -> Dict:
        """Validate a task result against criteria."""
        prompt = f"""
        {self.system_prompt}
        
        Validate the following result:
        Task ID: {result.task_id}
        Output: {result.output}
        
        Criteria: {json.dumps(criteria) if criteria else 'Standard quality checks'}
        
        Return validation as JSON:
        {{
            "valid": true/false,
            "score": 0-100,
            "issues": [],
            "suggestions": []
        }}
        """
        
        response = await self.adapter.generate(prompt)
        parsed = self.parser.parse(response.content, OutputFormat.JSON)
        
        if parsed.content:
            return parsed.content
        
        return {"valid": False, "score": 0, "issues": ["Failed to validate"], "suggestions": []}


class AgentOrchestrator:
    """Orchestrates multiple agents to complete complex tasks."""
    
    def __init__(self):
        self.agents: Dict[AgentRole, BaseAgent] = {}
        self.task_queue: List[Task] = []
        self.results: Dict[str, TaskResult] = {}
    
    def register_agent(self, agent: BaseAgent):
        """Register an agent with the orchestrator."""
        self.agents[agent.role] = agent
    
    async def execute_sequential(self, tasks: List[Task]) -> List[TaskResult]:
        """Execute tasks sequentially, each building on the previous."""
        results = []
        context = {}
        
        for task in tasks:
            print(f"Executing task {task.id} sequentially...")
            
            # Select appropriate agent
            agent = self._select_agent_for_task(task)
            
            # Execute with context from previous tasks
            result = await agent.execute(task, context)
            results.append(result)
            
            # Update context for next task
            if result.success:
                context[task.id] = result.output
            
            # Validate result
            if AgentRole.VALIDATOR in self.agents:
                validation = await self.agents[AgentRole.VALIDATOR].validate(result)
                print(f"  Validation: {validation}")
        
        return results
    
    async def execute_parallel(self, tasks: List[Task]) -> List[TaskResult]:
        """Execute multiple tasks in parallel."""
        print(f"Executing {len(tasks)} tasks in parallel...")
        
        # Create coroutines for each task
        coroutines = []
        for task in tasks:
            agent = self._select_agent_for_task(task)
            coroutines.append(agent.process(task))
        
        # Execute all coroutines concurrently
        results = await asyncio.gather(*coroutines)
        
        return results
    
    async def execute_hierarchical(self, objective: str) -> Dict[str, Any]:
        """Execute tasks in a hierarchical manner with planning and delegation."""
        print(f"Hierarchical execution for: {objective}")
        
        # Step 1: Planning
        if AgentRole.PLANNER not in self.agents:
            raise ValueError("Planner agent required for hierarchical execution")
        
        planner = self.agents[AgentRole.PLANNER]
        tasks = await planner.create_plan(objective)
        print(f"  Created {len(tasks)} tasks")
        
        # Step 2: Group tasks by dependencies
        independent_tasks = [t for t in tasks if not t.dependencies]
        dependent_tasks = [t for t in tasks if t.dependencies]
        
        # Step 3: Execute independent tasks in parallel
        print("  Executing independent tasks...")
        independent_results = await self.execute_parallel(independent_tasks)
        
        # Store results
        for result in independent_results:
            self.results[result.task_id] = result
        
        # Step 4: Execute dependent tasks sequentially
        print("  Executing dependent tasks...")
        for task in dependent_tasks:
            # Wait for dependencies
            await self._wait_for_dependencies(task)
            
            # Execute task with context from dependencies
            context = self._get_dependency_context(task)
            agent = self._select_agent_for_task(task)
            result = await agent.execute(task, context)
            self.results[task.id] = result
        
        return {
            "objective": objective,
            "tasks_completed": len(self.results),
            "success_rate": sum(1 for r in self.results.values() if r.success) / len(self.results),
            "results": self.results
        }
    
    async def execute_with_consensus(self, task: Task, num_agents: int = 3) -> TaskResult:
        """Execute a task with multiple agents and build consensus."""
        print(f"Building consensus for task {task.id} with {num_agents} agents...")
        
        # Get multiple agents of the same type
        agent_type = self._determine_agent_type(task)
        
        # Create multiple instances with different parameters
        agents = []
        for i in range(num_agents):
            config = ModelConfig(
                model_name="gpt-3.5-turbo",
                temperature=0.3 + (i * 0.2),  # Vary temperature
                max_tokens=500
            )
            # Note: In real usage, create adapter with actual API key
            # adapter = create_adapter(config)
            # agent = BaseAgent(f"agent_{i}", agent_type, adapter)
            # agents.append(agent)
        
        # Execute task with all agents
        results = []
        # for agent in agents:
        #     result = await agent.process(task)
        #     results.append(result)
        
        # Build consensus
        consensus = self._build_consensus(results)
        
        return consensus
    
    def _select_agent_for_task(self, task: Task) -> BaseAgent:
        """Select the most appropriate agent for a task."""
        task_type_mapping = {
            "research": AgentRole.RESEARCHER,
            "code": AgentRole.CODE_REVIEWER,
            "document": AgentRole.DOCUMENTER,
            "optimize": AgentRole.OPTIMIZER,
            "plan": AgentRole.PLANNER,
            "execute": AgentRole.EXECUTOR,
            "validate": AgentRole.VALIDATOR
        }
        
        agent_role = task_type_mapping.get(task.type, AgentRole.EXECUTOR)
        
        if agent_role in self.agents:
            return self.agents[agent_role]
        
        # Fallback to executor if specific agent not available
        return self.agents.get(AgentRole.EXECUTOR, list(self.agents.values())[0])
    
    def _determine_agent_type(self, task: Task) -> AgentRole:
        """Determine the agent type for a task."""
        if "research" in task.description.lower():
            return AgentRole.RESEARCHER
        elif "code" in task.description.lower():
            return AgentRole.CODE_REVIEWER
        elif "document" in task.description.lower():
            return AgentRole.DOCUMENTER
        else:
            return AgentRole.EXECUTOR
    
    async def _wait_for_dependencies(self, task: Task):
        """Wait for task dependencies to complete."""
        if not task.dependencies:
            return
        
        while not all(dep in self.results for dep in task.dependencies):
            await asyncio.sleep(0.1)
    
    def _get_dependency_context(self, task: Task) -> Dict:
        """Get context from task dependencies."""
        context = {}
        if task.dependencies:
            for dep_id in task.dependencies:
                if dep_id in self.results:
                    context[dep_id] = self.results[dep_id].output
        return context
    
    def _build_consensus(self, results: List[TaskResult]) -> TaskResult:
        """Build consensus from multiple results."""
        # Simple majority voting or averaging
        successful_results = [r for r in results if r.success]
        
        if not successful_results:
            return results[0]  # Return first result if none successful
        
        # For now, return the result with median execution time
        # In practice, this would involve more sophisticated consensus building
        sorted_results = sorted(successful_results, key=lambda r: r.execution_time)
        return sorted_results[len(sorted_results) // 2]


async def example_sequential_processing():
    """Example of sequential task processing."""
    print("\n=== Sequential Processing Example ===\n")
    
    # Create mock agents (in real usage, use actual adapters)
    orchestrator = AgentOrchestrator()
    
    # Define a sequence of tasks
    tasks = [
        Task(
            id="research_1",
            description="Research best practices for REST API design",
            type="research",
            priority=1
        ),
        Task(
            id="design_1",
            description="Design REST API based on research findings",
            type="execute",
            priority=2,
            dependencies=["research_1"]
        ),
        Task(
            id="document_1",
            description="Document the API design decisions",
            type="document",
            priority=3,
            dependencies=["design_1"]
        )
    ]
    
    print("Tasks to execute:")
    for task in tasks:
        print(f"  - {task.id}: {task.description}")
    
    # In real usage, execute with actual agents
    # results = await orchestrator.execute_sequential(tasks)


async def example_parallel_execution():
    """Example of parallel task execution."""
    print("\n=== Parallel Execution Example ===\n")
    
    orchestrator = AgentOrchestrator()
    
    # Define independent tasks that can run in parallel
    tasks = [
        Task(
            id="analyze_1",
            description="Analyze user feedback data",
            type="research",
            priority=2
        ),
        Task(
            id="analyze_2",
            description="Analyze system performance metrics",
            type="research",
            priority=2
        ),
        Task(
            id="analyze_3",
            description="Analyze competitor features",
            type="research",
            priority=2
        )
    ]
    
    print("Tasks to execute in parallel:")
    for task in tasks:
        print(f"  - {task.id}: {task.description}")
    
    # Simulate parallel execution
    start_time = asyncio.get_event_loop().time()
    
    # In real usage, execute with actual agents
    # results = await orchestrator.execute_parallel(tasks)
    
    print(f"\nAll tasks would complete in parallel")
    print(f"Total execution time: ~{asyncio.get_event_loop().time() - start_time:.2f}s")


async def example_hierarchical_delegation():
    """Example of hierarchical task delegation."""
    print("\n=== Hierarchical Delegation Example ===\n")
    
    orchestrator = AgentOrchestrator()
    
    objective = "Build a machine learning model for customer churn prediction"
    
    print(f"Objective: {objective}")
    print("\nHierarchical execution would:")
    print("1. Planning agent creates task breakdown")
    print("2. Research agents gather data in parallel")
    print("3. Execution agents process sequentially based on dependencies")
    print("4. Validation agent checks final results")
    
    # In real usage, execute with actual agents
    # result = await orchestrator.execute_hierarchical(objective)


async def example_consensus_building():
    """Example of consensus building among multiple agents."""
    print("\n=== Consensus Building Example ===\n")
    
    orchestrator = AgentOrchestrator()
    
    task = Task(
        id="decision_1",
        description="Should we migrate to microservices architecture?",
        type="research",
        priority=5,
        metadata={"context": "Current monolithic app with 100K users"}
    )
    
    print(f"Task: {task.description}")
    print(f"Context: {task.metadata}")
    print("\nConsensus building would:")
    print("1. Multiple agents analyze independently")
    print("2. Each provides their assessment")
    print("3. System builds consensus from results")
    
    # In real usage, execute with actual agents
    # consensus = await orchestrator.execute_with_consensus(task, num_agents=3)


async def example_complex_workflow():
    """Example of a complex multi-agent workflow."""
    print("\n=== Complex Workflow Example ===\n")
    
    # Define a complex software development workflow
    workflow = {
        "objective": "Develop a new feature for user authentication",
        "phases": [
            {
                "name": "Planning",
                "agents": ["planner"],
                "tasks": ["Break down requirements", "Identify dependencies"]
            },
            {
                "name": "Research",
                "agents": ["researcher"],
                "tasks": ["Research auth methods", "Security best practices"],
                "parallel": True
            },
            {
                "name": "Development",
                "agents": ["executor", "code_reviewer"],
                "tasks": ["Implement auth logic", "Write tests", "Code review"],
                "parallel": False
            },
            {
                "name": "Documentation",
                "agents": ["documenter"],
                "tasks": ["API documentation", "User guide"],
                "parallel": True
            },
            {
                "name": "Validation",
                "agents": ["validator"],
                "tasks": ["Security audit", "Performance testing"],
                "parallel": True
            }
        ]
    }
    
    print(f"Workflow: {workflow['objective']}")
    print("\nPhases:")
    for i, phase in enumerate(workflow['phases'], 1):
        print(f"\n{i}. {phase['name']}")
        print(f"   Agents: {', '.join(phase['agents'])}")
        print(f"   Tasks: {', '.join(phase['tasks'])}")
        print(f"   Parallel: {phase.get('parallel', False)}")
    
    print("\nThis workflow would coordinate multiple agents across phases,")
    print("handling dependencies and parallel execution automatically.")


async def example_agent_collaboration():
    """Example of agents collaborating on a complex task."""
    print("\n=== Agent Collaboration Example ===\n")
    
    collaboration_scenario = """
    Scenario: Debug and fix a production issue
    
    1. Monitoring Agent detects anomaly
    2. Researcher Agent gathers error logs and metrics
    3. Code Reviewer Agent analyzes relevant code
    4. Executor Agent implements fix
    5. Validator Agent tests the fix
    6. Documenter Agent updates runbook
    
    Agents share context and results throughout the process.
    """
    
    print(collaboration_scenario)
    
    # Simulate collaboration timeline
    events = [
        ("00:00", "Monitoring Agent", "Anomaly detected: High error rate"),
        ("00:01", "Researcher Agent", "Gathering last 1 hour of logs"),
        ("00:02", "Code Reviewer Agent", "Analyzing authentication module"),
        ("00:03", "Researcher Agent", "Found pattern: Token expiry issue"),
        ("00:05", "Executor Agent", "Implementing token refresh logic"),
        ("00:07", "Validator Agent", "Running integration tests"),
        ("00:09", "Validator Agent", "All tests passed"),
        ("00:10", "Documenter Agent", "Updating incident runbook")
    ]
    
    print("\nCollaboration Timeline:")
    for time, agent, action in events:
        print(f"  [{time}] {agent}: {action}")


async def main():
    """Run all multi-agent orchestration examples."""
    examples = [
        example_sequential_processing,
        example_parallel_execution,
        example_hierarchical_delegation,
        example_consensus_building,
        example_complex_workflow,
        example_agent_collaboration
    ]
    
    print("\n" + "="*60)
    print("MULTI-AGENT ORCHESTRATION EXAMPLES")
    print("="*60)
    
    for example_func in examples:
        await example_func()
        print("\n" + "-"*60)
    
    print("\n✅ All orchestration examples completed!")
    print("\nNote: These examples demonstrate orchestration patterns.")
    print("In production, you would use actual model adapters with API keys.")


if __name__ == "__main__":
    asyncio.run(main())