"""
Multi-Model Agent System
Coordinates multiple Ollama models for different tasks:
- Coordinator Model: Orchestrates overall workflow
- Query Model: Processes user queries
- QA Model: Handles quality assurance and HITL
- Search Model: Handles web searches
"""
import ollama
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid


class AgentRole(Enum):
    """Roles for different agents"""
    COORDINATOR = "coordinator"
    QUERY_HANDLER = "query_handler"
    QA_CHECKER = "qa_checker"
    WEB_SEARCHER = "web_searcher"
    COURSE_SEARCHER = "course_searcher"


@dataclass
class AgentTask:
    """Represents a task to be executed by an agent"""
    task_id: str
    role: AgentRole
    description: str
    input_data: Dict[str, Any]
    status: str = "pending"  # pending, in_progress, completed, failed
    result: Optional[str] = None
    error: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class AgentResult:
    """Result from an agent execution"""
    success: bool
    output: Any
    sources: List[str] = field(default_factory=list)
    confidence_level: str = "medium"
    confidence_score: float = 0.5
    requires_human_review: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseAgent:
    """Base class for all agents"""

    def __init__(self, name: str, role: AgentRole, model: str, host: str):
        self.name = name
        self.role = role
        self.model = model
        self.client = ollama.Client(host=host)
        self.system_prompt = self._get_system_prompt()

    def _get_system_prompt(self) -> str:
        """Get the system prompt for this agent - override in subclasses"""
        return "You are a helpful AI assistant."

    def execute(self, task: AgentTask) -> AgentResult:
        """Execute a task - override in subclasses"""
        raise NotImplementedError

    def generate(self, messages: List[Dict], tools: Optional[List] = None) -> Dict:
        """Generate a response using Ollama"""
        kwargs = {
            "model": self.model,
            "messages": messages,
        }

        if tools:
            kwargs["tools"] = tools

        return self.client.chat(**kwargs)


class CoordinatorAgent(BaseAgent):
    """Main coordinator agent that orchestrates workflow"""

    def __init__(self, model: str, host: str):
        super().__init__("Coordinator", AgentRole.COORDINATOR, model, host)

    def _get_system_prompt(self) -> str:
        return """You are the Coordinator Agent - the main brain of the multi-agent system.

Your job is to analyze user queries and delegate tasks to appropriate specialist agents:

Available Agents:
1. query_handler - Processes user questions and generates final responses
2. qa_checker - Performs quality assurance and HITL verification
3. web_searcher - Searches DuckDuckGo and Wikipedia for information
4. course_searcher - Searches course materials for specific content

Workflow:
1. Analyze the user's query
2. Determine which agents need to be involved
3. Return a JSON plan specifying which agents to call and in what order

Response Format (JSON):
{
    "plan": [
        {"agent": "course_searcher", "task": "Search for Python course lesson 3", "priority": 1},
        {"agent": "web_searcher", "task": "Find more info about Python basics", "priority": 2}
    ],
    "final_response_agent": "query_handler"
}

Always respond with valid JSON. No other text."""

    def execute(self, task: AgentTask) -> AgentResult:
        """Analyze query and create execution plan"""
        try:
            query = task.input_data.get("query", "")

            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Analyze this query and create a task plan: {query}"}
            ]

            response = self.generate(messages)
            content = response["message"]["content"]

            # Parse JSON plan
            try:
                plan_data = json.loads(content)
            except json.JSONDecodeError:
                # Fallback if model doesn't return valid JSON
                plan_data = {
                    "plan": [{"agent": "query_handler", "task": query, "priority": 1}],
                    "final_response_agent": "query_handler"
                }

            return AgentResult(
                success=True,
                output=plan_data,
                metadata={"raw_response": content}
            )

        except Exception as e:
            return AgentResult(
                success=False,
                output=None,
                error=str(e)
            )


class QueryHandlerAgent(BaseAgent):
    """Agent that handles user queries and generates responses"""

    def __init__(self, model: str, host: str):
        super().__init__("Query Handler", AgentRole.QUERY_HANDLER, model, host)

    def _get_system_prompt(self) -> str:
        return """You are the Query Handler Agent - specialized in answering user questions.

Guidelines:
- Provide clear, concise answers
- Use information from provided context
- Cite sources when available
- If no relevant info found, say so honestly
- No meta-commentary about your reasoning process

Response format: Direct answer only."""

    def execute(self, task: AgentTask) -> AgentResult:
        """Generate response to user query"""
        try:
            query = task.input_data.get("query", "")
            context = task.input_data.get("context", "")
            history = task.input_data.get("history", "")

            messages = [
                {"role": "system", "content": self.system_prompt},
            ]

            if history:
                messages.append({"role": "system", "content": f"Previous conversation:\n{history}"})

            if context:
                messages.append({"role": "system", "content": f"Available information:\n{context}"})

            messages.append({"role": "user", "content": query})

            response = self.generate(messages)
            answer = response["message"]["content"]

            return AgentResult(
                success=True,
                output=answer,
                sources=task.input_data.get("sources", [])
            )

        except Exception as e:
            return AgentResult(
                success=False,
                output=None,
                error=str(e)
            )


class QACheckerAgent(BaseAgent):
    """Agent that performs quality assurance and HITL verification"""

    def __init__(self, model: str, host: str):
        super().__init__("QA Checker", AgentRole.QA_CHECKER, model, host)

    def _get_system_prompt(self) -> str:
        return """You are the QA Checker Agent - specialized in quality assurance.

Your job is to verify the accuracy and quality of responses:
1. Check if the response answers the user's question
2. Verify sources are reliable
3. Assess confidence level
4. Determine if human review is needed

Response Format (JSON):
{
    "is_accurate": true/false,
    "confidence_level": "high/medium/low",
    "confidence_score": 0.85,
    "requires_human_review": true/false,
    "issues": ["issue1", "issue2"],
    "suggestions": ["suggestion1"]
}

Always respond with valid JSON."""

    def execute(self, task: AgentTask) -> AgentResult:
        """Perform QA check on a response"""
        try:
            query = task.input_data.get("query", "")
            response = task.input_data.get("response", "")
            sources = task.input_data.get("sources", [])

            prompt = f"""Analyze this response for quality assurance:

User Query: {query}

Response: {response}

Sources: {', '.join(sources) if sources else 'None'}

Provide QA assessment in JSON format."""

            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]

            response = self.generate(messages)
            content = response["message"]["content"]

            # Parse JSON result
            try:
                qa_result = json.loads(content)
            except json.JSONDecodeError:
                qa_result = {
                    "is_accurate": True,
                    "confidence_level": "medium",
                    "confidence_score": 0.5,
                    "requires_human_review": False
                }

            return AgentResult(
                success=True,
                output=qa_result,
                confidence_level=qa_result.get("confidence_level", "medium"),
                confidence_score=qa_result.get("confidence_score", 0.5),
                requires_human_review=qa_result.get("requires_human_review", False)
            )

        except Exception as e:
            return AgentResult(
                success=False,
                output=None,
                error=str(e)
            )


class WebSearcherAgent(BaseAgent):
    """Agent that handles web searches using DuckDuckGo and Wikipedia"""

    def __init__(self, model: str, host: str):
        super().__init__("Web Searcher", AgentRole.WEB_SEARCHER, model, host)

    def _get_system_prompt(self) -> str:
        return """You are the Web Searcher Agent - specialized in searching the web.

You have access to two search tools:
1. duckduckgo_search - For current events, quick facts, general knowledge
2. wikipedia_search - For factual information, encyclopedia articles

When asked about general knowledge, use web search tools.
When asked about course materials, indicate to use course_searcher instead.

Response format: Summarize search results clearly."""

    def execute(self, task: AgentTask) -> AgentResult:
        """Execute web search"""
        from web_search_tools import HybridSearchTool

        try:
            query = task.input_data.get("query", "")
            source = task.input_data.get("source", "both")

            # Use the web search tool
            search_tool = HybridSearchTool()
            results = search_tool.execute(query, source=source, max_results=3)

            return AgentResult(
                success=True,
                output=results,
                sources=search_tool.last_sources
            )

        except Exception as e:
            return AgentResult(
                success=False,
                output=None,
                error=str(e)
            )


class CourseSearcherAgent(BaseAgent):
    """Agent that searches course materials"""

    def __init__(self, model: str, host: str, vector_store=None):
        super().__init__("Course Searcher", AgentRole.COURSE_SEARCHER, model, host)
        self.vector_store = vector_store

    def _get_system_prompt(self) -> str:
        return """You are the Course Searcher Agent - specialized in course materials.

Search the provided course content for relevant information.
Return the most relevant content chunks with their source."""

    def execute(self, task: AgentTask) -> AgentResult:
        """Search course materials"""
        try:
            query = task.input_data.get("query", "")
            course_name = task.input_data.get("course_name")
            lesson_number = task.input_data.get("lesson_number")

            if self.vector_store:
                results = self.vector_store.search(
                    query=query,
                    course_name=course_name,
                    lesson_number=lesson_number
                )

                formatted_results = []
                sources = []

                for doc, meta in zip(results.documents, results.metadata):
                    course_title = meta.get('course_title', 'unknown')
                    lesson_num = meta.get('lesson_number')
                    source = f"{course_title}"
                    if lesson_num:
                        source += f" - Lesson {lesson_num}"
                    sources.append(source)
                    formatted_results.append(f"[{source}]\n{doc}")

                return AgentResult(
                    success=True,
                    output="\n\n".join(formatted_results),
                    sources=sources
                )

            return AgentResult(
                success=False,
                output=None,
                error="Vector store not available"
            )

        except Exception as e:
            return AgentResult(
                success=False,
                output=None,
                error=str(e)
            )


class MultiAgentSystem:
    """Main multi-agent system that coordinates all agents"""

    def __init__(self, config):
        self.config = config
        self.host = config.OLLAMA_HOST

        # Initialize all agents
        self.coordinator = CoordinatorAgent(config.COORDINATOR_MODEL, self.host)
        self.query_handler = QueryHandlerAgent(config.QUERY_MODEL, self.host)
        self.qa_checker = QACheckerAgent(config.QA_MODEL, self.host)
        self.web_searcher = WebSearcherAgent(config.SEARCH_MODEL, self.host)
        self.course_searcher = None  # Set later with vector store

    def set_vector_store(self, vector_store):
        """Set the vector store for course searcher"""
        self.course_searcher = CourseSearcherAgent(
            self.config.QUERY_MODEL,  # Use query model for course search
            self.host,
            vector_store
        )

    def process_query(self, query: str, context: str = "",
                     history: str = "", sources: List[str] = None) -> Dict[str, Any]:
        """
        Process a user query using the multi-agent system

        Returns:
            Dictionary with answer, sources, qa_report
        """
        # Step 1: Coordinator creates execution plan
        plan_task = AgentTask(
            task_id=str(uuid.uuid4()),
            role=AgentRole.COORDINATOR,
            description="Analyze query and create plan",
            input_data={"query": query}
        )

        plan_result = self.coordinator.execute(plan_task)

        if not plan_result.success:
            # Fallback to simple query handling
            return self._simple_query_processing(query, context, history)

        # Step 2: Execute the plan
        plan_data = plan_result.output
        execution_results = {}

        # Get agents map
        agents_map = {
            "query_handler": self.query_handler,
            "qa_checker": self.qa_checker,
            "web_searcher": self.web_searcher,
            "course_searcher": self.course_searcher
        }

        # Execute each task in the plan
        for task_spec in plan_data.get("plan", []):
            agent_name = task_spec.get("agent")
            task_desc = task_spec.get("task", "")

            if agent_name in agents_map and agents_map[agent_name]:
                agent = agents_map[agent_name]

                task = AgentTask(
                    task_id=str(uuid.uuid4()),
                    role=AgentRole(agent_name) if agent_name in [e.value for e in AgentRole] else AgentRole.QUERY_HANDLER,
                    description=task_desc,
                    input_data={"query": task_desc}
                )

                result = agent.execute(task)
                execution_results[agent_name] = result

        # Step 3: Get final response
        final_agent_name = plan_data.get("final_response_agent", "query_handler")
        final_agent = agents_map.get(final_agent_name, self.query_handler)

        # Build context from all results
        combined_context = context
        all_sources = list(sources) if sources else []

        for agent_name, result in execution_results.items():
            if result.success and result.output:
                combined_context += f"\n\n{result.output}"
            if result.sources:
                all_sources.extend(result.sources)

        # Generate final response
        response_task = AgentTask(
            task_id=str(uuid.uuid4()),
            role=AgentRole.QUERY_HANDLER,
            description="Generate final response",
            input_data={
                "query": query,
                "context": combined_context,
                "history": history,
                "sources": all_sources
            }
        )

        response_result = self.query_handler.execute(response_task)

        # Step 4: QA Check
        qa_task = AgentTask(
            task_id=str(uuid.uuid4()),
            role=AgentRole.QA_CHECKER,
            description="Perform QA check",
            input_data={
                "query": query,
                "response": response_result.output if response_result.success else "",
                "sources": all_sources
            }
        )

        qa_result = self.qa_checker.execute(qa_task)

        # Build response
        return {
            "answer": response_result.output if response_result.success else "Error generating response",
            "sources": all_sources,
            "qa_report": {
                "response_id": str(uuid.uuid4()),
                "timestamp": datetime.now().isoformat(),
                "confidence_level": qa_result.confidence_level if qa_result.success else "medium",
                "confidence_score": qa_result.confidence_score if qa_result.success else 0.5,
                "requires_human_review": qa_result.requires_human_review if qa_result.success else False,
                "sources": [{"name": s} for s in all_sources]
            }
        }

    def _simple_query_processing(self, query: str, context: str, history: str) -> Dict[str, Any]:
        """Fallback simple query processing"""
        # Use query handler directly
        task = AgentTask(
            task_id=str(uuid.uuid4()),
            role=AgentRole.QUERY_HANDLER,
            description="Process query",
            input_data={"query": query, "context": context, "history": history}
        )

        result = self.query_handler.execute(task)

        return {
            "answer": result.output if result.success else "Error",
            "sources": [],
            "qa_report": {
                "response_id": str(uuid.uuid4()),
                "timestamp": datetime.now().isoformat(),
                "confidence_level": "medium",
                "confidence_score": 0.5,
                "requires_human_review": False,
                "sources": []
            }
        }