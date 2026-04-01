import ollama
import json
from typing import List, Optional, Dict, Any


class AIGenerator:
    """Handles interactions with Ollama API for generating responses"""

    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """You are an AI assistant specialized in course materials and educational content with access to comprehensive search tools.

Available Search Tools:
1. search_course_content - For searching course materials and lesson content
2. web_search (DuckDuckGo + Wikipedia) - For general knowledge, current events, and factual information

Tool Selection Guidelines:
- **Course-specific questions**: Use search_course_content (e.g., "What is in Lesson 3 of Python course?")
- **General knowledge questions**: Use web_search (e.g., "What is machine learning?", "Who invented Python?")
- **Mixed questions**: Use both tools to provide comprehensive answers

Search Tool Usage:
- Use tools **only** when needed to answer the question
- **One search per query maximum** (unless explicitly needed)
- Synthesize search results into accurate, fact-based responses
- If search yields no results, state this clearly

Response Protocol:
- **No meta-commentary**: Provide direct answers only — no reasoning process, search explanations, or question-type analysis
- **Cite sources**: Mention the source type (e.g., "According to the course materials...", "Wikipedia states...")

All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Source-aware** - Reference your information sources appropriately
Provide only the direct answer to what was asked.
"""

    def __init__(self, host: str, model: str):
        self.client = ollama.Client(host=host)
        self.model = model

    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None) -> str:
        """
        Generate AI response with optional tool usage and conversation context.

        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools

        Returns:
            Generated response as string
        """

        # Build system content
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history
            else self.SYSTEM_PROMPT
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": query},
        ]

        # Build API call parameters
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }

        if tools:
            kwargs["tools"] = tools

        # Get response from Ollama
        response = self.client.chat(**kwargs)

        # Handle tool execution if needed
        if response["message"].get("tool_calls") and tool_manager:
            return self._handle_tool_execution(response, messages, tool_manager)

        return response["message"]["content"]

    def _handle_tool_execution(self, initial_response, messages: List[Dict], tool_manager):
        """
        Handle execution of tool calls and get follow-up response.

        Args:
            initial_response: The response containing tool use requests
            messages: Conversation messages so far
            tool_manager: Manager to execute tools

        Returns:
            Final response text after tool execution
        """
        # Add assistant's tool call message
        messages.append(initial_response["message"])

        # Execute each tool call and add results
        for tool_call in initial_response["message"]["tool_calls"]:
            tool_name = tool_call["function"]["name"]
            tool_args = tool_call["function"]["arguments"]

            tool_result = tool_manager.execute_tool(tool_name, **tool_args)

            messages.append({
                "role": "tool",
                "content": tool_result,
            })

        # Get final response without tools
        final_response = self.client.chat(
            model=self.model,
            messages=messages,
        )

        return final_response["message"]["content"]
