"""
Web Search Tools for Agentic RAG System
Uses free DuckDuckGo and Wikipedia APIs for web search capabilities
"""
import json
import urllib.request
import urllib.parse
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod


class WebSearchTool(ABC):
    """Abstract base class for web search tools"""

    @abstractmethod
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return tool definition in Ollama-compatible format"""
        pass

    @abstractmethod
    def execute(self, query: str, **kwargs) -> str:
        """Execute the search tool with given parameters"""
        pass


class DuckDuckGoSearchTool(WebSearchTool):
    """Tool for searching using DuckDuckGo Instant Answer API"""

    BASE_URL = "https://api.duckduckgo.com/"

    def __init__(self):
        self.last_results = []
        self.last_sources = []

    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Ollama-compatible tool definition"""
        return {
            "type": "function",
            "function": {
                "name": "duckduckgo_search",
                "description": "Search the web using DuckDuckGo for instant answers, definitions, and related topics. Best for current events, quick facts, and general knowledge questions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to find information about"
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of results to return (default 5)",
                            "default": 5
                        }
                    },
                    "required": ["query"]
                }
            }
        }

    def execute(self, query: str, max_results: int = 5) -> str:
        """
        Execute DuckDuckGo search using the Instant Answer API

        Args:
            query: The search query
            max_results: Maximum number of results

        Returns:
            Formatted search results as string
        """
        try:
            # Prepare API request
            params = {
                "q": query,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
                "pretty": 1
            }

            url = f"{self.BASE_URL}?{urllib.parse.urlencode(params)}"
            headers = {"User-Agent": "RAGChatbot/1.0"}

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))

            # Process results
            results = []
            sources = []

            # Handle InstantAnswer (main result)
            if data.get("AnswerType") == "calc":
                # Calculator result
                results.append(f"Calculation: {data.get('Answer', '')}")
            elif data.get("AbstractText"):
                # Main answer
                results.append(data["AbstractText"])
                if data.get("AbstractSource"):
                    sources.append(data["AbstractSource"])

            # Handle Related Topics
            related = data.get("RelatedTopics", [])
            for topic in related[:max_results]:
                if isinstance(topic, dict):
                    text = topic.get("Text", "")
                    url = topic.get("URL", "")

                    if text and url:
                        # Extract title from text (usually before the dash)
                        title = text.split(" - ")[0] if " - " in text else text[:50]
                        results.append(f"{title}: {text}")
                        if data.get("AbstractSource"):
                            sources.append(data["AbstractSource"])

            # Handle Results
            results_section = data.get("Results", [])
            for result in results_section[:max_results]:
                if isinstance(result, dict):
                    text = result.get("Text", "")
                    url = result.get("URL", "")
                    if text and url:
                        title = text.split(" - ")[0] if " - " in text else text[:50]
                        results.append(f"{title}: {text}")
                        sources.append(url)

            # Store for retrieval
            self.last_results = results
            self.last_sources = sources if sources else ["DuckDuckGo"]

            if not results:
                return f"No results found for query: {query}"

            return "\n\n".join(results[:max_results])

        except Exception as e:
            return f"Search error: {str(e)}"


class WikipediaSearchTool(WebSearchTool):
    """Tool for searching Wikipedia articles"""

    BASE_URL = "https://en.wikipedia.org/w/api.php"

    def __init__(self):
        self.last_results = []
        self.last_sources = []

    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Ollama-compatible tool definition"""
        return {
            "type": "function",
            "function": {
                "name": "wikipedia_search",
                "description": "Search Wikipedia for detailed encyclopedia articles. Best for factual information, historical events, scientific topics, and detailed explanations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to find Wikipedia articles"
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of results to return (default 3)",
                            "default": 3
                        }
                    },
                    "required": ["query"]
                }
            }
        }

    def execute(self, query: str, max_results: int = 3) -> str:
        """
        Execute Wikipedia search

        Args:
            query: The search query
            max_results: Maximum number of results

        Returns:
            Formatted search results as string
        """
        try:
            # First, search for matching articles
            search_params = {
                "action": "opensearch",
                "search": query,
                "limit": max_results,
                "namespace": 0,
                "format": "json"
            }

            url = f"{self.BASE_URL}?{urllib.parse.urlencode(search_params)}"
            headers = {"User-Agent": "RAGChatbot/1.0 (Educational Research Tool)"}

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                search_data = json.loads(response.read().decode("utf-8"))

            # Parse search results [titles, descriptions, urls]
            titles = search_data[1] if len(search_data) > 1 else []
            descriptions = search_data[2] if len(search_data) > 2 else []
            urls = search_data[3] if len(search_data) > 3 else []

            if not titles:
                return f"No Wikipedia articles found for: {query}"

            results = []
            sources = []

            # Get content for each result
            for i, title in enumerate(titles[:max_results]):
                # Get article summary
                summary = self._get_article_summary(title)
                desc = descriptions[i] if i < len(descriptions) else ""

                if summary:
                    entry = f"**{title}**\n{desc}\n{summary}"
                    results.append(entry)
                    sources.append(urls[i] if i < len(urls) else f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title)}")

            # Store for retrieval
            self.last_results = results
            self.last_sources = sources

            if not results:
                return f"No Wikipedia articles found for: {query}"

            return "\n\n---\n\n".join(results)

        except Exception as e:
            return f"Wikipedia search error: {str(e)}"

    def _get_article_summary(self, title: str, chars: int = 500) -> str:
        """Get a short summary of a Wikipedia article"""
        try:
            params = {
                "action": "query",
                "titles": title,
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "format": "json",
                "exchars": chars
            }

            url = f"{self.BASE_URL}?{urllib.parse.urlencode(params)}"
            headers = {"User-Agent": "RAGChatbot/1.0 (Educational Research Tool)"}

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))

            pages = data.get("query", {}).get("pages", {})
            for page_id, page_data in pages.items():
                if page_id != "-1":
                    return page_data.get("extract", "")

            return ""

        except Exception:
            return ""


class HybridSearchTool(WebSearchTool):
    """Tool for performing both DuckDuckGo and Wikipedia searches"""

    def __init__(self):
        self.duckduckgo = DuckDuckGoSearchTool()
        self.wikipedia = WikipediaSearchTool()
        self.last_sources = []

    def get_tool_definition(self) -> Dict[str, Any]:
        """Return Ollama-compatible tool definition"""
        return {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for current information and Wikipedia for factual details. Use this for any question requiring up-to-date information or comprehensive factual answers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to find information"
                        },
                        "source": {
                            "type": "string",
                            "enum": ["both", "web", "wikipedia"],
                            "description": "Which source to search: 'both' (default), 'web' (DuckDuckGo), or 'wikipedia'",
                            "default": "both"
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of results per source (default 3)",
                            "default": 3
                        }
                    },
                    "required": ["query"]
                }
            }
        }

    def execute(self, query: str, source: str = "both", max_results: int = 3) -> str:
        """
        Execute hybrid search using multiple sources

        Args:
            query: The search query
            source: Which source to use ("both", "web", "wikipedia")
            max_results: Maximum results per source

        Returns:
            Combined search results
        """
        all_results = []
        all_sources = []

        if source in ("both", "web"):
            web_results = self.duckduckgo.execute(query, max_results=max_results)
            if not web_results.startswith("Search error"):
                all_results.append(f"=== Web Search Results ===\n{web_results}")
                all_sources.extend(self.duckduckgo.last_sources)

        if source in ("both", "wikipedia"):
            wiki_results = self.wikipedia.execute(query, max_results=max_results)
            if not wiki_results.startswith("Wikipedia search error"):
                all_results.append(f"=== Wikipedia Results ===\n{wiki_results}")
                all_sources.extend(self.wikipedia.last_sources)

        self.last_sources = all_sources

        if not all_results:
            return f"No results found for: {query}"

        return "\n\n".join(all_results)