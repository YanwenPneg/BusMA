"""ReCall adapters for the experiment's OctoTools web tools."""
import asyncio
from pathlib import Path

from bus_agents.tools.google_search.tool import Google_Search_Tool
from bus_agents.tools.wikipedia_knowledge_searcher.tool import Wikipedia_Knowledge_Searcher_Tool
from .base_agent import BaseReCallAgent


class WebAgent(BaseReCallAgent):
    tool_aliases = {'Google_Search_Tool': 'google_search', 'Wikipedia_Knowledge_Searcher_Tool': 'wiki_search'}
    role = 'web'
    description = 'Web browsing, searching, gathering factual information from reliable sources, answering knowledge-based questions, researching topics\n  - He can search from wiki and google, ask for him if you do not know'

    def __init__(self, name: str = "WebAgent"):
        super().__init__(name=name, prompt_file=str(Path(__file__).with_name("web_agent_prompt.txt")),
                         tools={"google_search": self.google_search_tool, "wiki_search": self.wiki_search_tool},
                         max_iterations=5)
        self.wiki_max_length = 2000
        self.search_history = []

    def register_tools(self):
        self.tool_registry.register_tool(Google_Search_Tool())
        self.tool_registry.register_tool(Wikipedia_Knowledge_Searcher_Tool())

    async def google_search_tool(self, query: str, num_results: int = 5) -> dict:
        try:
            count = max(1, min(int(num_results or 5), 10))
        except (TypeError, ValueError):
            count = 5
        tool = self.tool_registry.get_tool("Google_Search_Tool")
        items = await asyncio.to_thread(tool.execute, query=query, num_results=count)
        if items and "error" in items[0]:
            if items[0]["error"] != "No results found.":
                return {"status": "error", "query": query, "error": items[0]["error"]}
            items = []
        results = [{"title": item["title"], "snippet": item["snippet"], "url": item["link"]} for item in items]
        self.search_history.append({"tool": "google_search", "query": query, "results_count": len(results)})
        return {"status": "success", "query": query, "num_results": len(results), "results": results}

    async def wiki_search_tool(self, query: str, sentences: int = 3) -> dict:
        tool = self.tool_registry.get_tool("Wikipedia_Knowledge_Searcher_Tool")
        data = await asyncio.to_thread(tool.execute, query=query, max_length=self.wiki_max_length)
        self.search_history.append({"tool": "wiki_search", "query": query, "found": True})
        return {"status": "success", "query": query, "output": data["output"]}

    def get_search_history(self):
        return self.search_history

    def clear_history(self):
        self.search_history = []
        self.task_memory = []
        self.tool_results = []
