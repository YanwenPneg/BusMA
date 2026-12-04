from bus_agents.bus import Participant
import asyncio
import os
from typing import Any, Dict

from .peer_tool import AskPeer, run_worker

import requests
from smolagents import CodeAgent, OpenAIServerModel, Tool, ToolCallingAgent

from bus_agents.Agents.scripts.text_inspector_tool import TextInspectorTool  # 可作为后续扩展工具
from bus_agents.Agents.scripts.text_web_browser import (
    ArchiveSearchTool,
    FinderTool,
    FindNextTool,
    PageDownTool,
    PageUpTool,
    VisitTool,
    SimpleTextBrowser,
)

# -----------------------------
# Tools
# -----------------------------
class GoogleSearchTool(Tool):
    name = "google_search"
    description = (
        "This tool performs Google searches via Custom Search API and returns "
        "top titles, snippets, and links."
    )
    inputs = {"query": {"type": "string", "description": "Google search query"}}
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.api_key = os.getenv("GOOGLE_API_KEY")
        self.cx = os.getenv("GOOGLE_CX")
        self.base_url = "https://www.googleapis.com/customsearch/v1"
        self.num_results = 5

    def forward(self, query: str) -> str:
        try:
            resp = requests.get(
                self.base_url,
                params={"q": query, "key": self.api_key, "cx": self.cx, "num": self.num_results},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            items = data.get("items") or []
            if not items:
                return f"No results found for query: {query}"
            lines = []
            for i, it in enumerate(items[: self.num_results], 1):
                title = it.get("title", "No title")
                link = it.get("link", "")
                snippet = it.get("snippet", "No description available")
                lines.append(f"{i}. {title}\n   URL: {link}\n   {snippet}")
            return "\n\n".join(lines)
        except requests.RequestException as e:
            return f"Error performing search: {e}"
        except Exception as e:
            return f"Unexpected error: {e}"


# -----------------------------
# Smol Agent (third-party)
# -----------------------------
def build_surf_agent(bus, owner):
    model = OpenAIServerModel(
        model_id="gemini-2.5-flash",
        api_base=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=1,
        # reasoning_effort="low",
    )

    user_agent = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36 Edg/119.0.0.0"
    )

    browser = SimpleTextBrowser(
        viewport_size=1024 * 5,
        downloads_folder="downloads_folder",
        request_kwargs={"headers": {"User-Agent": user_agent}, "timeout": 300},
        serpapi_key=os.getenv("SERPAPI_API_KEY"),
    )

    web_tools = [
        GoogleSearchTool(),
        VisitTool(browser),
        PageUpTool(browser),
        PageDownTool(browser),
        FinderTool(browser),
        FindNextTool(browser),
        ArchiveSearchTool(browser),
    ]

    AUTHORIZED_IMPORTS = [
"*"
    ]
    agent = CodeAgent(
        model=model,
        tools=web_tools + ([] if bus.original_tools else [AskPeer(bus, owner)]),
        max_steps=20,
        verbosity_level=2,
        planning_interval=1,
        provide_run_summary=True,
        additional_authorized_imports=AUTHORIZED_IMPORTS,
    )
    agent.prompt_templates["managed_agent"]["task"] += """You can navigate to .txt online files.
    Additionally, if after some searching you find out that you need more information to answer the question, you can use `final_answer` with your request for clarification as argument to request for more information."""
    return agent


# -----------------------------
# Bus Adapter
# -----------------------------
class BrowserAgent(Participant):
    role = 'browser'
    description = 'Web browsing, searching, gathering factual information from reliable sources, answering knowledge-based questions, researching topics\n  - Use the text browser to view web page, search.'
    """Adapter to register a third-party CodeAgent on the Bus."""

    def __init__(self, bus, name='BrowserAgent'):
        self.bus = bus
        self.agent = build_surf_agent(bus, self)
        self.bus.register_agent(name, self)

    async def receive_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        try:
            await self._handle_message(message)
            return {"status": "processed", "agent": self.name}
        except Exception as e:
            try:
                sender = message.get("sender", self.bus.role_name("chair"))
                content = message.get("content", {})
                payload = content.get("payload", content)
                sub_task = payload.get("sub_task", "No task specified")
                task_id = content.get("task_id", message.get("task_id"))
                await self.bus.send_message(
                    self.name,
                    sender or self.bus.role_name("chair"),
                    {"task_id": task_id, "sub_task": sub_task, "result": f"Error: {e}"},
                )
            finally:
                return {"status": "error", "agent": self.name, "error": str(e)}

    async def _handle_message(self, message: Dict[str, Any]) -> None:
        content = message.get("content", {})
        payload = content.get("payload", content)
        sender = message.get("sender", self.bus.role_name("chair"))
        task_id = content.get("task_id", message.get("task_id"))
        sub_task = payload.get("sub_task", "No task specified")

        if not self.bus.original_tools:
            peers = [name for name in self.bus.get_agent_list() if name != self.name]
            sub_task_for_model = sub_task + "\nAvailable teammates: " + ", ".join(peers)
        else:
            sub_task_for_model = sub_task
        result = await run_worker(self.agent, sub_task_for_model, task_id)

        reply = {"task_id": task_id, "sub_task": sub_task, "result": str(result)}
        await self.bus.send_message(self.name, sender or self.bus.role_name("chair"), reply)


# -----------------------------
# Self-test (new/old Bus)
# -----------------------------
