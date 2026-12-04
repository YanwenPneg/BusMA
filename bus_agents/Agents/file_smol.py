from bus_agents.bus import Participant
from bus_agents.utils.llm_interface import experiment_model
import asyncio
import os
from typing import Any, Dict

from .peer_tool import AskPeer, run_worker

import requests
from smolagents import CodeAgent, OpenAIServerModel, Tool
from bus_agents.Agents.scripts.visual_qa import VisualQATool
from bus_agents.Agents.scripts.text_inspector_tool import TextInspectorTool  # 可作为后续扩展工具

# -----------------------------
# Smol Agent (third-party)
# -----------------------------
def build_file_agent(bus, owner):
    model = OpenAIServerModel(
        model_id=experiment_model("gemini-2.5-flash"),
        api_base=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=1,
        # reasoning_effort="low",
    )
    visualizer = VisualQATool(model=experiment_model("gemini-2.5-flash"), max_tokens=30000)
    text_limit = 100000
    ti_tool = TextInspectorTool(model, text_limit)
    AUTHORIZED_IMPORTS = [
"*"
    ]
    agent = CodeAgent(
        model=model,
        tools=[visualizer, ti_tool] + ([] if bus.original_tools else [AskPeer(bus, owner)]),
        max_steps=10,
        verbosity_level=2,
        planning_interval=1,
        provide_run_summary=True,
        additional_authorized_imports=AUTHORIZED_IMPORTS,
    )
    return agent


# -----------------------------
# Bus Adapter
# -----------------------------
class FileAgent(Participant):
    role = 'file'
    description = 'Analyzing Files and images.\n  - Read and analyze local files and images.\n  - Provide the file path in your message.'
    """Adapter to register a third-party CodeAgent on the Bus."""

    def __init__(self, bus, name='FileAgent'):
        self.bus = bus
        self.agent = build_file_agent(bus, self)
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
        image_path = payload.get("parameters", {}).get("image_path")
        if image_path and str(image_path) not in sub_task_for_model:
            sub_task_for_model += f"\nImage path: {image_path}"
        result = await run_worker(self.agent, sub_task_for_model, task_id)

        reply = {"task_id": task_id, "sub_task": sub_task, "result": str(result)}
        await self.bus.send_message(self.name, sender or self.bus.role_name("chair"), reply)


# -----------------------------
# Self-test (new/old Bus)
# -----------------------------
