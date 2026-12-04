"""Bridge a synchronous smolagents tool call to the experiment's async bus."""
import asyncio
import json
from contextvars import ContextVar
from typing import Any, Dict

from smolagents import Tool

from busma.bus import Participant

_current_request = ContextVar("worker_request")


class AskPeer(Tool):
    name = "ask_agent"
    description = "Send a question directly to a registered teammate and receive its reply."
    inputs = {
        "receiver": {"type": "string", "description": "The teammate's registered name."},
        "question": {"type": "string", "description": "The question for that teammate."},
    }
    output_type = "string"

    def __init__(self, bus, owner):
        super().__init__()
        self.bus = bus
        self.owner = owner

    def forward(self, receiver: str, question: str) -> str:
        loop, task_id = _current_request.get()
        pending = asyncio.run_coroutine_threadsafe(
            self.bus.request_peer(self.owner.name, receiver, {"task_id": task_id, "sub_task": question}), loop
        )
        try:
            reply = pending.result(timeout=120)
        except TimeoutError:
            pending.cancel()
            raise
        value = reply.get("result", reply)
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


async def run_worker(agent, question, task_id):
    token = _current_request.set((asyncio.get_running_loop(), task_id))
    try:
        return await asyncio.to_thread(agent.run, question)
    finally:
        _current_request.reset(token)


class SmolWorker(Participant):
    """Deliver a Bus task to a smolagents worker and return the reply to its sender."""

    include_image_path = False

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
        image_path = payload.get("parameters", {}).get("image_path") if self.include_image_path else None
        if image_path and str(image_path) not in sub_task_for_model:
            sub_task_for_model += f"\nImage path: {image_path}"
        result = await run_worker(self.agent, sub_task_for_model, task_id)

        reply = {"task_id": task_id, "sub_task": sub_task, "result": str(result)}
        await self.bus.send_message(self.name, sender or self.bus.role_name("chair"), reply)
