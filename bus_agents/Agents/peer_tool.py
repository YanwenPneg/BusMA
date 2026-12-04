"""Bridge a synchronous smolagents tool call to the experiment's async bus."""
import asyncio
import json
from contextvars import ContextVar
from smolagents import Tool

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
