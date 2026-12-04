# bus.py
import asyncio
import inspect
from contextvars import ContextVar
import json
import re
import ast
from typing import Dict, Any, Optional, List
from collections import defaultdict, deque
from datetime import datetime

# ---- Constants ----
COMM_TYPES = {"discussion", "request_explanation", "challenge", "guidance"}

# ---- JSON Extraction/Normalization Tools ----
def _extract_json_block(text: str) -> Optional[str]:
    """Extract the first balanced JSON object {...} from text."""
    if not isinstance(text, str):
        return None
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape_next = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape_next:
            escape_next = False
            continue
        if in_string:
            if ch == "\\":
                escape_next = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i+1]
    return None

def coerce_decision(resp: Any) -> Dict[str, Any]:
    """
    Parse agent response into a dict. Handles various formats including nested raw_text.
    Also normalizes calling->receiver.
    """
    # Already dict and no 'raw_text'
    if isinstance(resp, dict) and "raw_text" not in resp:
        if "receiver" not in resp and "calling" in resp:
            resp["receiver"] = resp.pop("calling")
        return resp

    # Has raw_text body
    if isinstance(resp, dict) and "raw_text" in resp:
        text_to_parse = resp["raw_text"]
    elif isinstance(resp, str):
        text_to_parse = resp
    else:
        return {"error": f"Unexpected type: {type(resp)}"}

    if not isinstance(text_to_parse, str):
        return {"error": "No text to parse"}

    # Try Python dict literal
    try:
        obj = ast.literal_eval(text_to_parse)
        if isinstance(obj, dict):
            if "receiver" not in obj and "calling" in obj:
                obj["receiver"] = obj.pop("calling")
            return obj
    except:
        pass

    # Try JSON block
    json_block = _extract_json_block(text_to_parse)
    if json_block:
        try:
            obj = json.loads(json_block)
            if isinstance(obj, dict):
                if "receiver" not in obj and "calling" in obj:
                    obj["receiver"] = obj.pop("calling")
                return obj
        except:
            pass
        # Fix common escapes
        try:
            fixed = json_block.replace("\\'", "'")
            obj = json.loads(fixed)
            if isinstance(obj, dict):
                if "receiver" not in obj and "calling" in obj:
                    obj["receiver"] = obj.pop("calling")
                return obj
        except:
            pass

    # Emergency regex
    result = {}
    for pattern in [
        r'"receiver"\s*:\s*"([^"]+)"',
        r"'receiver'\s*:\s*'([^']+)'",
        r'"calling"\s*:\s*"([^"]+)"',
        r"'calling'\s*:\s*'([^']+)'",
    ]:
        m = re.search(pattern, text_to_parse)
        if m:
            result["receiver"] = m.group(1)
            break
    for pattern in [
        r'"communication_type"\s*:\s*"([^"]+)"',
        r"'communication_type'\s*:\s*'([^']+)'",
    ]:
        m = re.search(pattern, text_to_parse)
        if m:
            result["communication_type"] = m.group(1)
            break
    for pattern in [
        r'"action"\s*:\s*"([^"]+)"',
        r"'action'\s*:\s*'([^']+)'",
    ]:
        m = re.search(pattern, text_to_parse)
        if m:
            result["action"] = m.group(1)
            break
    for pattern in [
        r'"message"\s*:\s*"([^"]*)"',
        r"'message'\s*:\s*'([^']*)'",
    ]:
        m = re.search(pattern, text_to_parse)
        if m:
            result["message"] = m.group(1)
            break

    if result:
        return result
    return {"error": "Failed to parse response", "raw_text": text_to_parse[:500]}

def normalize_receiver(payload: dict) -> dict:
    """Ensure receiver field exists (calling -> receiver)."""
    if isinstance(payload, dict) and "receiver" not in payload and "calling" in payload:
        payload["receiver"] = payload.pop("calling")
    return payload


# ---- Routing, Queue, Memory ----
class Participant:
    """Use the same registered identity in prompts and messages."""
    def bind_to_bus(self, bus, name):
        self.bus = bus
        self.name = name


class MessageRouter:
    def __init__(self):
        self.routes = {}
    def register(self, agent_name: str, agent_ref):
        self.routes[agent_name] = agent_ref
    def unregister(self, agent_name: str):
        self.routes.pop(agent_name, None)
    def get(self, agent_name: str):
        return self.routes.get(agent_name)
    def list(self):
        return list(self.routes.keys())

class MessageQueue:
    def __init__(self):
        self.queues = defaultdict(deque)
        self.processing = defaultdict(bool)
    def enqueue(self, agent_name: str, message: Dict[str, Any]):
        self.queues[agent_name].append(message)
    def dequeue(self, agent_name: str) -> Optional[Dict[str, Any]]:
        if self.queues[agent_name]:
            return self.queues[agent_name].popleft()
        return None
    def has_messages(self, agent_name: str) -> bool:
        return len(self.queues[agent_name]) > 0
    def is_processing(self, agent_name: str) -> bool:
        return self.processing[agent_name]
    def set_processing(self, agent_name: str, status: bool):
        self.processing[agent_name] = status

class MemoryModule:
    def __init__(self, max_history: int = 500):
        self.history = []
        self.max_history = max_history
        self.agent_histories = defaultdict(list)
    def add(self, sender: str, receiver: str, message: Dict[str, Any], task_id: Optional[int]):
        entry = {
            "ts": datetime.now().strftime("%H:%M:%S"),
            "task_id": task_id,
            "sender": sender,
            "receiver": receiver,
            "message": message,
        }
        self.history.append(entry)
        if len(self.history) > self.max_history:
            self.history.pop(0)
        self.agent_histories[sender].append(entry)
        self.agent_histories[receiver].append(entry)
    def get(self, limit: int = None):
        return self.history[-limit:] if limit else self.history[:]
    def get_agent_history(self, agent_name: str, limit: int = None):
        hist = self.agent_histories.get(agent_name, [])
        return hist[-limit:] if limit else hist[:]


# ---- Intelligent Bus ----
class Bus:
    """
    Intelligent routing bus for multi-agent system.
    新增：当 agent 返回 {"message_type":"reasoning"} 时，不路由到任何 agent，直接在 Bus 内部循环同一 agent。
    """
    def __init__(self, verbose: bool = True, original_tools: bool = False, max_deliveries: int = 256):
        if max_deliveries < 1:
            raise ValueError('max_deliveries must be positive')
        self.max_deliveries = max_deliveries
        self._delivery_budget = ContextVar('delivery_budget', default=None)
        self.original_tools = original_tools
        self.descriptions = {}
        self.router = MessageRouter()
        self._peer_exchange = ContextVar("peer_exchange", default=None)
        self.queue = MessageQueue()
        self.memory = MemoryModule()
        self.agents: Dict[str, Any] = {}
        self.verbose = verbose
        self.running = False
        # Task & Statistics
        self._task_seq = 0
        self._tasks: Dict[int, Dict[str, Any]] = {}
        self._last_task_id: Optional[int] = None

    # ---------- Registration ----------
    def register_agent(self, agent_name: str, agent, *, description=None):
        if agent_name == "Submit":
            raise ValueError("Submit is reserved for task completion")
        aliases = [name for name, member in self.agents.items() if member is agent and name != agent_name]
        for name in aliases:
            self.unregister_agent(name)
        bind = getattr(agent, "bind_to_bus", None)
        if bind is not None:
            bind(self, agent_name)
        self.descriptions[agent_name] = description or getattr(agent, "description", "")
        self.agents[agent_name] = agent
        self.router.register(agent_name, agent)
        self._refresh_peers()
        if self.verbose:
            print(f"Agent '{agent_name}' registered to bus")

    def register_callable(self, agent_name, run, *, description=None):
        """Attach a framework agent's sync or async run(question) entry point."""
        class CallableAgent(Participant):
            async def receive_message(self, envelope):
                content = envelope["content"]
                payload = content.get("payload", content)
                question = next((payload[key] for key in ("sub_task", "message", "task") if key in payload), "")
                if inspect.iscoroutinefunction(run):
                    result = await run(question)
                else:
                    result = await asyncio.to_thread(run, question)
                    if inspect.isawaitable(result):
                        result = await result
                if isinstance(result, dict) and ("receiver" in result or "calling" in result):
                    return result
                reply = {"result": result, "message": result, "task_id": envelope["task_id"]}
                if envelope["sender"] in self.bus.agents:
                    reply["receiver"] = envelope["sender"]
                return reply

        self.register_agent(agent_name, CallableAgent(), description=description)

    def unregister_agent(self, agent_name: str):
        self.agents.pop(agent_name, None)
        self.descriptions.pop(agent_name, None)
        self.router.unregister(agent_name)
        self._refresh_peers()
        if self.verbose:
            print(f"Agent '{agent_name}' unregistered from bus")

    def role_name(self, role):
        return next((name for name, agent in self.agents.items() if getattr(agent, "role", None) == role), None)

    def prompt_context(self, sender):
        peers = [name for name in self.agents if name != sender]
        team = "\n".join(f"- {name}: {self.descriptions[name]}" if self.descriptions[name]
                         else f"- {name}" for name in peers)
        return {
            "agent_name": sender, "peers": ", ".join(peers), "peer_count": len(peers),
            "team": team, "example_receiver": peers[0] if peers else "Submit",
            "chair": self.role_name("chair") or sender,
            "code": self.role_name("code") or "a teammate with coding capability",
            "vision": self.role_name("vision") or "a teammate with vision capability",
            "file": self.role_name("file") or "a teammate with file-reading capability",
        }

    def _refresh_peers(self):
        for name, agent in self.agents.items():
            setter = getattr(agent, "set_available_agents", None)
            if setter is not None:
                setter([peer for peer in self.agents if peer != name])

    async def request_peer(self, sender, receiver, message):
        """Ask a named peer and collect its reply without starting a second task."""
        if receiver not in self.agents:
            raise ValueError(f"Unknown agent {receiver!r}")
        parent = self._peer_exchange.get()
        path = parent[0] if parent else (sender,)
        if receiver in path:
            raise ValueError(f"Circular request to {receiver!r}")
        task_id = self._ensure_task_id(message)
        replies = []
        token = self._peer_exchange.set((path + (receiver,), task_id, replies))
        try:
            self.memory.add(sender, receiver, message, task_id)
            agent = self.agents[receiver]
            handler = getattr(agent, "receive_message", None) or agent.process
            payload = {"sender": sender, "content": message, "task_id": task_id, "peer_request": True}
            if getattr(agent, "use_memory", False):
                payload["history"] = self.memory.get_agent_history(receiver, limit=10)
            response = await handler(payload)
            if replies:
                return replies[-1]
            response = coerce_decision(response)
            target = response.get("receiver")
            if target and target not in (sender, "Submit"):
                forwarded = dict(response, task_id=task_id)
                forwarded.setdefault("sub_task", response.get("message", ""))
                response = await self.request_peer(receiver, target, forwarded)
            self.memory.add(receiver, sender, response, task_id)
            return response
        finally:
            self._peer_exchange.reset(token)

    def get_agent_list(self) -> List[str]:
        return list(self.agents.keys())

    # ---------- Task & Statistics ----------
    def _ensure_task_id(self, message: Dict[str, Any]) -> int:
        if isinstance(message, dict) and message.get("new_task", False):
            self._task_seq += 1
            task_id = self._task_seq
            self._last_task_id = task_id
            self._tasks[task_id] = {
                "topic": message.get("task", "<no topic>"),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "agent_actions": defaultdict(int),
                "comm_counts": defaultdict(int),
                "tool_actions": 0,
                "completions": 0,
                "reasonings": 0,  # 新增：统计 reasoning 步数
            }
            return task_id
        if isinstance(message, dict) and "task_id" in message:
            self._last_task_id = message["task_id"]
            return message["task_id"]
        if self._last_task_id is None:
            self._task_seq += 1
            self._last_task_id = self._task_seq
            self._tasks[self._last_task_id] = {
                "topic": message.get("task", "<no topic>"),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "agent_actions": defaultdict(int),
                "comm_counts": defaultdict(int),
                "tool_actions": 0,
                "completions": 0,
                "reasonings": 0,
            }
        return self._last_task_id

    def _accumulate_stats(self, task_id: int, agent: str, resp: Dict[str, Any]):
        stats = self._tasks.get(task_id)
        if not stats:
            return
        is_action = False

        # Reasoning 内循环：只计数，不作为外部路由
        if resp.get("message_type") == "reasoning":
            stats["reasonings"] += 1
            is_action = True

        # Communication call
        if resp.get("receiver") and resp.get("receiver") != "Submit" and resp.get("message_type") != "reasoning":
            is_action = True
            ctype = resp.get("communication_type")
            if ctype in COMM_TYPES:
                stats["comm_counts"][ctype] += 1

        # Tool action
        if resp.get("action") == "act":
            is_action = True
            stats["tool_actions"] += 1

        # Completion
        if resp.get("action") == "complete" or resp.get("status") == "complete" or resp.get("receiver") == "Submit":
            is_action = True
            stats["completions"] += 1

        if is_action:
            stats["agent_actions"][agent] += 1

    def get_task_stats(self, task_id: int = None) -> Dict[str, Any]:
        if task_id is None:
            task_id = self._last_task_id
        return self._tasks.get(task_id, {})

    def print_task_stats(self, task_id: int = None):
        data = self.get_task_stats(task_id)
        if not data:
            print("No stats for this task.")
            return
        print("\n=== Task Stats ===")
        print(f"Task ID: {self._last_task_id} | Topic: {data['topic']} | Created: {data['created_at']}")
        print("- Agent action counts:")
        for ag, cnt in data["agent_actions"].items():
            print(f"  {ag}: {cnt}")
        print("- Communication types:")
        for c in COMM_TYPES:
            print(f"  {c}: {data['comm_counts'].get(c,0)}")
        print(f"- Reasoning steps: {data.get('reasonings',0)}")
        print(f"- Tool actions (act): {data['tool_actions']}")
        print(f"- Completions: {data['completions']}")
        print("==================\n")

    # ---------- Routing Entry Point ----------
    async def send_message(self, sender: str, receiver: str, message: Dict[str, Any]) -> Dict[str, Any]:
        exchange = self._peer_exchange.get()
        if exchange and exchange[0][-2:] == (receiver, sender) and message.get("task_id") == exchange[1]:
            self.memory.add(sender, receiver, message, exchange[1])
            exchange[2].append(message)
            return {"status": "received"}
        if receiver not in self.agents:
            return {
                "error": f"Receiver '{receiver}' not found",
                "available_agents": list(self.agents.keys()),
                "action": "check_receiver",
            }
        task_id = self._ensure_task_id(message)
        self.memory.add(sender, receiver, message, task_id)
        self._log_route(sender, receiver, message)
        self.queue.enqueue(receiver, {"sender": sender, "content": message, "task_id": task_id})
        if self._delivery_budget.get() is not None:
            return await self._drain_all()
        token = self._delivery_budget.set([self.max_deliveries])
        try:
            return await self._drain_all()
        finally:
            self._delivery_budget.reset(token)

    # ---------- Global Message Pump ----------
    async def _drain_all(self) -> Dict[str, Any]:
        last_resp = None
        progressed = True
        while progressed:
            progressed = False
            for agent_name in list(self.agents.keys()):
                if self.queue.has_messages(agent_name) and not self.queue.is_processing(agent_name):
                    progressed = True
                    resp = await self.process_agent_queue(agent_name)
                    resp = coerce_decision(resp)
                    if resp:
                        last_resp = resp
                        if (
                            resp.get("receiver") == "Submit"
                            or resp.get("status") == "complete"
                            or resp.get("action") == "complete"
                        ):
                            return resp
        return last_resp or {"status": "idle"}

    # ---------- Process Single Agent Queue ----------
    async def process_agent_queue(self, agent_name: str):
        if agent_name not in self.agents:
            return {"error": f"Agent '{agent_name}' not found"}

        self.queue.set_processing(agent_name, True)
        last_resp = None

        try:
            while self.queue.has_messages(agent_name):
                msg = self.queue.dequeue(agent_name)
                if not msg:
                    break

                budget = self._delivery_budget.get()
                if budget is not None:
                    if budget[0] <= 0:
                        raise RuntimeError("Message delivery limit exceeded")
                    budget[0] -= 1
                task_id = msg.get("task_id")
                agent = self.agents[agent_name]

                # Prepare payload with history if needed
                payload = dict(msg)
                if hasattr(agent, "use_memory") and getattr(agent, "use_memory", False):
                    payload["history"] = self.memory.get_agent_history(agent_name, limit=10)

                # Process message
                if hasattr(agent, "receive_message"):
                    response = await agent.receive_message(payload)
                elif hasattr(agent, "process"):
                    response = await agent.process(payload)
                else:
                    response = {"error": f"Agent '{agent_name}' cannot process messages"}

                # Parse and normalize response
                response = coerce_decision(response)
                response = normalize_receiver(response)
                last_resp = response

                # Update statistics
                self._accumulate_stats(task_id, agent_name, response)

                # === 新逻辑：Reasoning 内循环（不路由到其他 agent） ===
                if response.get("message_type") == "reasoning":
                    # 记录到内存（sender/receiver 都是自己），打印简洁日志
                    self.memory.add(agent_name, agent_name, response, task_id)
                    self._log_agent_reasoning(agent_name, response)

                    # 直接推动同一 agent 继续下一步：往本 agent 的队列再次注入“继续”消息
                    self.queue.enqueue(
                        agent_name,
                        {"sender": agent_name, "content": {"_continue": True}, "task_id": task_id}
                    )
                    continue  # 不做路由，继续处理本队列

                # 常规日志
                self._log_agent_response(agent_name, response)

                # 路由到下一 agent（Submit 除外）
                target = response.get("receiver")
                if target and target != "Submit":
                    if target not in self.agents:
                        raise ValueError(f"{agent_name} addressed an unknown agent {target!r}")
                    self.memory.add(agent_name, target, response, task_id)
                    self._log_route(agent_name, target, response)
                    self.queue.enqueue(
                        target,
                        {"sender": agent_name, "content": response, "task_id": task_id}
                    )

        finally:
            self.queue.set_processing(agent_name, False)

        return last_resp

    # ---------- Unified Logging ----------
    def _log_route(self, sender: str, receiver: str, message: Dict[str, Any]):
        if not self.verbose:
            return
        comm_type = (
            message.get("communication_type")
            or message.get("content", {}).get("communication_type")
            or "discussion"
        )
        text = message.get("message") or message.get("content", {}).get("message") or str(message)[:120]
        print(f"→ Route: {sender} → {receiver} ({comm_type}) | {str(text)[:100].replace(chr(10),' ')}")

    def _log_agent_reasoning(self, agent: str, resp: Dict[str, Any]):
        if not self.verbose:
            return
        r = (resp.get("reasoning") or "")[:120].replace("\n", " ")
        print(f"[{agent}] ↻ Reasoning: {r}")

    def _log_agent_response(self, agent: str, resp: Dict[str, Any]):
        if not self.verbose:
            return
        if "error" in resp:
            print(f"[{agent}] ✗ Error: {resp['error']}")
            return
        if resp.get("receiver") == "Submit" or resp.get("status") == "complete" or resp.get("action") == "complete":
            final_text = resp.get("final_answer") or resp.get("result") or ""
            print(f"[{agent}] ✓ Terminal: {str(final_text)[:120].replace(chr(10),' ')}")
        else:
            nxt = resp.get("receiver")
            msg = resp.get("message", "")
            print(f"[{agent}] → Next: {nxt} | {str(msg)[:100].replace(chr(10),' ')}")

    # ---------- Lifecycle ----------
    async def start(self):
        self.running = True
        if self.verbose:
            print("Bus system started")

    async def stop(self):
        self.running = False
        if self.verbose:
            print("Bus system stopped")

    # ---------- Utilities ----------
    def get_history(self, limit: int = None):
        return self.memory.get(limit)

    def clear_memory(self):
        self.memory = MemoryModule()
        if self.verbose:
            print("Memory cleared")
