import asyncio
import json
import re
from pathlib import Path
from string import Template
from typing import Any, Dict, List, Optional

from bus_agents.bus import Participant
from bus_agents.tool_registry import Tool, ToolRegistry
from bus_agents.utils.llm_interface import query_llm


def load_system_prompt(file_path: str) -> str:
    """
    Load system prompt from file, used to guide LLM in generating tool calls JSON.
    """
    return Path(file_path).read_text(encoding='utf-8')


class BaseAgent(Participant):
    def __init__(self, bus, prompt_path: str, agent_name: str):
        """
        Initialize BaseAgent:
          - Register available tools (to be done by subclasses)
          - Load system prompt
          - Initialize conversation history
          - Register to Bus
        """
        self.bus = bus
        self.name = agent_name

        # Initialize tool registry
        self.tool_registry = ToolRegistry()

        # Register tools (implemented by subclasses)
        self.register_tools()

        # Load system prompt and inject tool descriptions
        self.prompt_template = load_system_prompt(prompt_path)

        self.conversation_history = []  # Messages like {"role": "assistant" or "user", "content": "…"}

        # Register to new Bus
        self.bus.register_agent(agent_name, self)

    @property
    def agent_name(self):
        return self.name

    @property
    def system_prompt(self):
        prompt = self.prompt_template.replace("{{TOOLS}}", json.dumps(self.tool_registry.get_tool_descriptions(), indent=2))
        return Template(prompt).safe_substitute(self.bus.prompt_context(self.name))

    async def receive_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        sender = message.get("sender")
        task = self._task_info(message)
        task_id = message.get("content", {}).get("task_id", message.get("task_id"))
        self.add_message("user", f"Received task: {task['sub_task']}")
        try:
            result = await asyncio.to_thread(self.run_task, task)
            target = result.get("calling")
            answer = result.get("message", "No message")
            if target and target not in (self.name, sender):
                peer = await self.bus.request_peer(self.name, target, {"task_id": task_id, "sub_task": answer})
                answer = peer.get("result", peer.get("message", peer))
            reply = {"task_id": task_id, "sub_task": task["sub_task"], "result": answer}
        except Exception as exc:
            reply = {"task_id": task_id, "sub_task": task["sub_task"], "result": f"Error: {exc}",
                     "status": "error", "error": str(exc)}
        if sender in self.bus.agents:
            await self.bus.send_message(self.name, sender, reply)
        return reply

    def register_tools(self):
        """Register tools - to be implemented by subclasses"""
        pass

    def add_message(self, role: str, content: str) -> None:
        """
        Add a message to the conversation history.
        """
        self.conversation_history.append({"role": role, "content": content})

    def format_history_for_llm(self, history) -> str:
        """
        Format history results into a text format more easily understood by LLM.
        Supports multiple history data formats.
        """
        if not history:
            return ""

        # Parse history data, ensure we have a processable format
        if isinstance(history, str):
            try:
                # Try to parse as JSON string
                history = json.loads(history)
            except json.JSONDecodeError:
                # If can't parse as JSON, return string directly
                return f"PREVIOUS RESULTS:\n{history}\n"

        # Process different types of history data structures
        formatted_history = "PREVIOUS AGENT OUTPUTS (RELEVANT CONTEXT):\n\n"

        # Process list format
        if isinstance(history, list):
            for i, item in enumerate(history):
                # Process new format: structured dictionary
                if isinstance(item, dict) and "sender" in item and "result" in item:
                    agent = item.get("sender", "Unknown")
                    task = item.get("sub_task", "Unknown task")
                    result = item.get("result", "No result")

                    formatted_history += f"[{i+1}] Agent: {agent}\n"
                    formatted_history += f"    Task: {task}\n"
                    formatted_history += f"    Content: {result}\n\n"
                # Process old format or simple string
                else:
                    formatted_history += f"[{i+1}] Content: {str(item)}\n\n"

        # Process other formats
        elif isinstance(history, dict):
            # Check if it's a standard format single result
            if any(key in ["sender", "sub_task", "result"] for key in history.keys()):
                agent = history.get("sender", "Unknown")
                task = history.get("sub_task", "Unknown task")
                result = history.get("result", "No result")

                formatted_history += f"[1] Agent: {agent}\n"
                formatted_history += f"    Task: {task}\n"
                formatted_history += f"    Content: {result}\n\n"
            else:
                # Might be a dictionary of multiple sub-agent results, each key represents a sub-agent
                for i, (agent_name, result) in enumerate(history.items()):
                    formatted_history += f"[{i+1}] Agent: {agent_name}\n"
                    formatted_history += f"    Content: {str(result)}\n\n"
        else:
            # Other types, convert to string directly
            formatted_history += f"[1] Content: {str(history)}\n\n"

        return formatted_history

    def construct_task_prompt(self, task_info: Dict[str, Any]) -> str:
        """
        Construct a clear task prompt, clearly distinguishing tasks, parameters and historical content.
        """
        prompt_parts = []

        # 1. Add task description
        sub_task = task_info.get("sub_task", "No specific task provided")
        print(f"Sub task: {sub_task}")
        prompt_parts.append(f"PRIMARY TASK:\n{sub_task}")

        # 2. Add task parameters (if any)
        parameters = task_info.get("parameters", {})
        if parameters and isinstance(parameters, dict):
            params_without_history_or_context = {k: v for k, v in parameters.items() if k not in ["history", "related_context"]}
            if params_without_history_or_context:
                params_str = "\n".join([f"- {k}: {v}" for k, v in params_without_history_or_context.items()])
                prompt_parts.append(f"PARAMETERS:\n{params_str}")


        # 3. Add user custom prompt (if any)
        user_prompt = task_info.get("prompt", "")
        if user_prompt and user_prompt != sub_task:
            prompt_parts.append(f"ADDITIONAL INSTRUCTIONS:\n{user_prompt}")

        # 4. Add explicit instructions on how to handle historical data
        if "history" in task_info and task_info["history"]:
            prompt_parts.append("NOTE: The 'PREVIOUS AGENT OUTPUTS' section below contains context that may be relevant to your task.")

        return "\n\n".join(prompt_parts)

    def construct_full_prompt(self, task_info: Dict[str, Any]) -> str:
        """
        Construct the complete prompt string to send to LLM,
        clearly distinguishing system prompt, conversation history, task description and historical data.
        """
        messages = []

        # 1. System prompt
        messages.append({"role": "system", "content": self.system_prompt})

        # 2. Conversation history
        messages.extend(self.conversation_history)

        # 3. Construct clear task prompt
        task_prompt = self.construct_task_prompt(task_info)

        # 4. If there are historical results, format them in a way easily understood by LLM
        if "history" in task_info and task_info["history"]:
            formatted_history = self.format_history_for_llm(task_info["history"])
            # Combine task and historical data into a clear prompt
            combined_prompt = f"{task_prompt}\n\n{formatted_history}"
            messages.append({"role": "user", "content": combined_prompt})
        else:
            # No historical data, just send task prompt
            messages.append({"role": "user", "content": task_prompt})

        # Convert to text format
        full_prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
        return full_prompt

    def parse_llm_json(self, llm_output: str) -> Dict[str, Any]:
        """
        Try to parse LLM output into a JSON object, get "thought", "action", "calling" and "message" fields.

        calling field can be:
        - false/False: continue with tools
        - Registered recipient name: send message to that agent
        """
        output = llm_output.strip()
        if output.startswith("```"):
            lines = output.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            output = "\n".join(lines).strip()
        try:
            parsed = json.loads(output)
            if "action" not in parsed and "code" in parsed:
                parsed["action"] = parsed.pop("code")

            # Handle calling field - can be boolean or string
            calling = parsed.get("calling", False)
            if isinstance(calling, bool):
                calling = False if not calling else self.bus.role_name("chair")  # Default to ChairAgent if true
            elif isinstance(calling, str) and calling.lower() == "false":
                calling = False
            # Otherwise keep as string (agent name)

            return {
                "thought": parsed.get("thought", ""),
                "action": parsed.get("action", {}),
                "calling": calling,
                "message": parsed.get("message", "")
            }
        except Exception as e:
            # Fallback: try to extract components using regex
            tool_match = re.search(r'"tool"\s*:\s*"([^"]+)"', output)
            params_match = re.search(r'"parameters"\s*:\s*(\{.*\})', output)
            thought_match = re.search(r'"thought"\s*:\s*"([^"]+)"', output)
            calling_match = re.search(r'"calling"\s*:\s*["\']?([^"\']+)["\']?', output)
            message_match = re.search(r'"message"\s*:\s*"([^"]+)"', output)
            tool = tool_match.group(1) if tool_match else ""
            params_str = params_match.group(1) if params_match else "{}"
            try:
                parameters = json.loads(params_str)
            except (TypeError, ValueError):
                parameters = {}
            thought = thought_match.group(1) if thought_match else ""

            # Parse calling field
            calling_val = calling_match.group(1) if calling_match else "false"
            if calling_val.lower() == "false":
                calling = False
            else:
                calling = calling_val  # Agent name

            message = message_match.group(1) if message_match else ""
            return {"thought": thought, "action": {"tool": tool, "parameters": parameters}, "calling": calling, "message": message}

    def think(self, prompt_text: str) -> Dict[str, Any]:
        """
        Call query_llm to get LLM output, and parse to JSON.
        Returns thought, action, calling (False or agent name), and message.
        """
        llm_raw_output = query_llm(prompt_text, 'work hard')

        parsed = self.parse_llm_json(llm_raw_output)
        print(f"LLM Output: {parsed}")
        return {
            "thought": parsed.get("thought", ""),
            "action": parsed.get("action", {}),
            "calling": parsed.get("calling", False),
            "message": parsed.get("message", "")
        }

    def run_task(self, task_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        ReAct loop: think, execute tool, observe result, until calling an agent.
        Returns dict with 'calling' (agent name) and 'message'.
        """
        max_iterations = task_info.get("max_iterations", 10)
        message = ""
        calling = False

        for i in range(1, max_iterations + 1):
            prompt_text = self.construct_full_prompt(task_info)

            step_output = self.think(prompt_text)
            thought = step_output.get("thought", "")
            action = step_output.get("action", {})
            calling = step_output.get("calling", False)
            message = step_output.get("message", "")

            self.add_message("assistant", f"Iteration {i} Thought: {thought}")
            self.add_message("assistant", f"Iteration {i} Action: {json.dumps(action)}")

            # Check if we should terminate - calling is not False means send to an agent
            if calling:  # calling is an agent name (string)
                break

            tool_name = action.get("tool", "")
            parameters = action.get("parameters", {})

            if not tool_name:
                obs = "Error: No tool specified in action"
                self.add_message("user", f"Observation (Iteration {i}): {obs}")
                continue

            # Execute tool and get result
            result = self.tool_registry.execute_tool(tool_name, parameters)

            self.add_message("user", f"Observation (Iteration {i}): {result}")

        if not message:
            message = "No message provided"

        # If no calling specified, default to ChairAgent
        if not calling:
            calling = self.bus.role_name("chair")

        return {"calling": calling, "message": message}

    @staticmethod
    def _task_info(message: Dict[str, Any]) -> Dict[str, Any]:
        content = message.get("content", {})
        payload = content.get("payload", content)
        parameters = dict(payload["parameters"]) if isinstance(payload.get("parameters"), dict) else {}
        for key, value in payload.items():
            if key not in ("sub_task", "parameters", "history", "max_iterations", "prompt"):
                parameters.setdefault(key, value)
        task = {
            "sub_task": payload.get("sub_task", payload.get("message", payload.get("task", "No specific task provided"))),
            "parameters": parameters,
            "history": payload.get("history", parameters.get("history")),
            "max_iterations": payload.get("max_iterations", 10),
        }
        if "prompt" in payload:
            task["prompt"] = payload["prompt"]
        return task

    def on_receive(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Run the legacy synchronous entry point and return its result envelope."""
        task = self._task_info(message)
        self.add_message("user", f"Received task: {task['sub_task']}")
        result = self.run_task(task)
        return {"status": "completed", "agent": self.name, "target": result["calling"], "result": result["message"]}
