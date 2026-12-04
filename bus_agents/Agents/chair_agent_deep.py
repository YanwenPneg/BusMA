from bus_agents.bus import Participant
from pathlib import Path
import json
import re
import time
import asyncio
from typing import Any, Dict, List, Optional
from string import Template
import os
from bus_agents.utils.llm_interface import query_llm

def load_prompt(file_path: str) -> str:
    return Path(file_path).read_text(encoding="utf-8")


def remove_markdown(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text

def extract_json_substring(text: str) -> str:
    start = text.find('{')
    if start == -1:
        return text
    stack = []
    end_index = -1
    for i in range(start, len(text)):
        if text[i] == '{':
            stack.append('{')
        elif text[i] == '}':
            if stack:
                stack.pop()
            if not stack:
                end_index = i
                break
    if end_index != -1:
        return text[start:end_index + 1]
    return text[start:]

def robust_parse_json(text: str) -> Dict[str, Any]:
    text = remove_markdown(text)
    candidate = extract_json_substring(text)
    try:
        return json.loads(candidate)
    except Exception:
        result = {}
        message_match = re.search(r'"message"\s*:\s*"([^"]+)"', text, re.DOTALL)
        params_match = re.search(r'"parameters"\s*:\s*(\{.*?\})', text, re.DOTALL)
        calling_match = re.search(r'"calling"\s*:\s*"([^"]+)"', text)
        reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]+)"', text, re.DOTALL)
        if message_match:
            result["message"] = message_match.group(1)
        if params_match:
            try:
                result["parameters"] = json.loads(params_match.group(1))
            except Exception:
                result["parameters"] = {}
        if calling_match:
            result["calling"] = calling_match.group(1)
        if reasoning_match:
            result["reasoning"] = reasoning_match.group(1)
        return result

class ChairAgent(Participant):
    role = 'chair'
    description = 'Coordinates tasks and synthesizes replies.'
    def __init__(self, bus, debug_mode=False, name='ChairAgent'):
        self.debug_mode = debug_mode
        self.bus = bus
        self.conversation_memory: List[Dict[str, str]] = []
        self.responses: List[Dict[str, Any]] = []
        self.main_task = ""
        self.last_response: Dict[str, Any] = {}
        self.task_complete = False
        self.timeout_seconds = 600
        self.available_agents = []

        if hasattr(self.bus, 'register_agent'):
            self.bus.register_agent(name, self)
        else:
            self.bus.subscribe(name, self.on_receive)
            
        self.image_path: Optional[str] = None
        self.step_prompt_template = load_prompt(str(Path(__file__).resolve().parents[1] / "prompts" / "main_step_deep.txt"))
        self.final_prompt_template = load_prompt(str(Path(__file__).resolve().parents[1] / "prompts" / "main_final_deep.txt"))

    async def receive_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        content = message.get("content", {})
        if "sub_task" in content and "result" not in content:
            prompt = json.dumps({"task": self.main_task, "question": content["sub_task"],
                                 "responses": self.responses}, ensure_ascii=False)
            reply = await asyncio.to_thread(query_llm, "Answer the teammate's question as JSON with a result field.", prompt)
            answer = json.loads(reply)
            return {"result": answer.get("result", answer) if isinstance(answer, dict) else answer}
        self.on_receive(message)
        return {"status": "received", "agent": self.name}

    def add_message(self, role: str, content: str) -> None:
        self.conversation_memory.append({"role": role, "content": content})
        
    def set_available_agents(self, names):
        self.available_agents = list(names)

    def step(self) -> Dict[str, Any]:
        template_vars = {
            "task": self.main_task,
            "responses": json.dumps(self.responses),
            "last_response": json.dumps(self.last_response),
            "image_path": self.image_path if hasattr(self, 'image_path') else None,
            "available_agents": ", ".join(self.available_agents),
        }
        tmpl = Template(self.step_prompt_template)
        prompt = tmpl.substitute(**template_vars, **self.bus.prompt_context(self.name))
        if self.image_path:
            prompt = f"Note: An image is provided at path: {self.image_path}\n\n{prompt}"

        sys_prompt = "You are an intelligent agent that coordinates other agents to solve complex tasks."
        for attempt in range(3):
            response = query_llm(sys_prompt, prompt)
            try:
                step_output = json.loads(response)
            except (ValueError, TypeError):
                step_output = robust_parse_json(response) if isinstance(response, str) else {}
            if isinstance(step_output, dict):
                target = step_output.get("calling")
                if target in self.available_agents or str(target).strip().lower() == "submit":
                    break
                if not target and step_output.get("reasoning"):
                    break
            prompt += "\nReturn a valid decision. Available recipients: " + ", ".join(self.available_agents)
        else:
            raise ValueError("ChairAgent received three invalid decisions")
        if "calling" in step_output:
            val = step_output.get("calling")
            if isinstance(val, str) and val.strip().lower() == "submit":
                self.task_complete = True
        return step_output

    async def call_agent(self, step_decision: Dict[str, Any]) -> bool:
        if "calling" not in step_decision or str(step_decision["calling"]).lower() == "submit":
            return False
        agent_type = step_decision.get("calling")
        agent_message = step_decision.get("message", "")
        parameters = step_decision.get("parameters", {})
        if agent_type == self.bus.role_name("file") and self.image_path:
            parameters["image_path"] = self.image_path
        message = {
            "sub_task": agent_message,
            "parameters": parameters,
            "task_id": f"task_{time.time()}"
        }
        count = len(self.responses)
        result = await asyncio.wait_for(self.bus.send_message(self.name, agent_type, message), self.timeout_seconds)
        if len(self.responses) == count:
            if "result" in result:
                self.on_receive({"sender": agent_type, "content": result})
            else:
                raise RuntimeError(result.get("error") or f"{agent_type} returned without a reply")
        self.add_message("user", f"Sent task to {agent_type}: {agent_message}")
        return True

    def on_receive(self, message: Dict[str, Any]) -> None:
        if "content" in message and "payload" not in message:
            content = message.get("content", {})
            sender = message.get("sender", "Unknown")
            task_id = message.get("task_id", "")
            sub_task = content.get("sub_task", "Unknown task")
            result = content.get("result", content.get("message", "No result"))
        else:
            sender = message.get("sender", "Unknown")
            payload = message.get("payload", {})
            task_id = message.get("task_id", "")
            sub_task = payload.get("sub_task", "Unknown task")
            result = payload.get("result", "No result")
        self.add_message("user", f"Received response from {sender}")
        response = {
            "agent": sender,
            "message": result,
            "sub_task": sub_task,
            "timestamp": time.time()
        }
        self.responses.append(response)
        self.last_response = response

    def finalanswer(self) -> Dict[str, Any]:
        template_vars = {
            "main_task": self.main_task,
            "facts": ""
        }
        facts_list = []
        for response in self.responses:
            agent = response.get("agent", "Unknown")
            message = response.get("message", "No message")
            facts_list.append(f"{agent} found: {message}")
        template_vars["facts"] = "\n\n".join(facts_list)
        tmpl = Template(self.final_prompt_template)
        prompt = tmpl.substitute(**template_vars, **self.bus.prompt_context(self.name))
        if self.image_path:
            prompt = f"Note: The task involved an image at: {self.image_path}\n\n{prompt}"
        sys_prompt = "You are an intelligent agent providing a final comprehensive answer."
        for _ in range(3):
            final_response = query_llm(sys_prompt, prompt)
            try:
                parsed = json.loads(final_response)
            except (TypeError, ValueError):
                parsed = {}
            if isinstance(parsed, dict) and not parsed.get("error"):
                answer = parsed.get("final_answer", parsed.get("answer"))
                if answer is not None and answer != "":
                    parsed["final_answer"] = answer
                    return parsed
            prompt += "\nReturn the answer in the final_answer field of a JSON object."
        raise RuntimeError(f"{self.name} could not generate a final answer")

    async def run(self, task: str, image_path: Optional[str] = None) -> Dict[str, Any]:
        self.conversation_memory = []
        self.responses = []
        self.last_response = {}
        self.main_task = task
        self.task_complete = False
        if image_path and os.path.exists(image_path):
            self.image_path = image_path
        else:
            self.image_path = None
        self.add_message("user", f"Main task: {task}")

        iteration = 0
        max_iterations = 12
        while not self.task_complete and iteration < max_iterations:
            iteration += 1
            step_decision = await asyncio.to_thread(self.step)
            if self.task_complete:
                break
            if "calling" in step_decision and str(step_decision["calling"]).lower() != "submit":
                await self.call_agent(step_decision)
            elif "reasoning" in step_decision:
                reasoning_response = {
                    "agent": self.name,
                    "message": step_decision["reasoning"],
                    "timestamp": time.time()
                }
                self.responses.append(reasoning_response)
                self.last_response = reasoning_response

        final = await asyncio.to_thread(self.finalanswer)
        return final
