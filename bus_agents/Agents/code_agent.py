from bus_agents.bus import Participant
import sys
from pathlib import Path
# agents/code_agent.py

import json
import os
import re
import subprocess
import tempfile
from string import Template
import asyncio
from typing import Any, Dict, Optional, List

from bus_agents.utils.llm_interface import query_llm


def load_system_prompt(file_path: str = str(Path(__file__).resolve().parents[1] / "prompts" / "code_prompt.txt")) -> str:
    """Load system prompt text from a separate file."""
    return Path(file_path).read_text(encoding="utf-8")


def run_code(code: str) -> str:
    """Write code to temporary file, execute it, and return execution output or error."""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
            tmp.write(code)
            tmp_filename = tmp.name

        result = subprocess.run(
            [sys.executable, tmp_filename],
            capture_output=True,
            text=True,
            timeout=30
        )
        output = result.stdout.strip()
        error = result.stderr.strip()
        os.remove(tmp_filename)

        if error:
            return f"Error: {error}"
        
        return output if output else "Code executed with no output."
    except Exception as e:
        return f"Error executing code: {e}"


class CodeAgent(Participant):
    role = 'code'
    description = 'Writing and executing code, data processing, calculations, analysis, mathematical reasoning, logic puzzles\n  - Give all Math task to him, do not reason by yourself\n  - If his return a empty or wrong message, change a angle or subtask and guide him.'
    def __init__(self, bus, debug_mode=False, name='CodeAgent'):
        """Initialize CodeAgent."""
        self.debug_mode = debug_mode
        self.bus = bus
        self.system_prompt = load_system_prompt()
        self.conversation_history = []
        
        # Register to new Bus
        self.bus.register_agent(name, self)

    async def receive_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Async message handler for new Bus."""
        try:
            await self._handle_message(message)
            return {"status": "processed", "agent": self.name}
        except Exception as e:
            # 出错也尽量通知 ChairAgent
            try:
                sender = message.get("sender", self.bus.role_name("chair"))
                content = message.get("content", {})
                payload = content.get("payload", content)
                sub_task = payload.get("sub_task", "No sub task provided")
                task_id = content.get("task_id", message.get("task_id"))
                await self.bus.send_message(
                    self.name,
                    sender or self.bus.role_name("chair"),
                    {
                        "task_id": task_id,
                        "sub_task": sub_task,
                        "result": f"Error: {str(e)}"
                    }
                )
            finally:
                return {"status": "error", "agent": self.name, "error": str(e)}

    def add_message(self, role: str, content: str) -> None:
        """Add message to conversation history."""
        self.conversation_history.append({"role": role, "content": content})

    def format_history_for_llm(self, history) -> str:
        """Format history results into text format more easily understood by LLM."""
        if not history:
            return ""
        
        if isinstance(history, str):
            try:
                history = json.loads(history)
            except json.JSONDecodeError:
                return f"PREVIOUS AGENT OUTPUT:\n{history}\n"
        
        formatted_history = "PREVIOUS AGENT OUTPUTS (MAIN CONTENT TO PROCESS):\n\n"
        
        if isinstance(history, list):
            for i, item in enumerate(history):
                if isinstance(item, dict) and "sender" in item and "result" in item:
                    agent = item.get("sender", "Unknown")
                    task = item.get("sub_task", "Unknown task")
                    result = item.get("result", "No result")
                    
                    formatted_history += f"[{i+1}] Agent: {agent}\n"
                    formatted_history += f"    Task: {task}\n"
                    formatted_history += f"    Content: {result}\n\n"
                else:
                    formatted_history += self._format_history_item(item, i+1)
        elif isinstance(history, dict):
            formatted_history += self._format_history_item(history, 1)
        else:
            formatted_history += f"[1] Content: {str(history)}\n\n"
            
        return formatted_history
        
    def _format_history_item(self, item, index):
        """Helper method: format single history item"""
        if isinstance(item, str):
            return f"[{index}] Content: {item}\n\n"
            
        if not isinstance(item, dict):
            return f"[{index}] Content: {str(item)}\n\n"
            
        agent = item.get("sender", "Unknown")
        
        task_keys = ["sub_task", "task", "description", "prompt"]
        task = "Unknown task"
        for key in task_keys:
            if key in item:
                task = item[key]
                break
                
        result_keys = ["result", "output", "response", "answer", "content", "message"]
        result = None
        for key in result_keys:
            if key in item:
                result = item[key]
                break
                
        if result is None:
            known_keys = set(task_keys + result_keys + ["sender", "receiver", "timestamp"])
            remaining_keys = {k: v for k, v in item.items() if k not in known_keys}
            if remaining_keys:
                result = str(remaining_keys)
            else:
                result = "No explicit result found"
                
        formatted = f"[{index}] Agent: {agent}\n"
        formatted += f"    Task: {task}\n"
        formatted += f"    Content: {result}\n\n"
        
        return formatted

    def construct_task_prompt(self, task_info: Dict[str, Any]) -> str:
        """Construct a clear task prompt."""
        prompt_parts = []
        
        sub_task = task_info.get("sub_task", "No specific task provided")
        prompt_parts.append(f"PRIMARY TASK:\n{sub_task}")
        
        parameters = task_info.get("parameters", {})
        if parameters and isinstance(parameters, dict):
            params_without_history = {k: v for k, v in parameters.items() if k != "history"}
            if params_without_history:
                params_str = "\n".join([f"- {k}: {v}" for k, v in params_without_history.items()])
                prompt_parts.append(f"PARAMETERS (Configuration):\n{params_str}")
        
        user_prompt = task_info.get("prompt", "")
        if user_prompt and user_prompt != sub_task:
            prompt_parts.append(f"ADDITIONAL INSTRUCTIONS:\n{user_prompt}")
        
        if "history" in task_info and task_info["history"]:
            prompt_parts.append("IMPORTANT: The content provided in the 'PREVIOUS AGENT OUTPUTS' section below is the MAIN DATA you need to process for this task.")
        
        return "\n\n".join(prompt_parts)

    def construct_full_prompt(self, task_info: Dict[str, Any]) -> str:
        """Construct complete prompt string to send to LLM."""
        messages = []
        
        messages.append({"role": "system", "content": Template(self.system_prompt).safe_substitute(self.bus.prompt_context(self.name))})
        messages.extend(self.conversation_history)
        
        task_prompt = self.construct_task_prompt(task_info)
        
        if "history" in task_info and task_info["history"]:
            formatted_history = self.format_history_for_llm(task_info["history"])
            combined_prompt = f"{task_prompt}\n\n{formatted_history}"
            messages.append({"role": "user", "content": combined_prompt})
        else:
            messages.append({"role": "user", "content": task_prompt})
            
        full_prompt = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])
        return full_prompt

    def parse_llm_json(self, llm_output: str) -> Dict[str, Any]:
        """
        Parse LLM output as JSON. 
        自动转换 receiver→calling, answer→message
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
            if "receiver" in parsed and "calling" not in parsed:
                parsed["calling"] = parsed.pop("receiver")
            
            if "answer" in parsed and "message" not in parsed:
                parsed["message"] = parsed.pop("answer")
            calling = parsed.get("calling", False)
            if isinstance(calling, str) and calling.lower() == "false":
                calling = False
            
            if "calling" in parsed and "message" in parsed and parsed.get("calling"):
                return {
                    "is_final_answer": True,
                    "thought": parsed.get("thought", ""),
                    "calling": parsed["calling"],
                    "message": parsed["message"]
                }
            else:
                return {
                    "is_final_answer": False,
                    "thought": parsed.get("thought", ""),
                    "code": parsed.get("code", ""),
                    "submit": parsed.get("submit", False)
                }
        except Exception as e:
            # Try to parse with regex
            thought_match = re.search(r'"thought"\s*:\s*"([^"]+)"', output, re.DOTALL)
            
            # 同时支持 receiver 和 calling
            receiver_match = re.search(r'"receiver"\s*:\s*"([^"]+)"', output, re.DOTALL)
            calling_match = re.search(r'"calling"\s*:\s*"([^"]+)"', output, re.DOTALL)
            
            # 同时支持 answer 和 message
            answer_match = re.search(r'"answer"\s*:\s*"([^"]+)"', output, re.DOTALL)
            message_match = re.search(r'"message"\s*:\s*"([^"]+)"', output, re.DOTALL)
            
            # 优先使用新字段，回退到旧字段
            target = calling_match.group(1) if calling_match else (receiver_match.group(1) if receiver_match else None)
            msg = message_match.group(1) if message_match else (answer_match.group(1) if answer_match else None)
            
            if target and msg:
                return {
                    "is_final_answer": True,
                    "thought": thought_match.group(1) if thought_match else "",
                    "calling": target,
                    "message": msg
                }
            
            # Otherwise try to parse as iteration format
            code_match = re.search(r'"code"\s*:\s*"([^"]+)"', output, re.DOTALL)
            submit_match = re.search(r'"submit"\s*:\s*(true|false)', output, re.IGNORECASE)
            
            thought = thought_match.group(1) if thought_match else ""
            code = code_match.group(1) if code_match else ""
            code = code.replace('\\n', '\n')
            submit_val = submit_match.group(1).lower() == "true" if submit_match else False
            
            return {
                "is_final_answer": False,
                "thought": thought,
                "code": code,
                "submit": submit_val
            }

    def think(self, prompt_text: str) -> Dict[str, Any]:
        """Call query_llm to get LLM output and parse as JSON."""
        llm_raw_output = query_llm(prompt_text, 'work hard')
        print("LLM Raw Output:")
        print(llm_raw_output)
        
        parsed = self.parse_llm_json(llm_raw_output)
        print(parsed)
        
        # Check if this is final answer
        if parsed.get("is_final_answer", False):
            return {
                "is_final_answer": True,
                "thinking": parsed.get("thought", ""),
                "calling": parsed.get("calling", self.bus.role_name("chair")),
                "message": parsed.get("message", "")
            }
        else:
            return {
                "is_final_answer": False,
                "thinking": parsed.get("thought", ""),
                "code": parsed.get("code", ""),
                "complete": parsed.get("submit", False)
            }

    def run_task(self, task_info: Dict[str, Any]) -> Dict[str, Any]:
        """Loop calling think() and run_code(), handling both iteration and final answer formats"""
        max_iterations = task_info.get("max_iterations", 1)
        task_description = task_info.get("sub_task", "code task")
        
        final_code = None
        last_result = None
        final_message = None
        calling = self.bus.role_name("chair")

        for i in range(1, max_iterations + 1):
            prompt_text = self.construct_full_prompt(task_info)

            step_output = self.think(prompt_text)
            
            # Check if this is final answer
            if step_output.get("is_final_answer", False):
                final_message = step_output.get("message", "")
                calling = step_output.get("calling", self.bus.role_name("chair"))
                thinking = step_output.get("thinking", "")
                
                self.add_message("assistant", f"Final Thought: {thinking}")
                self.add_message("assistant", f"Final Answer: {final_message}")
                break
            
            # Otherwise, process as normal iteration
            thinking = step_output["thinking"]
            code_text = step_output["code"]
            is_complete = step_output["complete"]

            self.add_message("assistant", f"Iteration {i} Thought: {thinking}")
            self.add_message("assistant", f"Iteration {i} Code: {code_text}")

            if not code_text.strip():
                break

            result = run_code(code_text)
            
            last_result = result
            final_code = code_text

            observation_msg = f"Observation (Iteration {i}):\n{result}"
            self.add_message("user", observation_msg)

            # Check if we need to prompt for final answer
            if is_complete:
                # Add a prompt to generate final answer (保持原prompt不变)
                self.add_message("user", "Now please provide your final answer in the format: {thought, receiver, answer}")
                continue

        if final_code and not final_message:
            output_filename = task_info.get("output_filename", "generated_code.py")
            try:
                with open(output_filename, "w", encoding="utf-8") as f:
                    f.write(final_code)
            except Exception:
                pass
        
        # 返回统一格式
        return {
            "calling": calling,
            "message": final_message if final_message else last_result,
            "execution_result": last_result
        }

    async def _handle_message(self, message: Dict[str, Any]) -> None:
        content = message.get("content", {})
        payload = content.get("payload", content)
        sender = message.get("sender", self.bus.role_name("chair"))
        task_id = content.get("task_id", message.get("task_id"))
        
        history = None
        if "history" in payload:
            history = payload["history"]
        elif "parameters" in payload and isinstance(payload["parameters"], dict) and "history" in payload["parameters"]:
            history = payload["parameters"]["history"]
        
        sub_task = payload.get("sub_task", "No sub task provided")
        parameters = payload.get("parameters", {}) if isinstance(payload.get("parameters"), dict) else {}
        
        param_parts = []
        for key, value in parameters.items():
            if key != "history":
                param_parts.append(f"{key}: {value}")
        
        prompt = f"Task: {sub_task}"
        if param_parts:
            prompt += ". Parameters: " + ", ".join(param_parts)
        
        unified_payload = {
            "sub_task": sub_task,
            "prompt": prompt,
            "parameters": {k: v for k, v in parameters.items() if k != "history"},
            "max_iterations": 10,
            "history": history,
            "output_filename": "final_generated_code.py"
        }
        
        task_description = unified_payload.get('sub_task', unified_payload.get('prompt', 'Unknown task'))
        has_history = history is not None and len(history) > 0
            
        self.add_message("user", f"Received task: {task_description}" + 
                         (f" with historical data from other agents" if has_history else ""))
        
        # Run task and get results（保持原有调用）
        if not self.bus.original_tools:
            peers = [name for name in self.bus.get_agent_list() if name != self.name]
            unified_payload["prompt"] += "\nAvailable teammates: " + ", ".join(peers)
        result = await asyncio.to_thread(self.run_task, unified_payload)
        target = result.get("calling")
        if not self.bus.original_tools and target and target not in (sender, self.name):
            # Follow the worker's explicit address before replying to its caller.
            reply = await self.bus.request_peer(
                self.name, target, {"task_id": task_id, "sub_task": result.get("message") or sub_task}
            )
            result["message"] = reply.get("result", reply)

        # 关键：按 ChairAgent 新 Bus 期望，顶层返回 sub_task/result（不嵌 payload）
        reply = {
            "task_id": task_id,
            "sub_task": unified_payload.get("sub_task", "Unknown code task"),
            "result": result.get("message", "No result")
        }

        # 关键：异步发送回 ChairAgent（不要使用 asyncio.run）
        await self.bus.send_message(self.name, sender or self.bus.role_name("chair"), reply)


# === 关键改动 5: 测试代码适配 ===
