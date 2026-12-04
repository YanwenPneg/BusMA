from bus_agents.bus import Participant
from pathlib import Path
# chair_agent.py
import asyncio
import json
import re
import time
from typing import Any, Dict, List, Optional
from string import Template
from collections import defaultdict
import os

from bus_agents.utils.llm_interface_gemini import query_llm_gemini


# ---------- Helpers (沿用旧逻辑的健壮解析) ----------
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
    start = text.find("{")
    if start == -1:
        return text
    stack = []
    end_index = -1
    for i in range(start, len(text)):
        if text[i] == "{":
            stack.append("{")
        elif text[i] == "}":
            if stack:
                stack.pop()
            if not stack:
                end_index = i
                break
    if end_index != -1:
        return text[start : end_index + 1]
    return text[start:]

def robust_parse_json(text: str) -> Dict[str, Any]:
    text = remove_markdown(text)
    candidate = extract_json_substring(text)
    try:
        return json.loads(candidate)
    except Exception:
        result: Dict[str, Any] = {}
        def grab(pat, flags=re.DOTALL):
            m = re.search(pat, text, flags)
            return m.group(1).strip() if m else None
        for key in ["reasoning", "receiver", "calling", "communication_type", "message"]:
            v = grab(rf'"{key}"\s*:\s*"(.*?)"')
            if v is not None:
                result[key] = v
        params_match = re.search(r'"parameters"\s*:\s*(\{.*?\})', text, re.DOTALL)
        if params_match:
            try:
                result["parameters"] = json.loads(params_match.group(1))
            except Exception:
                result["parameters"] = {}
        return result


# ---------- ChairAgent ----------
class ChairAgent(Participant):
    role = 'chair'
    description = 'Coordinates tasks and synthesizes replies.'
    """
    - 分离 reasoning / calling（老逻辑保持）
    - 在 Bus 识别之前，本地先识别：若为 reasoning，则不返回给 Bus，直接写入 responses 并内循环，直到产出 calling 或 submit 再返回
    - 保留：responses / last_response、统计、日志、两段 prompt 从 txt 读取、终稿 finalanswer() 再跑一次 LLM
    """
    use_memory = True  # 让 Bus 注入 history（不强依赖）

    def __init__(
        self,
        name: str = "ChairAgent",
        max_steps: int = 10,
        debug_mode: bool = False,
        step_prompt_path: str = str(Path(__file__).resolve().parent / "main_step.txt"),
        final_prompt_path: str = str(Path(__file__).resolve().parent / "main_final.txt"),
        available_agents: Optional[List[str]] = None,
    ):
        self.name = name
        self.debug_mode = debug_mode
        self.max_steps = max_steps

        # 从 txt 读取模板（按你的要求不变）
        self.step_prompt_template = load_prompt(step_prompt_path)
        self.final_prompt_template = load_prompt(final_prompt_path)

        # 老式记忆
        self.conversation_memory: List[Dict[str, Any]] = []
        self.responses: List[Dict[str, Any]] = []
        self.last_response: Dict[str, Any] = {}

        # 任务上下文
        self.main_task: str = ""
        self.image_path: Optional[str] = None

        # 状态机
        self.next_action: str = "reasoning"  # "reasoning" | "calling"
        self.reasoning_count = 0
        self.calling_count = 0

        self.available_agents = available_agents or ["CodeAgent", "WebAgent", "ImageQAAgent"]

        # 发送统计
        self.send_stats = {
            "total_steps": 0,
            "reasoning_steps": 0,
            "calling_steps": 0,
            "submit": 0,
            "per_agent_calls": defaultdict(int),
            "comm_type_counts": defaultdict(int),
        }

    # ------- Logging / Memory -------
    def _log_route(self, sender: str, receiver: str, comm_type: str, msg: str):
        text = (msg or "")[:100].replace("\n", " ")
        print(f"→ Route: {sender} → {receiver} ({comm_type}) | {text}")

    def _log_reasoning(self, who: str, text: str):
        head = (text or "")[:120].replace("\n", " ")
        print(f"[{who}] ↻ Reasoning: {head}")

    def _log_terminal(self, who: str, text: str):
        head = (text or "")[:120].replace("\n", " ")
        print(f"[{who}] ✓ Terminal: {head}")

    def add_message(self, role: str, content: str) -> None:
        self.conversation_memory.append({"role": role, "content": content})

    # ------- Build step prompt -------
    def _build_step_prompt(self) -> str:
        template_vars = {
            "task": self.main_task,
            "responses": json.dumps(self.responses, ensure_ascii=False),
            "last_response": json.dumps(self.last_response, ensure_ascii=False),
            "image_path": self.image_path,
            "available_agents": ", ".join(self.available_agents),
            "current_action": self.next_action.upper(),
            "reasoning_count": self.reasoning_count,
            "calling_count": self.calling_count,
            "total_steps": self.reasoning_count + self.calling_count,
        }
        tmpl = Template(self.step_prompt_template)
        return tmpl.substitute(**template_vars, **self.bus.prompt_context(self.name))

    # ------- One step (不与 Bus 交互；只决策本步) -------
    def set_available_agents(self, names):
        self.available_agents = list(names)

    def _step_decision(self) -> Dict[str, Any]:
        prompt = self._build_step_prompt()
        for attempt in range(3):
            response = query_llm_gemini("", prompt, image_path=self.image_path)
            try:
                decision = json.loads(response)
            except (ValueError, TypeError):
                decision = robust_parse_json(response) if isinstance(response, str) else {}
            if isinstance(decision, dict):
                if "receiver" not in decision and "calling" in decision:
                    decision["receiver"] = decision.pop("calling")
                receiver = decision.get("receiver")
                if receiver in [*self.available_agents, "Submit"] or (
                    not receiver and decision.get("reasoning")
                ):
                    decision.setdefault("parameters", {})
                    return decision
            prompt = self._build_step_prompt() + "\nReturn a valid decision using one of the listed recipients or Submit."
        raise ValueError("ChairAgent received three invalid decisions")

    # ------- Consume reasoning locally until we get calling/submit -------
    def _consume_reasonings_until_action(self) -> Dict[str, Any]:
        """
        连续执行若干 reasoning 步（本地吞掉，不返回给 Bus），直到：
        - 产出 calling（带 receiver 且 != self.name），或
        - 产出 submit（receiver == 'Submit'）
        然后返回这一条用于 Bus 路由/终止。
        """
        guard = 0
        while True:
            # 达到总步数 → 强制提交
            if (self.reasoning_count + self.calling_count) >= self.max_steps:
                final_obj = self.finalanswer()
                fr = final_obj.get("reasoning") or "finalized (limit)"
                ans = final_obj.get("answer") or final_obj.get("final_answer") or ""
                final_json = json.dumps({"reasoning": fr, "answer": ans}, ensure_ascii=False)
                self.send_stats["submit"] += 1
                self._log_terminal(self.name, ans or final_json)
                return {
                    "message_type": "submit",
                    "reasoning": "Max steps reached; submit.",
                    "receiver": "Submit",
                    "final_answer": final_json
                }

            step_output = self._step_decision()

            # 判定是否为 reasoning
            is_reasoning = (
                ("reasoning" in step_output)
                and not step_output.get("receiver")  # 没有 receiver
            ) or (step_output.get("message_type") == "reasoning")

            if is_reasoning:
                # 填充并吞掉（本地记录，不返回 Bus）
                step_output["message_type"] = "reasoning"
                self.reasoning_count += 1
                self.send_stats["reasoning_steps"] += 1
                self.next_action = "calling"  # 下一步应当尝试 calling

                # 写入本地 responses/last_response
                reasoning_response = {
                    "agent": self.name,
                    "message": step_output.get("reasoning", ""),
                    "timestamp": time.time(),
                    "type": "reasoning",
                }
                self.responses.append(reasoning_response)
                self.last_response = reasoning_response

                # 打印
                # self._log_reasoning(self.name, step_output.get("reasoning", ""))

                # 继续内循环，直到拿到 calling 或 submit
                guard += 1
                if guard >= 8:  # 防守：连续 8 次纯 reasoning 仍未产生调用，直接让模型再决定一次动作
                    self.next_action = "calling"
                continue

            # 非 reasoning：calling 或 submit
            rcvr = step_output.get("receiver")
            if rcvr == "Submit":
                # 终稿（再走一次 LLM）
                final_obj = self.finalanswer()
                fr = final_obj.get("reasoning") or "finalized"
                ans = final_obj.get("answer") or final_obj.get("final_answer") or ""
                final_json = json.dumps({"reasoning": fr, "answer": ans}, ensure_ascii=False)
                step_output["message_type"] = "submit"
                step_output["final_answer"] = final_json
                self.send_stats["submit"] += 1
                # self._log_terminal(self.name, ans or final_json)
                return step_output

            # calling：补齐字段与统计，返回给 Bus 路由
            step_output["message_type"] = "calling"
            step_output.setdefault("communication_type", "discussion")
            step_output.setdefault("message", "")
            self.calling_count += 1
            self.send_stats["calling_steps"] += 1
            if rcvr:
                self.send_stats["per_agent_calls"][rcvr] += 1
            self.send_stats["comm_type_counts"][step_output["communication_type"]] += 1

            # 切回下一轮期望 reasoning
            self.next_action = "reasoning"

            # 打印路由日志
            # self._log_route(self.name, rcvr or "Unknown", step_output["communication_type"], step_output.get("message",""))

            return step_output  # 交给 Bus

    # ------- Final stage (保持旧逻辑，从 txt 读取再 LLM) -------
    def finalanswer(self) -> Dict[str, Any]:
        facts_list = []
        for response in self.responses:
            agent = response.get("agent", "Unknown")
            message = response.get("message", "No message")
            facts_list.append(f"{agent} found: {message}")
        facts_block = "\n\n".join(facts_list)

        template_vars = {"main_task": self.main_task, "facts": facts_block}
        tmpl = Template(self.final_prompt_template)
        prompt = tmpl.substitute(**template_vars, **self.bus.prompt_context(self.name))

        for attempt in range(3):
            final_response = query_llm_gemini("", prompt, image_path=self.image_path)
            if not isinstance(final_response, str) or not final_response.strip() or final_response.startswith("调用 Gemini LLM 出错:"):
                continue
            try:
                parsed = json.loads(remove_markdown(extract_json_substring(final_response)))
            except (TypeError, ValueError):
                parsed = robust_parse_json(final_response)
            if not isinstance(parsed, dict) or parsed.get("error"):
                continue
            if "answer" not in parsed and "final_answer" in parsed:
                parsed["answer"] = parsed["final_answer"]
            parsed.setdefault("reasoning", "finalized")
            parsed.setdefault("answer", final_response.strip())
            parsed.setdefault("final_answer", parsed["answer"])
            return parsed
        raise RuntimeError(f"{self.name} could not generate a final answer")

    async def receive_message(self, envelope: Dict[str, Any]) -> Any:
        """
        Bus 调用入口：本地先吞掉所有 reasoning，直到得到 calling/submit，再把那一步交给 Bus。
        """
        content = envelope.get("content", {}) or {}
        sender = envelope.get("sender", "Unknown")

        # 新任务启动
        if content.get("new_task") or ("task" in content and not self.main_task):
            self.conversation_memory = []
            self.responses = []
            self.last_response = {}
            task = str(content.get("task") or "")
            task = task.replace("$$", "[$]").replace("$", "[$").replace("\\", "\\\\")
            self.main_task = task
            self.image_path = content.get("image_path")
            self.next_action = "reasoning"
            self.reasoning_count = 0
            self.calling_count = 0
            self.add_message("user", f"Main task: {self.main_task}")
            if self.image_path:
                print(f"使用图像路径: {self.image_path}")

        # 记录来自其它 agent 的回复（保持旧逻辑）
        if sender not in ("User", self.name) and content:
            sub_task = content.get("message") or content.get("sub_task") or ""
            result = content.get("result") or content.get("message") or ""
            comm_type = content.get("communication_type", "discussion")
            response = {
                "agent": sender,
                "message": result,
                "sub_task": sub_task,
                "communication_type": comm_type,
                "timestamp": time.time()
            }
            self.responses.append(response)
            self.last_response = response
            # self._log_route(sender, self.name, comm_type, str(result))

        # —— 核心：在返回给 Bus 之前，先把所有 reasoning 在本地吃掉，得到 calling/submit 再返回
        step_decision = await asyncio.to_thread(self._consume_reasonings_until_action)

        self.send_stats["total_steps"] = self.reasoning_count + self.calling_count
        return step_decision

    # 可选：对外统计
    def get_stats(self) -> Dict[str, Any]:
        return {
            "task": self.main_task,
            "image_path": self.image_path,
            "total_steps": self.reasoning_count + self.calling_count,
            "reasoning_steps": self.send_stats["reasoning_steps"],
            "calling_steps": self.send_stats["calling_steps"],
            "submit": self.send_stats["submit"],
            "per_agent_calls": dict(self.send_stats["per_agent_calls"]),
            "comm_type_counts": dict(self.send_stats["comm_type_counts"]),
        }
