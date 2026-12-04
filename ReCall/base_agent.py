# base_recall_agent.py
# -*- coding: utf-8 -*-
"""
Base ReCall Agent - ReAct variant with reasoning+acting and reasoning+calling states

需求满足：
1) 每次收到一条消息都会重置迭代计数与本轮 reasoning/工具结果（对话历史可按需保留）
2) 当达到最大迭代数时，返回一次 call 到 ChairAgent，携带本轮 reasoning 轨迹等信息
3) **新增**：每一步 LLM 输出的 JSON 决策原样记录（decision_log），并“拼在上面”到 conversation_history
   - call/complete/上限报告时会把 decision_log 一起打包回上游（message/context 字段）
"""

import json
import asyncio
from typing import Dict, Any, List, Optional, Callable
from abc import ABC
import regex as re

# 你的 LLM 接口（保持与现有工程一致）
from .llm_interface import query_llm_gemini


# --------- Utils: LLM 输出解析 ---------
def _extract_json_block(text: str) -> Optional[str]:
    """从任意文本中提取首个 JSON 对象 {...}；失败返回 None。"""
    if not isinstance(text, str):
        return None
    m = re.search(r'\{(?:[^{}]|(?R))*\}', text, re.DOTALL)
    return m.group(0) if m else None


def _robust_parse_llm_output(response: Any) -> dict:
    """
    统一解析 LLM 输出：
    - 若是 {'raw_text': '...'} → 解包 raw_text
    - 若是 str → 提取/解析 JSON
    - 若是 dict → 直接返回
    解析失败则返回 {'error': '...'}
    """
    if isinstance(response, dict) and "raw_text" not in response:
        return response

    if isinstance(response, dict) and isinstance(response.get("raw_text"), str):
        text = response["raw_text"]
        json_text = _extract_json_block(text) or text
        try:
            return json.loads(json_text)
        except Exception as e:
            return {"error": f"Failed to parse JSON from raw_text: {str(e)}", "raw": text[:500]}

    if isinstance(response, str):
        text = response
        json_text = _extract_json_block(text) or text
        try:
            return json.loads(json_text)
        except Exception as e:
            return {"error": f"Failed to parse JSON from string: {str(e)}", "raw": text[:500]}

    return {"error": f"Unsupported LLM response type: {type(response).__name__}"}


def _normalize_decision(decision: dict) -> dict:
    """
    统一关键字段：
    - calling -> receiver
    - 推断 action（优先 act，其次 call，否则 complete）
    """
    if not isinstance(decision, dict):
        return {"error": "Decision is not a dict"}

    if "receiver" not in decision and "calling" in decision:
        decision["receiver"] = decision.pop("calling")
    elif "receiver" in decision and "calling" in decision:
        decision.pop("calling", None)

    if "action" not in decision:
        if "tool" in decision:
            decision["action"] = "act"
        elif "receiver" in decision:
            decision["action"] = "call"
        elif "result" in decision:
            decision["action"] = "complete"

    return decision


# --------- Agent 实现 ---------
from bus_agents.bus import Participant
from bus_agents.tool_registry import ToolRegistry


class BaseReCallAgent(Participant, ABC):
    # 让新 Bus 能检测到
    use_memory = True
    tool_aliases = {}

    def __init__(
        self,
        name: str,
        prompt_file: Optional[str] = None,
        tools: Optional[Dict[str, Callable]] = None,
        max_iterations: int = 10,
        use_memory: bool = True,              # ← 新增
        chair_agent_name: str = "ChairAgent",
        debug_print: bool = False,
        max_conv_history: int = 200,
    ):
        self.name = name
        self.tools = tools or {}
        self.tool_registry = ToolRegistry()
        self.max_iterations = max_iterations
        self.current_iteration = 0
        self.debug_print = debug_print
        self.max_conv_history = max_conv_history

        # NEW: 保存实例级开关，覆盖类属性
        self.use_memory = use_memory          # ← 新增

        # Prompt 模板
        self.prompt_template = self._load_prompt(prompt_file)

        # 会话/任务状态
        self.task_memory: List[str] = []
        self.tool_results: List[Dict[str, Any]] = []
        self.decision_log: List[dict] = []
        self.conversation_history: List[Dict[str, Any]] = []

        self.available_agents: List[str] = []
        self.show_peers = True
        self.current_task: Optional[str] = None
        self.sender: Optional[str] = None
        self.chair_agent_name: str = chair_agent_name
        self.register_tools()

    def register_tools(self):
        'Register OctoTools instances with self.tool_registry in subclasses.'

    def _tool_prompt(self):
        names = list(self.tools)
        for spec in self.tool_registry.get_tool_descriptions():
            if spec["name"] not in self.tool_aliases:
                names.append(json.dumps(spec, ensure_ascii=False))
        return ", ".join(names) or "None"



    # ----- Prompt -----
    def _load_prompt(self, prompt_file: Optional[str]) -> str:
        """加载 Prompt 模板；若未提供则使用默认模板。"""
        if prompt_file:
            with open(prompt_file, "r", encoding="utf-8") as f:
                return f.read()
        # 默认模板：可根据需要扩展
        return (
            "You are {agent_name}, a ReCall agent.\n"
            "Task: {task}\n"
            "Tools: {tools}\n"
            "Available agents: {available_agents}\n"
            "Remaining iterations in this round: {remaining_iterations}/{max_iterations}\n"
            "Recent task memory:\n{task_memory}\n"
            "Recent tool results:\n{tool_results}\n"
            "Recent conversation:\n{conversation_history}\n"
        )

    def set_available_agents(self, agents: List[str]):
        """设置可调用的其他 agent 列表（不包含自身）。"""
        self.available_agents = [a for a in agents if a != self.name]

    def _trim_conv_history(self):
        if len(self.conversation_history) > self.max_conv_history:
            self.conversation_history = self.conversation_history[-self.max_conv_history:]

    def _build_prompt(self) -> str:
        """用当前上下文构造用户侧 Prompt。"""
        remaining = self.max_iterations - self.current_iteration

        task_memory_str = "\n".join(
            [f"[Step {i+1}] {mem}" for i, mem in enumerate(self.task_memory[-10:])]
        ) or "No previous actions"

        tool_results_str = "\n".join(
            [f"[Tool {i+1}] {tr.get('tool')} -> {tr.get('result')}" for i, tr in enumerate(self.tool_results[-5:])]
        ) or "No tool results"

        # 将 dict/list 内容 JSON 化，方便“拼在上面”可读
        conv_lines = []
        for msg in self.conversation_history[-10:]:
            sender = msg.get("sender", "Unknown")
            content = msg.get("message", "")
            if isinstance(content, (dict, list)):
                try:
                    content = json.dumps(content, ensure_ascii=False)
                except Exception:
                    content = str(content)
            conv_lines.append(f"[{sender}] {content}")
        conv_history_str = "\n".join(conv_lines) or "No conversation history"

        return self.prompt_template.format(
            agent_name=self.name,
            chair_name=self.bus.role_name('chair') or self.chair_agent_name,
            task=self.current_task or "No task assigned",
            tools=self._tool_prompt(),
            available_agents=", ".join(self.available_agents) if self.show_peers and self.available_agents else "None",
            remaining_iterations=remaining,
            max_iterations=self.max_iterations,
            task_memory=task_memory_str,
            tool_results=tool_results_str,
            conversation_history=conv_history_str,
        )

    # ----- 工具执行 -----
    async def execute_tool(self, tool_name: str, parameters: Dict[str, Any]) -> Any:
        """执行工具并存储结果，同时写入 conversation_history（observation）。"""
        result_pack: Dict[str, Any]
        if tool_name not in self.tools and self.tool_registry.get_tool(tool_name) is None:
            result_pack = {"error": f"Tool '{tool_name}' not found"}
            self.tool_results.append({"tool": tool_name, "parameters": parameters, "result": result_pack})
            # 记录 observation
            self.conversation_history.append({
                "sender": self.name,
                "message": {"type": "observation", "tool": tool_name, "parameters": parameters, "result": result_pack}
            })
            self._trim_conv_history()
            return result_pack

        tool = self.tools.get(tool_name)
        try:
            if tool is None:
                out = await asyncio.to_thread(self.tool_registry.execute_tool, tool_name, parameters)
            elif asyncio.iscoroutinefunction(tool):
                out = await tool(**parameters)
            else:
                out = tool(**parameters)
            result_pack = out
        except Exception as e:
            result_pack = {"error": str(e), "tool": tool_name}

        # 记录到本轮工具结果
        self.tool_results.append({"tool": tool_name, "parameters": parameters, "result": result_pack})
        # 同步写入全局对话历史（observation）
        self.conversation_history.append({
            "sender": self.name,
            "message": {"type": "observation", "tool": tool_name, "parameters": parameters, "result": result_pack}
        })
        self._trim_conv_history()
        return result_pack

    # ----- 达到最大迭代：报告给 ChairAgent -----
    def _build_report_payload(self) -> dict:
        """构建报告负载（将作为 message 字段的 JSON 序列化字符串）。"""
        return {
            "status": "max_iterations_reached",
            "agent": self.name,
            "iterations_used": self.current_iteration,
            "task": self.current_task,
            "reasoning_trail": self.task_memory,   # 本轮所有 reasoning
            "tool_results": self.tool_results,     # 本轮所有工具结果
            "decision_log": self.decision_log,     # 本轮所有 LLM 决策（原始 JSON）
        }

    def _report_to_chair(self) -> Dict[str, Any]:
        """以一次 call 的形式返回报告到 ChairAgent。"""
        payload = self._build_report_payload()
        receiver = self.bus.role_name('chair') or self.chair_agent_name
        # 若本轮消息来自某个 chair，就回给它（更稳健）
        if self.sender and "chair" in str(self.sender).lower():
            receiver = self.sender

        return {
            "receiver": receiver,
            "communication_type": "report",
            "message": json.dumps(payload, ensure_ascii=False),  # message 传字符串
            "sender": self.name,
        }

    # ----- 推理与行动主循环 -----
    async def reason_and_act(self) -> Dict[str, Any]:
        """
        每次调用视为“本轮”的一步：
        - 若达到或超过最大迭代数：返回一次 call 报告给 ChairAgent（携带 decision_log 等）
        - 否则自增，并按 LLM 决策执行 act/call/complete
        - **每一步**：将 LLM 输出 JSON 决策原样记录（decision_log & conversation_history）
        """
        if self.current_iteration >= self.max_iterations:
            return self._report_to_chair()

        # 进入新的一步
        self.current_iteration += 1

        user_prompt = self._build_prompt()
        sys_prompt = (
            "You must always respond with valid JSON only (no extra text).\n"
            "Use one of the formats:\n"
            'Act: {"reasoning":"...", "action":"act", "tool":"tool_name", "parameters":{...}}\n'
            'Call: {"reasoning":"...", "action":"call", "receiver":"agent_name", "communication_type":"...", "message":"..."}\n'
        )

        for attempt in range(3):
            response = await asyncio.to_thread(query_llm_gemini, sys_prompt, user_prompt)
            decision = _normalize_decision(_robust_parse_llm_output(response))
            action = decision.get("action")
            tool_name = decision.get("tool")
            if (action == "act" and isinstance(tool_name, str)
                    and (tool_name in self.tools or self.tool_registry.get_tool(tool_name) is not None)
                    or action == "call" and decision.get("receiver") in self.available_agents
                    or action == "complete"):
                break
            user_prompt = self._build_prompt() + "\nReturn a valid action, using a listed tool or recipient."
        else:
            raise ValueError(f"{self.name} received three invalid decisions")

        # === 记录 ===
        # 1) 本轮 reasoning 轨迹
        self.task_memory.append(decision.get("reasoning", ""))
        # 2) 本轮决策日志（原始 JSON）
        self.decision_log.append(decision)
        # 3) 拼到全局历史（可视化更友好）
        self.conversation_history.append({
            "sender": self.name,
            "message": {"type": "decision", "json": decision}
        })
        self._trim_conv_history()

        # === 执行动作 ===
        action = decision.get("action", "")

        if action == "act":
            tool_name = decision.get("tool")
            parameters = decision.get("parameters", {}) or {}
            if not tool_name:
                # 没给工具名也算一步，继续
                self.task_memory.append("[Warn] action=act but no tool specified")
                return await self.reason_and_act()

            _ = await self.execute_tool(tool_name, parameters)
            # act 之后继续下一轮
            return await self.reason_and_act()

        if action == "call":
            # 每次 call 都把本轮轨迹/工具结果/决策日志打包回上游（Chair 可据此复核）
            payload = {
                "ask": decision.get("message", ""),
                "context": {
                    "decision_log": self.decision_log,         # 全量或可切片 [-8:]
                    "reasoning_trail": self.task_memory,
                    "tool_results": self.tool_results
                }
            }
            return {
                "receiver": decision.get("receiver"),
                "communication_type": decision.get("communication_type", "discussion"),
                "message": json.dumps(payload, ensure_ascii=False),
                "sender": self.name,
            }

        if action == "complete":
            # 任务完成：返回完成消息，并附带本轮轨迹与决策日志
            return {
                "action": "complete",
                "result": decision.get("result", "Task completed"),
                "agent": self.name,
                "iterations_used": self.current_iteration,
                "context": {
                    "decision_log": self.decision_log,
                    "reasoning_trail": self.task_memory,
                    "tool_results": self.tool_results
                }
            }

        # 未识别的 action：继续下一轮
        self.task_memory.append(f"[Warn] Unrecognized action: {action}")
        return await self.reason_and_act()

    # ----- 消息入口 -----
    async def receive_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """
        收到任意一条消息时，重置“本轮”状态（符合需求）：
        - 重置迭代计数 self.current_iteration = 0
        - 清空本轮的 task_memory / tool_results / decision_log
        - 对话历史默认追加（如不需要可改为只保留最近 N 条）
        """
        sender = message.get("sender", "Unknown")
        content = message.get("content", message)

        # 记录历史（长期）
        self.conversation_history.append({"sender": sender, "message": content})
        self._trim_conv_history()

        # 更新任务/来源
        self.sender = sender
        if isinstance(content, dict) and "task" in content:
            self.current_task = content["task"]

        # 每条消息 -> 重置本轮状态
        self.current_iteration = 0
        self.task_memory = []
        self.tool_results = []
        self.decision_log = []

        # 允许外部传入 chair_agent_name 覆盖
        if isinstance(content, dict) and "chair_agent_name" in content:
            self.chair_agent_name = content["chair_agent_name"]

        # 开始本轮推理与行动
        return await self.reason_and_act()

    async def process(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """别名：处理入站消息。"""
        return await self.receive_message(message)

    # ----- 其他辅助 -----
    def reset(self):
        """全局重置（用于开始全新会话）。"""
        self.current_iteration = 0
        self.task_memory = []
        self.tool_results = []
        self.decision_log = []
        self.conversation_history = []
        self.current_task = None
        self.sender = None

    def get_state(self) -> Dict[str, Any]:
        """查看当前状态（调试用）。"""
        return {
            "name": self.name,
            "current_task": self.current_task,
            "current_iteration": self.current_iteration,
            "max_iterations": self.max_iterations,
            "task_memory_size": len(self.task_memory),
            "tool_results_size": len(self.tool_results),
            "decision_log_size": len(self.decision_log),
            "conversation_history_size": len(self.conversation_history),
            "chair_agent_name": self.chair_agent_name,
        }
