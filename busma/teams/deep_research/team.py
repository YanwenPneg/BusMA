"""Build and run the DeepResearch team."""
import os
import json
import asyncio
from typing import Any, Optional

from busma.bus import Bus
from busma.teams.deep_research.chair import ChairAgent
from busma.teams.deep_research.code import CodeAgent
from busma.teams.deep_research.files import FileAgent
from busma.teams.deep_research.browser import BrowserAgent

def _to_text(x: Any) -> str:
    if isinstance(x, (dict, list, tuple)):
        return json.dumps(x, ensure_ascii=False)
    if x is None:
        return ""
    return str(x)

def _extract_final(result: Any) -> str:
    if isinstance(result, dict):
        for k in ("final_answer", "answer", "result", "output"):
            if k in result and result[k] is not None:
                return _to_text(result[k])
        return _to_text(result)
    return _to_text(result)

def setup_agents(bus: Bus, debug_mode: bool = False, names=None) -> ChairAgent:
    names = names or {}
    chair_agent = ChairAgent(bus, debug_mode=debug_mode, name=names.get("chair", "ChairAgent"))
    CodeAgent(bus, debug_mode=debug_mode, name=names.get("code", "CodeAgent"))
    BrowserAgent(bus, name=names.get("browser", "BrowserAgent"))
    FileAgent(bus, name=names.get("file", "FileAgent"))
    return chair_agent

def run_multi_agent_system(question: str, image_path: Optional[str] = None, debug_mode: bool = False, original_tools: bool = False) -> str:
    if image_path and not os.path.exists(image_path):
        return f"错误: 找不到图像文件 '{image_path}'"

    async def _run() -> str:
        bus = Bus(verbose=debug_mode, original_tools=original_tools)
        await bus.start()
        try:
            chair_agent = setup_agents(bus, debug_mode=debug_mode)
            result = await chair_agent.run(question, image_path)
            return _extract_final(result)
        finally:
            await bus.stop()

    return asyncio.run(_run())
