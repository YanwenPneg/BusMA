import asyncio
import json
from typing import Optional

from busma.bus import Bus
from busma.teams.benchmark.chair import ChairAgent
from busma.teams.benchmark.code import CodeAgent
from busma.teams.benchmark.web import WebAgent
from busma.teams.benchmark.vision import ImageQAAgent


async def setup_system(verbose: bool = True, max_steps: int = 10, original_tools: bool = False, names=None) -> Bus:
    """
    初始化 Bus 与各 Agent（ChairAgent + Code/Web/ImageQA）。
    """
    bus = Bus(verbose=verbose, original_tools=original_tools)

    # 注册各个 agent（名称要与 prompt/协议一致）
    names = names or {}
    chair = ChairAgent(name=names.get("chair", "ChairAgent"), max_steps=max_steps, debug_mode=False)
    code = CodeAgent(name=names.get("code", "CodeAgent"))
    web = WebAgent(name=names.get("web", "WebAgent"))
    img = ImageQAAgent(name=names.get("vision", "ImageQAAgent"))

    bus.register_agent(chair.name, chair)
    bus.register_agent(code.name, code)
    bus.register_agent(web.name, web)
    bus.register_agent(img.name, img)

    if original_tools:
        for worker in (code, web, img):
            worker.show_peers = False
    await bus.start()
    return bus


def extract_final_answer(final_resp) -> str:
    """
    从 Bus 的最终返回中提取 answer。
    约定：ChairAgent 最终会返回 {"receiver":"Submit", "final_answer":"{\"reasoning\":\"...\",\"answer\":\"...\"}"}
    """
    if not isinstance(final_resp, dict):
        return str(final_resp)

    # 优先 final_answer
    fa = final_resp.get("final_answer") or final_resp.get("result") or ""
    if isinstance(fa, dict):
        return fa.get("answer", "")

    if isinstance(fa, str):
        # 终稿器输出通常是 JSON 字符串：{"reasoning":"...","answer":"..."}
        try:
            j = json.loads(fa)
            return j.get("answer", "")
        except Exception:
            # 兜底：不是 JSON，则直接返回文本
            return fa

    # 再兜底：有时 answer 直接在顶层（不推荐，但做兼容）
    return final_resp.get("answer") or final_resp.get("final_answer") or ""


async def run_once(task: str, image_path: Optional[str] = None, verbose: bool = True) -> str:
    """
    核心封装：传入任务与可选图片路径，返回最终 answer（字符串）。
    """
    bus = await setup_system(verbose=verbose)

    init_msg = {"new_task": True, "task": task}
    if image_path:
        init_msg["image_path"] = image_path

    # 入口直接发给 ChairAgent（Bus 会自动路由，直到 Submit）
    try:
        final_resp = await bus.send_message(sender="User", receiver=bus.role_name("chair"), message=init_msg)
        if verbose:
            bus.print_task_stats()
    finally:
        await bus.stop()

    # 提取最终 answer
    answer = extract_final_answer(final_resp)
    return answer


def solve(task: str, image_path: Optional[str] = None, verbose: bool = True) -> str:
    """
    同步封装：外部直接调用 solve(...) 拿到字符串答案。
    """
    return asyncio.run(run_once(task, image_path=image_path, verbose=verbose))
