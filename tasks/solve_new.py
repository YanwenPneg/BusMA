#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse
import time
import io
import contextlib
import traceback
import asyncio
from typing import List, Dict, Any, Optional
from collections import defaultdict

# ==== 路径设置（保持和你原来一致，可按需调整）====
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

# ==== 直接复用你封装好的系统 ====
from ReCall.main_new import setup_system, _extract_answer_from_final  # ← 用你的 main.py
from ReCall.bus import Bus  # 仅做类型注释/历史提取时用

class MultiAgentSolver:
    def __init__(
        self,
        task: str,
        data_file: str,
        task_description: str = "",
        output_types: str = "final,direct",
        index: Optional[int] = None,
        verbose: bool = True,
        max_steps: int = 10,
        max_time: int = 600,
        output_json_dir: str = "results",
        log_dir: str = "logs",
        debug_mode: bool = False,
        original_tools: bool = False,
    ):
        self.task = task
        self.data_file = data_file
        self.task_description = task_description
        self.index = index
        self.verbose = verbose
        self.max_steps = max_steps
        self.max_time = max_time
        self.output_json_dir = output_json_dir
        self.log_dir = log_dir
        self.debug_mode = debug_mode
        self.original_tools = original_tools

        self.output_types = output_types.lower().split(',')
        assert all(output_type in ["final", "direct"] for output_type in self.output_types), \
            "Invalid output type. Supported types are 'final', 'direct'."

        self.benchmark_data = self.load_benchmark_data()
        self.current_chair_agent = None  # 用于 responses→memory

    # -------------------- 数据加载（保持不变） --------------------
    def load_benchmark_data(self) -> List[Dict[str, Any]]:
        if self.task_description:
            print(f"Task description: {self.task_description}")
            self.task_description = f"Task description: {self.task_description}\n"

        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"加载数据文件失败: {e}")
            print(f"尝试的路径: {os.path.abspath(self.data_file)}")
            raise

        for problem in data:
            problem['query'] = problem.get('query', problem.get('question', ''))
            if self.task_description:
                problem['query'] = self.task_description + problem['query']
            if 'image' in problem and problem['image'] not in [None, ""]:
                problem['image'] = os.path.abspath(os.path.join(os.path.dirname(self.data_file), problem['image']))
                if not os.path.exists(problem['image']):
                    print(f"警告: 图像文件 {problem['image']} 不存在")
        return data

    def solve(self):
        total = len(self.benchmark_data)
        print(f"数据集包含 {total} 个问题")
        if self.index is not None:
            if not 0 <= self.index < total:
                print(f"错误: 无效的问题索引 {self.index}。有效范围是 0 到 {total-1}")
            else:
                self.solve_single_problem(self.index)
            return

        print(f"处理全部 {total} 个问题")
        for i in range(total):
            self.solve_single_problem(i)

    # -------------------- 与旧 memory 兼容（保持不变） --------------------
    def convert_responses_to_memory(self, responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        memory = {}
        for i, response in enumerate(responses):
            key = f"Action Step {i+1}"
            agent = response.get("agent", "Unknown")
            message = response.get("message", "")
            sub_task = response.get("sub_task", "")
            if agent == "ChairAgent":
                tool_name = agent
                sub_goal = message
                command = f"execution = thinking(prompt=\"{sub_goal}\")"
            else:
                tool_name = agent
                sub_goal = sub_task if sub_task else (message[:100] + "..." if isinstance(message, str) and len(message) > 100 else message)
                command = f"execution = tool.execute(prompt=\"{sub_goal}\")"
            memory[key] = {
                "tool_name": tool_name,
                "sub_goal": sub_goal,
                "command": command,
                "result": [message] if isinstance(message, str) else message
            }
        return memory

    # -------------------- 历史与统计（新增，但不影响外部接口） --------------------
    @staticmethod
    def _serialize_history(bus: Bus) -> List[Dict[str, Any]]:
        """将 bus.get_history() 转成可序列化的精简列表（不截断）。"""
        try:
            hist = bus.get_history()
        except Exception:
            return []

        def to_text(x):
            if x is None:
                return ""
            if isinstance(x, (dict, list)):
                try:
                    return json.dumps(x, ensure_ascii=False)
                except Exception:
                    return str(x)
            return str(x)

        out = []
        for item in hist or []:
            msg = item.get("message")
            content = msg.get("content", msg) if isinstance(msg, dict) else msg
            comm_type = None
            if isinstance(msg, dict):
                comm_type = msg.get("communication_type")
                if comm_type is None and isinstance(content, dict):
                    comm_type = content.get("communication_type")

            if isinstance(content, dict):
                text_val = content.get("message")
                if text_val is None:
                    text_val = content.get("final_answer") or content.get("result") or content
            else:
                text_val = content

            out.append({
                "ts": item.get("ts"),
                "sender": item.get("sender"),
                "receiver": item.get("receiver"),
                "communication_type": comm_type,
                "text": to_text(text_val)
            })
        return out

    @staticmethod
    def _summarize_stats(bus: Bus) -> Dict[str, Any]:
        """统计每个 agent 激活次数 & 每种沟通类型出现次数（从历史归纳）。"""
        try:
            hist = bus.get_history()
        except Exception:
            hist = []
        agent_counts = defaultdict(int)
        comm_counts = defaultdict(int)
        for item in hist or []:
            sender = item.get("sender")
            if sender:
                agent_counts[sender] += 1
            msg = item.get("message", {})
            content = msg.get("content", msg) if isinstance(msg, dict) else {}
            ctype = None
            if isinstance(msg, dict):
                ctype = msg.get("communication_type") or (content.get("communication_type") if isinstance(content, dict) else None)
            if ctype:
                comm_counts[ctype] += 1
        return {
            "agent_activation_counts": dict(agent_counts),
            "communication_type_counts": dict(comm_counts),
        }

    # -------------------- 单题运行 --------------------
    def solve_single_problem(self, index: int):
        json_dir = os.path.abspath(self.output_json_dir)
        os.makedirs(json_dir, exist_ok=True)
        output_file = os.path.join(json_dir, f"output_{index}.json")

        problem = self.benchmark_data[index]
        question = problem.get("query", "")
        image_path = problem.get("image", None)
        pid = problem.get("pid", f"problem_{index}")
        answer = problem.get("answer", None)

        if self.verbose:
            print("\n" + "#" * 100)
            print(f"## Problem {index}:")
            print(f"Question:\n{question}")
            print(f"Image: {image_path}")
            print("#" * 100)

        json_data = {
            "pid": pid,
            "query": question,
            "image": image_path,
            "answer": answer,
        }
        if 'metadata' in problem:
            json_data['metadata'] = problem['metadata']

        start_time = time.time()

        task_log_dir = os.path.join(self.log_dir, f"task_{index}")
        os.makedirs(task_log_dir, exist_ok=True)

        # 捕获任务期间所有 print 输出
        log_buffer = io.StringIO()
        with contextlib.redirect_stdout(log_buffer):
            result, bus_ref = self.run_with_timeout(
                question=question,
                image_path=image_path,
                log_dir=task_log_dir,
                max_time=self.max_time
            )
        system_output = log_buffer.getvalue()

        # responses → memory
        if self.current_chair_agent is not None and hasattr(self.current_chair_agent, 'responses'):
            memory_actions = self.convert_responses_to_memory(self.current_chair_agent.responses)
        else:
            memory_actions = {}

        execution_time = round(time.time() - start_time, 2)
        step_count = len(memory_actions) if isinstance(memory_actions, dict) else 0

        # 保存交流历史与统计
        hist_list = self._serialize_history(bus_ref) if bus_ref else []
        stats_dict = self._summarize_stats(bus_ref) if bus_ref else {"agent_activation_counts": {}, "communication_type_counts": {}}

        history_path = os.path.join(task_log_dir, "history.jsonl")
        stats_path = os.path.join(task_log_dir, "stats.json")

        try:
            with open(history_path, "w", encoding="utf-8") as hf:
                for row in hist_list:
                    hf.write(json.dumps(row, ensure_ascii=False) + "\n")
            with open(stats_path, "w", encoding="utf-8") as sf:
                json.dump(stats_dict, sf, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[warn] 保存历史/统计失败: {e}")

        # 汇总到结果 JSON（不影响原有字段）
        json_data.update({
            "memory": memory_actions,
            "step_count": step_count,
            "execution_time": execution_time,
            "system_output": system_output,
            "history_file": history_path,
            "stats_file": stats_path,
            "agent_activation_counts": stats_dict.get("agent_activation_counts", {}),
            "communication_type_counts": stats_dict.get("communication_type_counts", {}),
        })

        # 输出模式（保持不变）
        if 'direct' in self.output_types:
            if isinstance(result, dict) and "final_answer" in result:
                json_data["direct_output"] = result["final_answer"]
            else:
                json_data["direct_output"] = str(result)
            if self.verbose:
                print("\n## Direct Output:")
                print("#" * 50)
                print(json_data.get("direct_output", ""))
                print("#" * 50)
        if 'final' in self.output_types and isinstance(result, dict) and "final_answer" in result:
            final_output = result["final_answer"]
            if "direct_output" not in json_data or json_data["direct_output"] != final_output:
                json_data["final_output"] = final_output
                if self.verbose:
                    print("\n## Final Output:")
                    print("#" * 50)
                    print(final_output)
                    print("#" * 50)

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=4, ensure_ascii=False)
            print(f"\n==> Output saved to: {output_file}")
        except Exception as e:
            print(f"保存输出文件时出错: {e}")

        print(f"\n## Execution Statistics for Problem {index}:")
        print(f"==> Total steps executed: {step_count}")
        print(f"==> Total execution time: {execution_time} seconds")
        print(f"==> Agent activations: {stats_dict.get('agent_activation_counts', {})}")
        print(f"==> Communication types: {stats_dict.get('communication_type_counts', {})}")

    # -------------------- 用“新的 main 系统”运行一题 --------------------
    def run_with_timeout(self, question: str, image_path: Optional[str] = None,
                         log_dir: str = "logs", max_time: int = 60):
        self.current_chair_agent = None

        async def _run():
            bus = await setup_system(verbose=self.verbose, max_steps=10 if self.original_tools else self.max_steps, original_tools=self.original_tools)
            self.current_chair_agent = bus.agents["ChairAgent"]
            try:
                message = {"new_task": True, "task": question}
                if image_path:
                    message["image_path"] = image_path
                final = await asyncio.wait_for(
                    bus.send_message("User", "ChairAgent", message), timeout=max_time
                )
                return {"final_answer": _extract_answer_from_final(final)}, bus
            finally:
                await bus.stop()

        try:
            result, bus_ref = asyncio.run(_run())
        except asyncio.TimeoutError:
            result, bus_ref = {"final_answer": "Task timed out", "timeout": True, "error": True}, None
        except Exception as e:
            error_msg = f"执行过程中发生错误: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            result, bus_ref = {"final_answer": error_msg, "error": True}, None

        if isinstance(result, dict):
            result["log_file"] = log_dir
        else:
            result = {"final_answer": str(result), "log_file": log_dir}
        return result, bus_ref


def parse_arguments():
    parser = argparse.ArgumentParser(description="批量运行多智能体系统处理数据集。")
    parser.add_argument("--task", default="default_task", help="任务标识符。")
    parser.add_argument("--data_file", default="data/data.json", help="数据文件路径。")
    parser.add_argument("--task_description", default="", help="任务描述。")
    parser.add_argument("--output_types", default="final,direct", help="逗号分隔的输出类型 (final,direct)。")
    parser.add_argument("--index", type=int, default=None, help="指定处理单个问题的索引（默认全部处理）。")
    parser.add_argument("--output_json_dir", default="results", help="输出 JSON 文件目录。")
    parser.add_argument("--log_dir", default="logs", help="日志文件目录。")
    parser.add_argument("--max_steps", type=int, default=10, help="最大执行步骤数。")
    parser.add_argument("--max_time", type=int, default=60, help="最大允许执行时间（秒）。")
    parser.add_argument("--verbose", action="store_true", default=True, help="启用详细输出。")
    parser.add_argument("--debug", action="store_true", help="启用调试模式。")
    parser.add_argument("--original-tools", action="store_true", help="Use the historical worker prompt context.")
    return parser.parse_args()


def main():
    from dotenv import load_dotenv
    load_dotenv()
    args = parse_arguments()
    print("批量运行多智能体系统，参数如下:")
    print(f"任务: {args.task}")
    print(f"数据文件: {os.path.abspath(args.data_file)}")
    print(f"输出目录: {os.path.abspath(args.output_json_dir)}")
    print(f"日志目录: {os.path.abspath(args.log_dir)}")

    os.makedirs(args.output_json_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    solver = MultiAgentSolver(
        task=args.task,
        data_file=args.data_file,
        task_description=args.task_description,
        output_types=args.output_types,
        index=args.index,
        verbose=args.verbose,
        max_steps=args.max_steps,
        max_time=args.max_time,
        output_json_dir=args.output_json_dir,
        log_dir=args.log_dir,
        original_tools=args.original_tools,
        debug_mode=args.debug
    )
    solver.solve()


if __name__ == "__main__":
    main()
