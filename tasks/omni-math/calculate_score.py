import concurrent.futures
import os
import json
import argparse
import tqdm

from pydantic import BaseModel
from tasks.scoring_engine import ScoringEngine
import re
from typing import Any
from pydantic import ValidationError

from tasks.utils import ResultAnalyzer

class AnswerVerification(BaseModel):
    analysis: str
    true_false: bool

class BinaryAnswerVerification(BaseModel):
    true_false: bool


class ResultScorer:
    def __init__(self, llm_engine=None):
        self.llm_engine = llm_engine or ScoringEngine()
        print(f"\nLocal OpenAI engine {self.llm_engine.model_string} initialized.\n")

    # --- 辅助：把各种返回统一成 AnswerVerification ---
    def _force_answer_verification(self, raw: Any) -> AnswerVerification:
        # 1) 已是目标模型
        if isinstance(raw, AnswerVerification):
            return raw

        # 2) Pydantic v2 对象或可 dump 的对象
        if hasattr(raw, "model_dump"):
            try:
                return AnswerVerification.model_validate(raw.model_dump())
            except ValidationError:
                pass

        # 3) dict
        if isinstance(raw, dict):
            try:
                return AnswerVerification.model_validate(raw)
            except ValidationError:
                pass

        # 4) 统一成字符串再解析
        text = raw if isinstance(raw, str) else str(raw)

        # 4a) 纯 JSON 解析
        try:
            data = json.loads(text)
            # 防止是 JSON Schema：要求必须包含 analysis/true_false
            if isinstance(data, dict) and "analysis" in data and "true_false" in data:
                return AnswerVerification.model_validate(data)
        except json.JSONDecodeError:
            pass

        # 4b) 文本里提取第一段 {...} 尝试 JSON
        if "{" in text and "}" in text:
            s, e = text.find("{"), text.rfind("}")
            if 0 <= s < e:
                try:
                    data = json.loads(text[s:e+1])
                    if isinstance(data, dict) and "analysis" in data and "true_false" in data:
                        return AnswerVerification.model_validate(data)
                except Exception:
                    pass

        # 4c) 解析你提示词里的“标签格式” (<analysis>: ... \n <true_false>: True/False)
        analysis = None
        true_str = None

        # 提取 analysis（到 true_false 行或文本末尾）
        m = re.search(r'(?:<analysis>|analysis)\s*:\s*(.*)', text, flags=re.IGNORECASE)
        if m:
            after = m.group(1)
            # 截断到 true_false 标签之前
            cut = re.split(r'(?:<true_false>|true_false)\s*:\s*', after, flags=re.IGNORECASE)
            analysis = cut[0].strip()
            if len(cut) > 1:
                # cut[1] 可能还包含后续内容，只取到行尾
                true_str = cut[1].strip().splitlines()[0].strip()

        if analysis is None:
            # 实在不行就把全文当作 analysis
            analysis = text.strip()

        # 解析 true_false
        tf = None
        if true_str is not None:
            low = true_str.lower()
            tf = (low in {"true", "t", "yes", "y", "1"})

        if tf is None:
            # 兜底：若没显式给出，就保守判 False
            tf = False

        return AnswerVerification(analysis=analysis, true_false=bool(tf))

    def answer_verification(self, response, correct_answer):
        # 更严格的提示，强制仅返回实例 JSON，而不是 schema
        query_prompt = f"""
        This is a math problem answer verification task. Compare the model's response against the correct answer.
        
        Model response: {response}
        Correct answer: {correct_answer}

        Evaluation rules:
        1. Extract the final answer from both responses, handling various mathematical formats:
        - Numerical values (e.g., "54", "3/4", "\\frac{1}{2}")
        - Mathematical expressions (e.g., "\\sqrt{3}", "2^n")
        - Set notation (e.g., "{1,2,3}", "(1,1,1,1)")
        - Inequalities (e.g., "x > 5")
        - Text answers (e.g., "True", "Yes")
        
        2. Consider answers equivalent if they represent the same mathematical value:
        - Different but equivalent fractions (e.g., "1/2" = "\\frac{1}{2}" = "0.5")
        - Different representations of sets/tuples with same elements
        - Equivalent mathematical expressions
        - LaTeX vs plain text notation
        - Different orderings of equivalent solutions
        
        3. Special cases:
        - For multiple solutions, all solutions must match (order independent)
        - For inequalities, both the relation and values must match
        - For text answers, compare semantic meaning
        - For parametric answers, variables and conditions must match
        
        4. Ignore differences in:
        - Spacing and formatting
        - LaTeX decorators (e.g., \\boxed, \\text)
        - Mathematical notation style when equivalent
        - Solution explanation or steps

        Response Format:
        <analysis>: First extract the mathematical answers, then explain the comparison
        <true_false>: Return "True" if answers are mathematically equivalent, otherwise "False"
"""

        # 某些引擎支持 response_format=Model，有些不支持。做兼容调用：
        try:
            raw = self.llm_engine(query_prompt, response_format=AnswerVerification)
        except TypeError:
            # 兼容没有 response_format 参数的实现
            raw = self.llm_engine(query_prompt)
        except Exception:
            # 任意异常都退回到无结构调用
            raw = self.llm_engine(query_prompt)

        ver = self._force_answer_verification(raw)
        return ver.analysis.strip(), bool(ver.true_false)


    def score_results(self, results, max_workers=10):
        correct = 0
        
        def process_single_result(pid_data):
            pid, question_data = pid_data
            response = question_data["response"]
            correct_answer = question_data["correct_answer"]
            analysis, true_false = self.answer_verification(response, correct_answer)
            return pid, analysis, true_false
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(process_single_result, (pid, data)) 
                      for pid, data in results.items()]
            
            for future in tqdm.tqdm(concurrent.futures.as_completed(futures), 
                                  total=len(futures), 
                                  desc="Scoring results"):
                pid, analysis, true_false = future.result()
                correct += 1 if true_false else 0
                results[pid].update({
                    "stepwise_analysis": analysis,
                    "true_false": true_false
                })
        
        return results, correct


def load_data(data_file, result_dir, response_type):
    # Load the benchmark data
    with open(data_file, 'r', encoding='utf-8') as f:
        # convert the benchmark data to a dictionary
        benchmark_data = {data["pid"]: data for data in json.load(f)}
    
    # Load the results
    results = {}
    for file in os.listdir(result_dir):
        if file.endswith(".json") and "output_" in file:
            with open(os.path.join(result_dir, file), 'r', encoding='utf-8') as f:
                result = json.load(f)
            
            # Get the index of the result
            index = file.replace(".json", "").replace("output_", "") # "0", "1", "2", ...
            pid = str(int(index)) # NOTE adjust the index to match the pid
            assert result["pid"] == benchmark_data[pid]["pid"]

            # Save the results
            results[pid] = benchmark_data[pid]
            assert response_type in result
            results[pid]["response"] = result[response_type]
            results[pid]["correct_answer"] = benchmark_data[pid]["answer"]

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Extract and score the results from the benchmark data")
    parser.add_argument("--data_file", type=str, default="data/test.json", help="The file containing the benchmark data")
    parser.add_argument("--result_dir", type=str, default=None, help="The directory containing the results")
    parser.add_argument("--output_file", type=str, default="final_results.json", help="The file to save the extracted results")
    parser.add_argument("--log_dir", type=str, default=None, help="The directory containing the logs")
    parser.add_argument("--response_type", type=str, default="direct_output", 
                        choices=["final_output", "direct_output", "base_response"],
                        help="The type of response to extract from the results")
    parser.add_argument("--max_workers", type=int, default=16, help="The maximum number of workers to use")
    return parser.parse_args()

if __name__ == "__main__":

    args = parse_args()

    # Load and print the arguments
    print("#"*50)
    print(f"Arguments: {args}")
    for arg, value in args.__dict__.items():
        print(f"# {arg}: {value}")
    print("#"*50)

    scorer = ResultScorer()
    analyzer = ResultAnalyzer()

    # Load the results
    results = load_data(args.data_file, args.result_dir, args.response_type)

    # Score the results
    results, correct = scorer.score_results(results, max_workers=args.max_workers)

    # Calculate accuracy and wrong answers
    acc = round(correct / len(results) * 100, 2)
    print(f"\nAccuracy: {acc}% ({correct}/{len(results)})")

    # Save detailed results
    output_file = os.path.join(args.result_dir, args.output_file)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
        print(f"\nResults saved to {output_file}")

    # Calculate wrong answers
    wrong_pids = [pid for pid, data in results.items() if not data["true_false"]]
    wrong_pids = sorted(wrong_pids, key=lambda x: int(x))
    wrong_indices = [int(pid) for pid in wrong_pids]
    print(f"Wrong PIDs: {wrong_pids}")
    print(f"Wrong Indices: {wrong_indices}")

    scores = {
        "correct": correct,
        "total": len(results),
        "accuracy": acc,
        "wrong_pids": wrong_pids,
        "wrong_indices": wrong_indices
    }

    # Calculate additional statistics if log directory is provided
    log_dir = args.log_dir or args.result_dir.replace("results", "logs")
    if os.path.exists(log_dir):

        if args.response_type == "base_response":
            print("Base response is not supported for scoring.")
            print("Exited.\n")
            exit()

         # Calculate the average time and steps
        step_stats = analyzer.calculate_time_steps(log_dir)
        print(f"\nStep stats:")
        for key, value in step_stats.items():
            print(f"- {key}: \t{value}")

        # Calculate the usage of tools 
        tool_usage = analyzer.calculate_tool_usage(args.result_dir)
        print(f"\nTool usage:")
        for tool, ratio in tool_usage.items():
            print(f"- {tool}: \t{ratio}")

        # Update the scores 
        scores.update({
            "step_stats": step_stats,
            "tool_usage": tool_usage
        })
    

    # Save the scores
    score_file = os.path.join(args.result_dir, f"final_scores_{args.response_type}.json")
    with open(score_file, 'w', encoding='utf-8') as f:
        json.dump(scores, f, indent=4)
        print(f"Scores saved to {score_file}")
