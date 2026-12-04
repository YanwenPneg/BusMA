import concurrent.futures
import os
import json
import argparse
import tqdm

from pydantic import BaseModel


from tasks.utils import ResultAnalyzer

class ResultScorer:
    def __init__(self, llm_engine=None):
        self.llm_engine = llm_engine

    @staticmethod
    def normalize_answer(answer):
        # Mapping for multiple representations to a standard form
        answer_mapping = {
            'a': 'a', 'b': 'b', 'c': 'c', 'd': 'd', 'e': 'e', 'f': 'f',
            '1': 'a', '2': 'b', '3': 'c', '4': 'd', '5': 'e', '6': 'f',
            'a.': 'a', 'b.': 'b', 'c.': 'c', 'd.': 'd', 'e.': 'e', 'f.': 'f',
            '(a)': 'a', '(b)': 'b', '(c)': 'c', '(d)': 'd', '(e)': 'e', '(f)': 'f',
            '"a"': 'a', '"b"': 'b', '"c"': 'c', '"d"': 'd', '"e"': 'e', '"f"': 'f',
            "'a'": 'a', "'b'": 'b', "'c'": 'c', "'d'": 'd', "'e'": 'e', "'f'": 'f',
            'A': 'a', 'B': 'b', 'C': 'c', 'D': 'd', 'E': 'e', 'F': 'f',
            'A.': 'a', 'B.': 'b', 'C.': 'c', 'D.': 'd', 'E.': 'e', 'F.': 'f'
        }

        # Clean and normalize the answer

        normalized = answer.strip().lower()  # Trim and convert to lowercase
        normalized = normalized.strip('.()\'"')  # Remove surrounding punctuation or quotes
        return answer_mapping.get(normalized, normalized)  # Map to standard form or return as is

    @staticmethod
    def eval_string_based(response_text):
        import re

        # 依次尝试多种常见格式，命中即返回
        patterns = [
            # ① "Answer: D" 或 "Answer：D"（支持中英文冒号）
            r"(?i)\bAnswer\s*[：:]\s*([A-F])\b",

            # ② "Final Answer: D" 等
            r"(?i)\bFinal\s*Answer\s*[：:]\s*([A-F])\b",

            # ③ "答案：D"（中文习惯）
            r"答案\s*[：:]\s*([A-F])\b",

            # ④ LaTeX \boxed{D}，允许内层出现 \textbf 等样式命令或空白
            r"\\boxed\s*\{\s*(?:\\[a-zA-Z]+\s*\{\s*)*([A-Fa-f1-6])(?:\s*\})*\s*\}",

            # ⑤ 有时外面还会被 $...$ / \( ... \) 包起来，上一条其实也能命中；
            #    这里再加一条更宽松的兜底（不建议过宽，避免误匹配）。
            r"\$\s*\\boxed\s*\{\s*(?:\\[a-zA-Z]+\s*\{\s*)*([A-Fa-f1-6])(?:\s*\})*\s*\}\s*\$",
        ]

        for p in patterns:
            m = re.search(p, response_text)
            if m:
                return m.group(1)

        # 没匹配到就返回 None，走后续兜底逻辑
        return None


    def answer_verification(self, response, correct_answer):
        prediction_updated = self.eval_string_based(response)

        if prediction_updated == None:
            prediction_updated = response

        normalized_pred = self.normalize_answer(prediction_updated)
        normalized_gt = self.normalize_answer(correct_answer)
        try:
            is_correct = normalized_pred == normalized_gt or normalized_pred.startswith(normalized_gt)
            return prediction_updated, is_correct
        except:
            print(f"Error: {response}")
            return None, False


    def score_results(self, results, max_workers=10):
        correct = 0

        def process_single_result(pid_data):
            pid, question_data = pid_data
            query = question_data["question"]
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
    # 读取 benchmark 数据，并以字符串形式存储 pid 键
    with open(data_file, 'r', encoding='utf-8') as f:
        benchmark_data = {str(data["pid"]): data for data in json.load(f)}

    results = {}
    for file in os.listdir(result_dir):
        if file.endswith(".json") and "output_" in file:
            with open(os.path.join(result_dir, file), 'r', encoding='utf-8') as f:
                result = json.load(f)

            pid = str(result["pid"])  # 直接使用 result 里的 pid
            if pid not in benchmark_data:
                print(f"⚠️ Warning: {file} 中 pid={pid} 在 benchmark_data 中找不到，跳过")
                continue

            # 填充结果
            if response_type not in result:
                print(f"⚠️ Warning: {file} 中没有 {response_type} 字段，跳过")
                continue
            results[pid] = benchmark_data[pid]
            results[pid]["response"] = result[response_type]
            results[pid]["correct_answer"] = benchmark_data[pid]["answer"]

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Extract and score the results from the benchmark data")
    parser.add_argument("--data_file", type=str, default="data/val.json", help="The file containing the benchmark data")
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
    with open(args.data_file, encoding="utf-8") as source:
        row_indices = {str(row["pid"]): i for i, row in enumerate(json.load(source))}
    wrong_indices = [row_indices[str(pid)] for pid in wrong_pids]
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
