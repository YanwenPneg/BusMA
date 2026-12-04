import concurrent.futures
import os
import json
import argparse
import tqdm

from pydantic import BaseModel


from tasks.scoring_engine import ScoringEngine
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

    def answer_verification(self, response, correct_answer):
        query_prompt = f"""
        This is a multi choice problem answer verification task. Compare the model's response against the correct answer.

        Model response: {response}
        Correct answer: {correct_answer}
        It suffices to include the correct option; supplementary information is allowed.
        Response Format:
        <analysis>: First extract the  answers, then explain the comparison
        <true_false>: Return "True" if answers are  equivalent, otherwise "False"
        """

        verification = self.llm_engine(query_prompt, response_format=AnswerVerification)

        analysis = verification.analysis.strip()
        true_false = verification.true_false

        return analysis, true_false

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
        benchmark_data_list = json.load(f)

    # Create a dictionary mapping from index to benchmark data
    benchmark_data = {data["pid"]: data for data in benchmark_data_list}

    # Load the results
    results = {}
    for file in os.listdir(result_dir):
        if file.endswith(".json") and "output_" in file:
            with open(os.path.join(result_dir, file), 'r', encoding='utf-8') as f:
                result = json.load(f)

            # Get the index of the result from the filename
            file_index = int(file.replace(".json", "").replace("output_", ""))

            # Map the file index to the position in the benchmark data list
            if file_index < len(benchmark_data_list):
                benchmark_item = benchmark_data_list[file_index]
                pid = str(benchmark_item["pid"])

                # Update the result with the correct pid if necessary
                if "pid" not in result or str(result["pid"]) != pid:
                    print(f"Updating PID for file {file}: Setting to {pid}")
                    result["pid"] = pid

                # Save the results
                results[pid] = benchmark_item.copy()  # Make a copy to avoid modifying the original
                assert response_type in result, f"Response type '{response_type}' not found in result file {file}"
                results[pid]["response"] = result[response_type]

                # 使用 answer 字段作为正确答案 (例如 "A", "B", "C", "D")
                results[pid]["correct_answer"] = benchmark_item["answer"]
            else:
                print(f"Warning: File index {file_index} is out of bounds for benchmark data length {len(benchmark_data_list)}. Skipping file {file}.")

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
