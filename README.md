# BusMA

This repository contains the official source code for the paper [*BusMA: A Bus Communication Substrate for Multi-Agent Systems*](https://aclanthology.org/2026.aacl-long.31/).

BusMA is a Python framework for building multi-agent systems around a shared message bus. Agents can choose which teammate to contact at each step. The bus routes their requests and replies and keeps a shared history of the conversation. A team can combine BusMA's built-in Chair and workers with custom agents or agents from other frameworks.

[Installation](#installation) · [Build an agent](#quickstart) · [Connect an existing agent](#connect-an-existing-agent) · [Run the paper experiments](#paper-and-experiments) · [Repository guide](#repository-guide) · [Cite BusMA](#citation)

![The Chair and workers exchange addressed messages through the Bus, which registers agents, routes messages and maintains shared memory.](assets/busma-overview.png)

*Figure 2 from the [BusMA paper](https://aclanthology.org/2026.aacl-long.31.pdf#page=4).*

## Repository guide

Both paper experiments use the same message bus and tool registry. Each team has its own workers, prompts and decision loop.

| Where to look | What you can do there |
| --- | --- |
| [`busma/`](busma/) | Register agents, route messages, and implement your own agent with [BaseAgent](busma/agent.py). |
| [`busma/tools/`](busma/tools/) | Add the OctoTools search, Wikipedia and image QA tools to an agent. |
| [`busma/teams/benchmark/`](busma/teams/benchmark/) | Run or study the Table 3 Chair, Code, Web and ImageQA team. |
| [`busma/teams/deep_research/`](busma/teams/deep_research/) | Run or study the Table 4 Chair, Code, Browser and File team with smolagents. |
| [`tasks/`](tasks/README.md) | Find each benchmark's input, batch launcher, scorer and evaluation window. |
| [`examples/`](examples/) | Start with a runnable agent and its prompt. |
| [`compat/`](compat/) | Find the forwarding imports for previously documented paths, including `ReCall.main_new`. |

## Installation

Run the commands below from the BusMA checkout, in the directory containing `pyproject.toml`. The examples use Python 3.12.

**Create an environment.** For the paper experiments, the Conda environment includes FFmpeg for GAIA audio attachments. [Environment definition](environment.yml)

```bash
conda env create -f environment.yml
conda activate busma
```

<details>
<summary>Use Python's built-in venv on Linux, macOS or Windows</summary>

Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For GAIA audio attachments, install FFmpeg and make `ffmpeg` available on your PATH. [FFmpeg downloads](https://ffmpeg.org/download.html)

</details>

**Install BusMA in the active environment.** For both paper experiments, including DeepResearch and the scoring scripts, run:

```bash
python -m pip install -e ".[research,scoring]"
python -m pip check
```

For the framework quickstart alone, `python -m pip install -e .` is sufficient. The experiment examples below use Python commands on Windows, Linux and macOS. The optional batch launchers in the experiment guide use Bash and require GNU Parallel when `THREADS` exceeds one.

**Configure your model and Google Search.** Copy `.env.example` to `.env` with `cp .env.example .env` (`Copy-Item .env.example .env` in PowerShell). For the figure-reader quickstart, enter your model endpoint, API key and model ID. Choose a model that accepts images and returns JSON. For agents that use Google Search, also fill in both Google settings below. [Configuration template](.env.example) · [Google Custom Search API setup](https://developers.google.com/custom-search/v1/introduction)

BusMA automatically loads the nearest `.env` in your working directory or its parents when you import it. Variables already set in your environment take precedence.

```dotenv
OPENAI_BASE_URL=https://your-provider.example/v1
OPENAI_API_KEY=your-api-key
BUSMA_MODEL=your-model-id

# Google Search for the benchmark Web agent and the DeepResearch Browser agent
GOOGLE_API_KEY=your-google-custom-search-api-key
GOOGLE_CX=your-programmable-search-engine-id
```

## Quickstart

Build an agent that reads the BusMA architecture diagram. Give it a prompt and the OctoTools image QA tool, then ask it to identify the three components inside the Communication Bus.

**Define the agent and give it a task.** The example uses the included prompt file. Edit it to change how the agent reads a diagram. [Figure reader prompt](examples/figure_reader.txt)

```python
import asyncio

from busma import BaseAgent, Bus
from busma.tools.vision import Image_QA_Tool


class FigureReader(BaseAgent):
    def register_tools(self):
        self.tool_registry.register_tool(Image_QA_Tool())


async def main():
    bus = Bus(verbose=False)
    FigureReader(bus, agent_name="FigureReader", prompt_path="examples/figure_reader.txt")
    question = "Read assets/busma-overview.png. Which three components are inside the Communication Bus?"
    reply = await bus.send_message("User", "FigureReader", {"task": question})
    print(reply["result"])


asyncio.run(main())
```

**Run it.** The script sends the bundled figure to your model. Look for an `Image_QA_Tool` call and an answer identifying agent registration, message routing and shared memory management. Try a different diagram by changing the image path in the task. [Runnable example](examples/quickstart.py)

```bash
python examples/quickstart.py
```

## Paper and experiments

| Paper experiment | Agents | Evaluation |
| --- | --- | --- |
| Table 3 · 12 benchmarks | Benchmark Chair with Code, Web and ImageQA workers | 200 questions per benchmark, scored with the task-specific script |
| Table 4 · GAIA | DeepResearch Chair with Code, Browser and File workers, including smolagents adapters | 165 validation questions, scored overall and by difficulty |

> [!IMPORTANT]
> The original hosted versions of **DeepSeek-V3**, **Gemini 2.5 Flash** and **Gemini 2.0 Flash** used in the experiments have been retired. Set `BUSMA_MODEL` to an available model ID and report that version with your results. Changing the model can change the scores.

### Run and score one GPQA question

The checkout includes the inputs used for all 12 benchmarks in Table 3. Unpack the bundled GPQA file, run row 100 (the first question in the paper's evaluation window), then score the prediction. The GPQA judge needs structured JSON outputs. Set `BUSMA_SCORING_MODEL` in `.env` if you use a separate judge. [Bundled GPQA archive](tasks/gpqa/data/data.zip) · [All benchmark inputs and launchers](tasks/README.md)

```bash
python -m tasks.prepare_data gpqa
python -m tasks.run_benchmark --task gpqa --data_file tasks/gpqa/data/data.json --index 100 --original-tools --output_types direct --max_time 300 --output_json_dir results/gpqa-one --log_dir logs/gpqa-one
python tasks/gpqa/calculate_score.py --data_file tasks/gpqa/data/data.json --result_dir results/gpqa-one --response_type direct_output
```

Open `results/gpqa-one/output_100.json` for the answer and `results/gpqa-one/final_scores_direct_output.json` for the score. A fresh run on this one question has `total` equal to 1. The batch launcher runs all 200 questions in the paper's GPQA sample.

```bash
THREADS=1 RUN_LABEL=gpqa-200 bash tasks/gpqa/gemini.sh
```

### Run DeepResearch and score GAIA

Try the DeepResearch team on one question using the bundled figure. This calls your model and prints the answer.

```bash
python -m busma.teams.deep_research "Which four communication intents appear in the figure?" --image-path assets/busma-overview.png --original-tools
```

For the full validation run, point `--data-dir` at your GAIA snapshot. It should contain `2023/validation/` with the metadata and referenced attachments. To obtain a copy, accept the authors' access conditions on Hugging Face. Set `GOOGLE_API_KEY` and `GOOGLE_CX` for Google Custom Search. The scorer reports accuracy overall and by difficulty. [Official GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA) · [GAIA setup and scoring](tasks/README.md#table-4--gaia-validation)

```bash
python -m tasks.run_gaia --data-dir data/gaia --set-to-run validation --concurrency 1 --original-tools --run-name gaia-validation
python -m tasks.score_gaia output/validation/gaia-validation.jsonl
```

A complete validation file has 165 task IDs. Reuse the run name to resume. Choose a new name when switching models. The experiment guide links all 12 benchmark launchers and scorers and documents the sample windows and the historical solver versions. [Full experiment guide](tasks/README.md)

## Connect an existing agent

To give the figure reader a reviewer, register your existing agent on the same bus. For a smolagents agent with a `run(question)` method, pass the method directly. Add these lines inside `main()` after the figure reader has answered. Here `reviewer` is your configured smolagents agent.

```python
bus.register_callable("Reviewer", reviewer.run)
review = await bus.request_peer("FigureReader", "Reviewer", {"sub_task": f"Check this answer: {reply['result']}"})
print(review["result"])
```

For an AutoGen AgentChat agent, adapt its keyword-only `task` argument and extract the final message. Register the adapter under the same name to use the peer call above. [AutoGen AgentChat API](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/tutorial/agents.html)

```python
async def review_answer(question):
    result = await reviewer.run(task=question)
    return result.messages[-1].content


bus.register_callable("Reviewer", review_answer)
```

Use `bus.get_agent_list()` to discover peers and `bus.get_history()` to inspect both sides of the exchange. If your agent needs the sender or task ID, register an object with an `async receive_message(envelope)` method using `bus.register_agent(name, agent)`.

## Use the built-in team

The Chair coordinates workers for code execution, web search and image questions. With the same `.env` configuration, you can give the whole team a task.

```python
from busma.teams.benchmark import solve

print(solve("What is the median of 4, 8 and 15?", verbose=False))
```

Pass `image_path="chart.png"` to `solve` to ask about a local image. For Google Custom Search, also set `GOOGLE_API_KEY` and `GOOGLE_CX`. If your endpoint rejects the `reasoning_effort` parameter, set `BUSMA_REASONING_EFFORT=omit`.

## Tools

In your agent's `register_tools()`, register each OctoTools instance with `self.tool_registry.register_tool(tool)`. Use `{{TOOLS}}` in its prompt to include the registered names, descriptions and parameters. BusMA also fills in `$agent_name`, `$peers` and `$chair` with the names registered on that bus. [Web and vision tools](busma/tools/) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Acknowledgments

We thank the **OctoTools** authors for releasing their tool interface, benchmark inputs and scoring scripts. BusMA's search and image QA tools use the OctoTools interface, and the Table 3 experiments adapt its task evaluators. [OctoTools project](https://octotools.github.io/) · [Source code](https://github.com/octotools/octotools) · [Paper](https://arxiv.org/abs/2502.11271) · [Third-party notices and licenses](THIRD_PARTY_NOTICES.md)

## License

BusMA's original code is licensed under Apache 2.0. The benchmark data, paper figure and third-party components retain their respective terms. [Apache License 2.0](LICENSE) · [Dataset credits and third-party licenses](THIRD_PARTY_NOTICES.md)

## Citation

If you use BusMA or its experimental code, please cite the AACL–IJCNLP 2026 paper. [ACL Anthology](https://aclanthology.org/2026.aacl-long.31/) · [Official BibTeX](https://aclanthology.org/2026.aacl-long.31.bib)

```bibtex
@inproceedings{peng-etal-2026-busma,
  title     = "{B}us{MA}: A Bus Communication Substrate for Multi-Agent Systems",
  author    = "Peng, Yanwen and Zhang, Delvin Ce and Wang, Xi and Aletras, Nikolaos",
  booktitle = "Proceedings of the 15th International Joint Conference on Natural Language Processing and the 5th Conference of the {A}sia-Pacific Chapter of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
  year      = "2026",
  pages     = "647--669",
  publisher = "Association for Computational Linguistics",
  doi       = "10.18653/2026.aacl-long.31",
  url       = "https://aclanthology.org/2026.aacl-long.31/"
}
```
