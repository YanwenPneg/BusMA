<h1 align="center">BusMA</h1>

<p align="center">
  <strong>A Bus Communication Substrate for Multi-Agent Systems</strong><br>
  Yanwen Peng · Delvin Ce Zhang · Xi Wang · Nikolaos Aletras
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.aacl-long.31/">AACL–IJCNLP 2026 paper</a> ·
  <a href="https://aclanthology.org/2026.aacl-long.31.bib">BibTeX</a> ·
  <a href="tasks/README.md">Reproduce the experiments</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#agents-and-tools">Agents and tools</a>
</p>

BusMA is a Python framework in which each agent can address any registered teammate by name. A researcher reading a paper can ask a vision agent to check a figure, use the reply to revise a finding, and send the evidence back to the Chair. The Chair coordinates the task and synthesizes the answer. The bus records the sender, recipient and task ID of each exchange.

![BusMA architecture. The Chair and workers exchange addressed messages through a bus that handles registration, routing and shared memory. Workers can reason, act and call a peer.](assets/busma-overview.png)

*Figure 2 from the [published paper](https://aclanthology.org/2026.aacl-long.31.pdf#page=4).*

## Paper experiments

The release includes BusMA launchers and scoring scripts for all 12 benchmarks in Table 3 and the GAIA validation experiment in Table 4. The experiment guide links each dataset to its runner and scorer and gives the sample ranges and expected output files. [Experiment scripts and scoring guide](tasks/README.md)

```bash
python -m pip install -e ".[research,scoring]"

# Run and score a benchmark batch
DATA_FILE=/path/to/data.json THREADS=2 bash tasks/algopuzzlevqa/Bus.sh

# Run GAIA validation and score the predictions by difficulty level
python -m bus_agents.Main_gaia --set-to-run validation --concurrency 1 --original-tools --run-name paper
python -m tasks.score_gaia output/validation/paper.jsonl
```

## Quickstart

From a checkout of this repository, install BusMA with Python 3.10 or newer.

```bash
python -m pip install -e .
```

The example below runs locally without an API key. An editor receives a title, asks a second agent for its word count, and uses the reply to decide whether the title fits.

```python
import asyncio
from busma import Bus


async def main():
    bus = Bus(verbose=False)
    bus.register_callable("WordCounter", lambda text: len(text.split()))

    async def review_title(title):
        reply = await bus.request_peer("Editor", "WordCounter", {"sub_task": title})
        count = reply["result"]
        return f"Accepted ({count} words)" if count <= 6 else f"Too long ({count} words)"

    bus.register_callable("Editor", review_title)
    result = await bus.send_message("User", "Editor", {"task": "Agents share a message bus"})
    print(result["result"])  # Accepted (5 words)


asyncio.run(main())
```

Use `bus.get_agent_list()` to see which names are available and `bus.get_history()` to inspect the messages exchanged during a run.

## Agents and tools

| If you have… | How to connect it |
| --- | --- |
| An agent from another framework | Pass its synchronous or asynchronous entry point to `bus.register_callable("Analyst", agent.run)`. The callable receives the task text. |
| An agent that needs message metadata | Implement `async receive_message(envelope)` and call `bus.register_agent("Analyst", agent)`. The envelope includes `sender`, `task_id` and `content`. |
| An agent that chooses its own tools | Subclass `BaseAgent` and register OctoTools instances in `register_tools()`. The registry reads their metadata and calls `execute(**parameters)`. |

The repository includes workers for web search, code execution and image question answering. The search and vision tools follow the OctoTools interface. [Tool implementations](bus_agents/tools/) · [Third-party notices](THIRD_PARTY_NOTICES.md)

<details>
<summary><strong>Example · Add a Wikipedia researcher to a team</strong></summary>

Save the worker’s prompt as `researcher.txt`. BusMA fills in the registered names and tool descriptions when it builds the prompt.

```text
You are $agent_name. Your teammates are $peers. Available tools: {{TOOLS}}
Return one JSON object per step. To look up a topic, use this form:
{"action": {"tool": "Wikipedia_Knowledge_Searcher_Tool", "parameters": {"query": "topic"}}}
When you have an answer, return {"calling": "$chair", "message": "your answer"}.
```

```python
from busma import BaseAgent
from bus_agents.tools.wikipedia_knowledge_searcher.tool import Wikipedia_Knowledge_Searcher_Tool


class Researcher(BaseAgent):
    def register_tools(self):
        self.tool_registry.register_tool(Wikipedia_Knowledge_Searcher_Tool())


def add_researcher(bus):
    return Researcher(bus, prompt_path="researcher.txt", agent_name="Researcher")
```

Call `add_researcher(bus)` during team setup. The worker registers itself as `Researcher`, and `$chair` resolves to the Chair’s registered name.

</details>

### Model configuration

The experiment scripts load `.env` from the checkout. Copy `.env.example` to `.env` and fill in the settings you need. In your own application, export the variables or call `load_dotenv()` before creating the agents. [Configuration template](.env.example)

| Setting | When to set it |
| --- | --- |
| `OPENAI_BASE_URL` · `OPENAI_API_KEY` | Use an OpenAI-compatible Chat Completions endpoint that supports JSON responses. For image tasks, select a model that accepts image input. |
| `BUSMA_MODEL` | Set a model ID that your endpoint serves. Leaving it empty selects the original per-agent model IDs. |
| `BUSMA_REASONING_EFFORT` | Set to `omit` if the endpoint rejects the `reasoning_effort` parameter. |
| `GOOGLE_API_KEY` · `GOOGLE_CX` | Set the API key and search engine ID for Google Custom Search. |
| `HF_TOKEN` | Set a Hugging Face token with access to the selected GAIA dataset. |
