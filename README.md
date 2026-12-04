# BusMA

BusMA lets Python agents ask each other for help by name. A code agent can ask a vision agent to read a chart and use the reply in its calculation. You can start with the built-in Chair and workers, or connect agents you already run.

[Quickstart](#quickstart) · [Connect an existing agent](#connect-an-existing-agent) · [Use the built-in team](#use-the-built-in-team) · [Experiment scripts](tasks/README.md) · [Paper](#paper-and-experiments)

## Quickstart

Build an agent that reads the architecture diagram below. Give it a prompt and the OctoTools image QA tool, then ask it to identify the three components inside the Communication Bus.

**1. Install and configure a model.** From the repository root, run `python -m pip install -e .` with Python 3.10 or later. Copy `.env.example` to `.env` and fill in your provider's base URL, API key and an available model ID. Choose a model that supports JSON responses and image input. [Configuration template](.env.example)

```dotenv
OPENAI_BASE_URL=https://your-provider.example/v1
OPENAI_API_KEY=your-api-key
BUSMA_MODEL=your-model-id
```

**2. Define the agent and give it a task.** The example uses the included prompt file. Edit it to change how the agent reads a diagram. [Figure reader prompt](examples/figure_reader.txt)

```python
import asyncio

from dotenv import load_dotenv
from busma import BaseAgent, Bus
from bus_agents.tools.vqa.tool import Image_QA_Tool


class FigureReader(BaseAgent):
    def register_tools(self):
        self.tool_registry.register_tool(Image_QA_Tool())


async def main():
    bus = Bus(verbose=False)
    FigureReader(bus, agent_name="FigureReader", prompt_path="examples/figure_reader.txt")
    question = "Read assets/busma-overview.png. Which three components are inside the Communication Bus?"
    reply = await bus.send_message("User", "FigureReader", {"task": question})
    print(reply["result"])


load_dotenv(".env")
asyncio.run(main())
```

**3. Run it.** The script sends the bundled figure to your model. Look for an `Image_QA_Tool` call and an answer identifying agent registration, message routing and shared memory management. Try a different diagram by changing the image path in the task. [Runnable example](examples/quickstart.py)

```bash
python examples/quickstart.py
```

![The Chair and workers exchange addressed messages through the Bus, which registers agents, routes messages and maintains shared memory.](assets/busma-overview.png)

*Figure 2 from the [BusMA paper](https://aclanthology.org/2026.aacl-long.31.pdf#page=4).*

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
from dotenv import load_dotenv
from ReCall.main_new import solve

load_dotenv(".env")
print(solve("What is the median of 4, 8 and 15?", verbose=False))
```

Pass `image_path="chart.png"` to `solve` to ask about a local image. For Google Custom Search, also set `GOOGLE_API_KEY` and `GOOGLE_CX`. If your endpoint rejects the `reasoning_effort` parameter, set `BUSMA_REASONING_EFFORT=omit`.

## Tools

In your agent's `register_tools()`, register each OctoTools instance with `self.tool_registry.register_tool(tool)`. Use `{{TOOLS}}` in its prompt to include the registered names, descriptions and parameters. BusMA also fills in `$agent_name`, `$peers` and `$chair` with the names registered on that bus. [Web and vision tools](bus_agents/tools/) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Paper and experiments

Run and score the 12 benchmarks in Table 3 or the GAIA validation experiment in Table 4. The guide includes data preparation, the original sample ranges, per-task launchers and scoring commands. [Experiment scripts and scoring guide](tasks/README.md)

> [!IMPORTANT]
> The original hosted versions of **DeepSeek-V3**, **Gemini 2.5 Flash** and **Gemini 2.0 Flash** used in the experiments have been retired. Set `BUSMA_MODEL` to an available model ID and report that version with your results. Changing the model can change the scores.

Yanwen Peng, Delvin Ce Zhang, Xi Wang and Nikolaos Aletras. *BusMA: A Bus Communication Substrate for Multi-Agent Systems*. AACL–IJCNLP 2026. [Paper](https://aclanthology.org/2026.aacl-long.31/) · [BibTeX](https://aclanthology.org/2026.aacl-long.31.bib)
