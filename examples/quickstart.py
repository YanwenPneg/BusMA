"""Build a model-backed BusMA agent that reads a diagram with an OctoTools vision tool."""
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from busma import BaseAgent, Bus
from bus_agents.tools.vqa.tool import Image_QA_Tool


class FigureReader(BaseAgent):
    def register_tools(self):
        self.tool_registry.register_tool(Image_QA_Tool())


async def main():
    bus = Bus(verbose=False)
    FigureReader(bus, agent_name="FigureReader", prompt_path=Path(__file__).with_name("figure_reader.txt"))
    figure = Path(__file__).resolve().parents[1] / "assets" / "busma-overview.png"
    question = f"Read {figure}. Which three components are inside the Communication Bus?"
    reply = await bus.send_message("User", "FigureReader", {"task": question})
    if reply.get("error"):
        raise RuntimeError(reply["error"])
    print(reply["result"])


if __name__ == "__main__":
    load_dotenv()
    missing = [name for name in ("OPENAI_API_KEY", "BUSMA_MODEL") if not os.getenv(name)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in .env before running this example.")
    asyncio.run(main())
