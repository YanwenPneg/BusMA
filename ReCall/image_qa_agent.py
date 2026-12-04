"""ReCall image QA using the experiment's OctoTools visual tool."""
import asyncio
import os
from pathlib import Path

from bus_agents.tools.vqa.tool import Image_QA_Tool
from bus_agents.utils.llm_interface import experiment_model
from .base_agent import BaseReCallAgent


class ImageQAAgent(BaseReCallAgent):
    tool_aliases = {'Image_QA_Tool': 'image_understanding'}
    role = 'vision'
    description = 'Analyzing images, identifying objects in pictures, visual reasoning, answering questions about visual content.\n  - First reasoning by yourself\n  - He make make mistakes and have hallucination, ask from different angles for several times'

    def __init__(self, name: str = "ImageQAAgent"):
        super().__init__(name=name, prompt_file=str(Path(__file__).with_name("image_qa_agent_prompt.txt")),
                         tools={"image_understanding": self.image_understanding_tool}, max_iterations=5)
        self.analysis_history = []
        self.current_image_path = None

    def register_tools(self):
        model = os.getenv("BUSMA_VISION_MODEL") or experiment_model("gemini-2.0-flash")
        tool = Image_QA_Tool(model_string=model, system_prompt=None, temperature=None, reasoning_effort=None)
        self.tool_registry.register_tool(tool)

    async def image_understanding_tool(self, image_path: str, query: str) -> dict:
        tool = self.tool_registry.get_tool("Image_QA_Tool")
        result = await asyncio.to_thread(tool.execute, image_path=image_path, question=query, max_output_tokens=None)
        if not result or result.startswith(("Error:", "Error while analysing the image:")):
            return {"status": "error", "error": result or "Empty model response", "image_path": image_path, "query": query}
        self.current_image_path = image_path
        self.analysis_history.append({"image_path": image_path, "query": query, "answer_preview": result[:200]})
        return {"status": "success", "model": tool.model_string, "query": query, "image_path": image_path, "text": result}
