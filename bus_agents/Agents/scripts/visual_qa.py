"""smolagents visualizer backed by the original OctoTools image QA tool."""
import mimetypes
import os
import uuid

import requests
from smolagents import Tool

from bus_agents.tools.vqa.tool import Image_QA_Tool


def local_image_path(image_path):
    if image_path.startswith(("http://", "https://")):
        user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36 Edg/119.0.0.0"
        request_kwargs = {"headers": {"User-Agent": user_agent}, "stream": True}

        with requests.get(image_path, timeout=30, **request_kwargs) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").split(";")[0]
            extension = mimetypes.guess_extension(content_type) or ".download"
            download_path = os.path.abspath(os.path.join("downloads", str(uuid.uuid4()) + extension))
            os.makedirs(os.path.dirname(download_path), exist_ok=True)
            with open(download_path, "wb") as fh:
                for chunk in response.iter_content(chunk_size=512):
                    fh.write(chunk)
        image_path = download_path

    return image_path


class VisualQATool(Tool):
    name = "visualizer"
    description = "A tool that can answer questions about attached images."
    inputs = {
        "image_path": {"description": "The local path to the downloaded image.", "type": "string"},
        "question": {"description": "The question to answer.", "type": "string", "nullable": True},
    }
    output_type = "string"

    def __init__(self, model=None, max_tokens=200):
        super().__init__()
        self.backend = Image_QA_Tool(model or os.getenv("OPENAI_VQA_MODEL", "gpt-4o"),
                                     system_prompt=None, temperature=None, reasoning_effort=None)
        self.max_tokens = max_tokens

    def forward(self, image_path: str, question: str | None = None) -> str:
        prompt = question or "Please write a detailed caption for this image."
        answer = self.backend.execute(image_path=local_image_path(image_path), question=prompt,
                                      max_output_tokens=self.max_tokens)
        if not answer or answer.startswith(("Error:", "Error while analysing the image:")):
            raise ValueError(answer or "Empty model response")
        if not question:
            return f"You did not provide a particular question, so here is a detailed caption for the image: {answer}"
        return answer


visualizer = VisualQATool(model="gemini-2.5-flash", max_tokens=30000)
