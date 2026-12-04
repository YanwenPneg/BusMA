from pathlib import Path
"""
Image QA Agent - Specialized in image understanding and visual QA
This version uses google.genai types.Part.from_bytes to pass image bytes.
"""

import os
import asyncio
import mimetypes
import json
from typing import Dict, Any, Optional, List
from .base_agent import BaseReCallAgent

from .llm_interface import get_client
from google.genai import types  # 用于 Part.from_bytes

class ImageQAAgent(BaseReCallAgent):
    role = 'vision'
    description = 'Analyzing images, identifying objects in pictures, visual reasoning, answering questions about visual content.\n  - First reasoning by yourself\n  - He make make mistakes and have hallucination, ask from different angles for several times'
    """Agent specialized in image understanding and visual QA"""

    def __init__(self, name: str = "ImageQAAgent"):
        tools = {
            # 输入: image_path: str, query: str
            # 输出: dict(status, text, ...)
            "image_understanding": self.image_understanding_tool
        }

        super().__init__(
            name=name,
            prompt_file=str(Path(__file__).resolve().parent / "image_qa_agent_prompt.txt"),
            tools=tools,
            max_iterations=5,
            use_memory=True
        )

        self.analysis_history: List[Dict[str, Any]] = []
        self.current_image_path: Optional[str] = None

    async def image_understanding_tool(self, image_path: str, query: str) -> Dict[str, Any]:
        """
        Use Gemini to analyze an image via binary bytes ingestion.

        Args:
            image_path: local file path to the image
            query: text prompt for the model (e.g., 'Caption this image.')

        Returns:
            {
              "status": "success" | "error",
              "model": "gemini-2.0-flash",
              "image_path": "...",
              "query": "...",
              "text": "model textual output"    # response.text
            }
        """
        # ---------- 基础校验 ----------
        if not isinstance(image_path, str) or not image_path:
            return {"status": "error", "error": "image_path must be a non-empty string"}
        if not os.path.exists(image_path):
            return {"status": "error", "error": f"Image file not found: {image_path}", "image_path": image_path}
        if not isinstance(query, str) or not query.strip():
            return {"status": "error", "error": "query must be a non-empty string", "image_path": image_path}

        # 推断 MIME；缺省用 jpeg
        mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
        if not mime.startswith("image/"):
            return {"status": "error", "error": f"Not an image file (mime={mime})", "image_path": image_path}

        # ---------- 读入二进制并请求模型 ----------
        try:
            with open(image_path, "rb") as f:
                image_bytes = f.read()

            # 官方示例风格：图片 Part + 文本 query
            # 这里直接使用你项目里的 client
            response = await asyncio.to_thread(get_client().models.generate_content,
                model="gemini-2.0-flash",
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    query
                ]
            )

            # 取文本（为空时给个兜底）
            text = getattr(response, "text", None)
            if text is None:
                # 某些 SDK 版本可能需要从 candidates 汇总
                try:
                    # 兼容性兜底：拼合所有文本片段
                    cands = getattr(response, "candidates", []) or []
                    parts = []
                    for c in cands:
                        for p in getattr(c, "content", {}).get("parts", []):
                            if isinstance(p, str):
                                parts.append(p)
                            else:
                                # 某些实现 parts 里是对象，尝试拿 text 字段
                                t = getattr(p, "text", None)
                                if t:
                                    parts.append(t)
                    text = "\n".join(parts).strip() if parts else ""
                except Exception:
                    text = ""

            result = {
                "status": "success",
                "model": "gemini-2.0-flash",
                "image_path": image_path,
                "query": query,
                "text": text or ""
            }

            # 可选：记录历史（只存简要信息）
            self.current_image_path = image_path
            self.analysis_history.append({
                "image_path": image_path,
                "query": query,
                "answer_preview": (text or "")[:200]
            })

            return result

        except Exception as e:
            return {
                "status": "error",
                "error": f"Gemini image inference failed: {e}",
                "image_path": image_path,
                "query": query
            }
