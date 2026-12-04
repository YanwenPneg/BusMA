"""OpenAI-compatible transport for BusMA's text and vision models."""
import base64
import json
import os
from functools import lru_cache
from pathlib import Path

from openai import OpenAI
from PIL import Image


@lru_cache(maxsize=1)
def get_client():
    return OpenAI(timeout=60.0, max_retries=0)


def experiment_model(default):
    return os.getenv("BUSMA_MODEL") or default


def reasoning_options(effort):
    if not effort:
        return {}
    effort = os.getenv("BUSMA_REASONING_EFFORT", effort)
    return {} if effort in ("", "omit") else {"reasoning_effort": effort}


def image_data_url(path):
    with Image.open(path) as image:
        mime = Image.MIME[image.format]
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def chat_json(sys_prompt, user_prompt, *, model, image_path=None, temperature=1,
              reasoning_effort=None, combined_prompt=False):
    if combined_prompt:
        # ReCall originally passed a single prompt with these role markers.
        user_prompt = f"系统: {sys_prompt}\n用户: {user_prompt}".strip()
        messages = []
    else:
        messages = [{"role": "system", "content": sys_prompt}]
    content = user_prompt
    if image_path:
        content = [{"type": "text", "text": user_prompt},
                   {"type": "image_url", "image_url": {"url": image_data_url(image_path)}}]
    messages.append({"role": "user", "content": content})
    options = reasoning_options(reasoning_effort)
    response = get_client().chat.completions.create(
        model=model, messages=messages, temperature=temperature,
        response_format={"type": "json_object"}, **options,
    )
    return (response.choices[0].message.content or "").strip()


def query_llm(sys_prompt, user_prompt, image_path=None, model=None,
              temperature=1, reasoning_effort="low", max_retries=3):
    last_error = None
    for _ in range(max_retries):
        try:
            content = chat_json(sys_prompt, user_prompt, model=model or experiment_model("gemini-2.5-flash"), image_path=image_path,
                                temperature=temperature, reasoning_effort=reasoning_effort)
            if content.startswith("```") and content.endswith("```"):
                content = content.removeprefix("```json").removeprefix("```")[:-3].strip()
            parsed = json.loads(content)
            if isinstance(parsed, dict) and not parsed.get("error"):
                return content
            last_error = ValueError("Expected a JSON decision object")
        except Exception as exc:
            # SDK connection, timeout and response errors share the same bounded budget.
            last_error = exc
    raise RuntimeError("Model did not return valid JSON within the retry limit") from last_error
