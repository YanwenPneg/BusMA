"""Compatibility entry point for the ReCall chair."""
import json
import os

from .llm_interface import chat_json, experiment_model


def query_llm_gemini(sys_prompt, user_prompt, model=None, image_path=None,
                     thinking_budget=1024):
    # The experiment's 1024-token setting is represented by low reasoning effort.
    effort = "low" if thinking_budget > 0 else None
    # The text-only backbone sees the path in its prompt and delegates visual QA.
    if os.getenv("BUSMA_TEXT_ONLY_CHAIR") == "1":
        image_path = None
    try:
        return chat_json(sys_prompt, user_prompt, model=model or experiment_model("gemini-2.5-flash"), image_path=image_path,
                         combined_prompt=True, reasoning_effort=effort)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
