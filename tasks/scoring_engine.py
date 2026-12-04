"""OctoTools scoring through an OpenAI-compatible Chat Completions endpoint."""
import os

from dotenv import load_dotenv
from octotools.engine.openai import ChatOpenAI

from bus_agents.utils.llm_interface import experiment_model


class ScoringEngine(ChatOpenAI):
    def __init__(self, *, use_cache=True):
        load_dotenv()
        model = os.getenv("BUSMA_SCORING_MODEL") or experiment_model("gemini-2.0-flash")
        super().__init__(model_string=model, use_cache=use_cache)
        # OctoTools 0.3.7 infers the transport from a 'gpt' prefix.
        self.is_chat_model = True
        self.support_structured_output = True
        self.client = self.client.with_options(timeout=60.0, max_retries=2)

    def __call__(self, prompt, **kwargs):
        kwargs.setdefault("max_tokens", 2000)
        result = super().__call__(prompt, **kwargs)
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(f"Scoring request failed: {result['error']}")
        return result
