"""Exercise both experiments with real clients and local HTTP responses."""
import asyncio
import base64
import json
import os
import sys
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from octotools.tools.base import BaseTool
from PIL import Image
from pydantic import BaseModel

from busma import BaseAgent, Bus
from ReCall.main_new import setup_system
from bus_agents import Main_gaia as gaia
from bus_agents.Agents.browser import GoogleSearchTool
from bus_agents.tools.wikipedia_knowledge_searcher.tool import Wikipedia_Knowledge_Searcher_Tool
from bus_agents.utils.llm_interface import get_client
from tasks.scoring_engine import ScoringEngine
from tasks.solve_new import main as run_recall


@contextmanager
def endpoint(replies):
    requests = []
    replies = iter(replies)

    def respond(transport, request):
        assert request.url == "https://fixture.invalid/v1/chat/completions", request.url
        body = json.loads(request.content)
        requests.append(body)
        answer = next(replies)
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": {"message": "temporary failure"}})
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return httpx.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    get_client.cache_clear()
    try:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline", "OPENAI_BASE_URL": "https://fixture.invalid/v1"}), \
             patch.object(httpx.HTTPTransport, "handle_request", respond):
            yield requests
    finally:
        get_client.cache_clear()


class FixtureRows(list):
    def to_list(self):
        return list(self)


class Verification(BaseModel):
    final_answer: int


class OctoToolsTests(unittest.TestCase):
    def test_recall_retries_and_sends_image_via_original_tool(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            image = root / "question.jpg"
            Image.new("RGB", (2, 2), "red").save(image)
            data = root / "data.json"
            data.write_text(json.dumps([{"pid": 1, "question": "Which colour?", "image": str(image), "answer": "red"}]))
            args = ["solve_new.py", "--data_file", str(data), "--index", "0",
                    "--output_json_dir", str(root / "results"), "--log_dir", str(root / "logs"), "--original-tools"]
            with endpoint([
                503, {"receiver": "ImageQAAgent", "message": str(image)},
                {"action": "act", "tool": "image_understanding", "parameters": {"image_path": str(image), "query": "Which colour?"}},
                "red", {"receiver": "ChairAgent", "message": "red"}, {"receiver": "Submit"}, {}, {"answer": "red"},
            ]) as requests, patch.object(sys, "argv", args):
                run_recall()
            output = json.loads((root / "results/output_0.json").read_text(encoding="utf8"))
            self.assertEqual(output["direct_output"], "red")
            self.assertEqual([r["model"] for r in requests], ["gemini-2.5-flash"] * 2 + ["gemini-2.0-flash"] * 3 + ["gemini-2.5-flash"] * 3)
            expected = "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode()
            for i in (0, 1, 3, 5, 6, 7):
                self.assertEqual(requests[i]["messages"][-1]["content"][1]["image_url"]["url"], expected)
            self.assertIn("red", requests[4]["messages"][-1]["content"])
            self.assertEqual(requests[3]["messages"][0]["content"][0]["text"], "Which colour?")

    def test_gaia_smol_worker_runs_visualizer_through_chat_completions(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp)
            image = path / "test.png"
            Image.new("RGB", (2, 2), "red").save(image)
            rows = FixtureRows([{"question": "Which colour?", "file_name": str(image), "task_id": "sample"}])
            args = ["Main_gaia", "--original-tools", "--concurrency", "1", "--run-name", "fixture"]
            previous = Path.cwd()
            try:
                os.chdir(path)
                with endpoint([
                    {"calling": "FileAgent", "message": "Inspect the attachment."},
                    "Use the visualizer.",
                    f"<code>\nanswer = visualizer({str(image)!r}, 'Which colour?')\nfinal_answer(answer)\n</code>",
                    "red", {"calling": "Submit"}, {"reasoning": "incomplete"}, {"final_answer": "red"},
                ]) as requests, patch.object(sys, "argv", args), patch.object(gaia, "load_gaia_dataset", return_value=rows):
                    gaia.main()
                record = json.loads(Path("output/validation/fixture.jsonl").read_text(encoding="utf8"))
            finally:
                os.chdir(previous)
            self.assertIsNone(record["error"], record)
            self.assertEqual(record["prediction"], "red")
            self.assertEqual(len(requests), 7)
            self.assertTrue(all(r["model"] == "gemini-2.5-flash" for r in requests))
            self.assertIn(str(image), str(requests[1]["messages"]).replace("\\\\", "\\"))
            visual = requests[3]
            self.assertEqual(visual["max_tokens"], 30000)
            self.assertEqual(visual["messages"][0]["content"][1]["image_url"]["url"],
                             "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode())
            self.assertIn("red", requests[-1]["messages"][-1]["content"])

    def test_octotools_scoring_engine_parses_structured_and_text_answers(self):
        with endpoint(["42", {"final_answer": 42}]) as requests:
            engine = ScoringEngine(use_cache=False)
            self.assertEqual(engine("Extract the answer"), "42")
            self.assertEqual(engine("Verify this answer", response_format=Verification).final_answer, 42)
        self.assertEqual(requests[1]["response_format"]["type"], "json_schema")
        self.assertEqual([r["max_tokens"] for r in requests], [2000, 2000])

    def test_both_web_agents_use_the_original_search_tool_and_preserve_their_outputs(self):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "offline", "GOOGLE_CX": "fixture"}):
            web = asyncio.run(setup_system(False)).agents["WebAgent"]
            browser_search = GoogleSearchTool()
        self.assertIs(type(web.tool_registry.get_tool("Google_Search_Tool")), type(browser_search.backend))
        with patch("bus_agents.tools.google_search.tool.requests.get") as get:
            get.return_value.json.return_value = {"items": [{"title": "Example", "snippet": "Text", "link": "page"}]}
            result = asyncio.run(web.execute_tool("google_search", {"query": "example"}))
            self.assertEqual(result["results"], [{"title": "Example", "snippet": "Text", "url": "page"}])
            self.assertEqual(browser_search.forward("example"), "1. Example\n   URL: page\n   Text")
            self.assertEqual(get.call_count, 2)
        wiki = web.tool_registry.get_tool("Wikipedia_Knowledge_Searcher_Tool")
        with patch.object(wiki, "search_wikipedia", return_value=(["Example"], "Text")) as search:
            result = asyncio.run(web.execute_tool("wiki_search", {"query": "example"}))
            self.assertIn("Extracted text:\nText", result["output"])
            search.assert_called_once_with("example", 2000)

    def test_endpoint_model_override_and_optional_reasoning_parameter(self):
        from ReCall.llm_interface import query_llm_gemini as ask_worker
        from bus_agents.utils.llm_interface import query_llm

        with patch.dict(os.environ, {"BUSMA_MODEL": "fixture-model", "BUSMA_REASONING_EFFORT": "omit"}), endpoint([
            {"result": 0}, {"result": 0}, "0",
        ]) as requests:
            self.assertEqual(ask_worker("JSON", "question"), {"result": 0})
            self.assertEqual(json.loads(query_llm("JSON", "question"))["result"], 0)
            self.assertEqual(ScoringEngine(use_cache=False)("question"), "0")
        self.assertTrue(all(r["model"] == "fixture-model" for r in requests))
        self.assertTrue(all("reasoning_effort" not in r for r in requests))

    def test_base_agent_subclass_uses_original_tool_and_contacts_external_agent(self):
        class WikiAgent(BaseAgent):
            def register_tools(self):
                self.tool_registry.register_tool(Wikipedia_Knowledge_Searcher_Tool())

        async def scenario(template):
            bus = Bus(False)
            agent = WikiAgent(bus, template, "Researcher")
            bus.register_callable("Reviewer", lambda question: "checked " + question)
            self.assertIn("Wikipedia_Knowledge_Searcher_Tool", agent.system_prompt)
            self.assertIn("Reviewer", agent.system_prompt)
            tool = agent.tool_registry.get_tool("Wikipedia_Knowledge_Searcher_Tool")
            self.assertIsInstance(tool, BaseTool)
            with patch.object(tool, "search_wikipedia", return_value=(["Fixture"], "original entry")) as search, endpoint([
                {"action": {"tool": tool.get_metadata()["tool_name"], "parameters": {"query": "fixture"}}},
                {"calling": "Reviewer", "message": "fixture"},
            ]) as requests:
                result = await bus.send_message("User", "Researcher", {"sub_task": "look up fixture"})
            self.assertEqual(result["result"], "checked fixture")
            self.assertIn("original entry", requests[1]["messages"][0]["content"])
            search.assert_called_once_with("fixture", 2000)
            self.assertEqual([(m["sender"], m["receiver"]) for m in bus.get_history()][-2:],
                             [("Researcher", "Reviewer"), ("Reviewer", "Researcher")])

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            template = Path(tmp) / "agent.txt"
            template.write_text("Tools {{TOOLS}}. Peers $peers", encoding="utf8")
            asyncio.run(scenario(template))
