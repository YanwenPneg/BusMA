import asyncio
from contextlib import redirect_stdout
from io import StringIO
import itertools
import json
import os
import unittest
from unittest.mock import patch

from busma.teams.benchmark import setup_system
from busma.bus import Bus


class Plugin:
    """A third-party agent that implements only the documented receive hook."""

    def __init__(self):
        self.responses = []

    async def receive_message(self, envelope):
        if self.responses:
            return self.responses.pop(0)
        return {"result": "reply"}


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_benchmark_agent_can_address_and_hear_each_peer(self):
        names = ["ChairAgent", "CodeAgent", "WebAgent", "ImageQAAgent", "Plugin"]
        for sender, receiver in itertools.permutations(names, 2):
            with self.subTest(sender=sender, receiver=receiver), redirect_stdout(StringIO()):
                bus = await setup_system(False)
                plugin = Plugin()
                bus.register_agent("Plugin", plugin)
                workers, chair = [], []
                for name, decision in [
                    (sender, {"receiver": receiver, "message": "question"}),
                    (receiver, {"receiver": sender, "message": "reply"}),
                    (sender, {"receiver": "Submit"} if sender == "ChairAgent" else {"action": "complete", "result": "done"}),
                ]:
                    if name == "ChairAgent":
                        chair.append(json.dumps(decision))
                    elif name == "Plugin":
                        plugin.responses.append(decision)
                    else:
                        workers.append(decision)
                if sender == "ChairAgent":
                    chair.append('{"answer":"done"}')
                with patch("busma.teams.benchmark.chair.query_chair", side_effect=chair), patch(
                    "busma.teams.benchmark.worker.query_worker", side_effect=workers
                ):
                    await bus.send_message("User", sender, {"new_task": True, "task": "fixture"})
                routes = [(x["sender"], x["receiver"]) for x in bus.get_history()]
                self.assertIn((sender, receiver), routes)
                self.assertIn((receiver, sender), routes)

    async def test_benchmark_regenerates_only_the_invalid_decision(self):
        with redirect_stdout(StringIO()):
            bus = await setup_system(False)
            chair = bus.agents["ChairAgent"]
            with patch("busma.teams.benchmark.chair.query_chair", side_effect=[
                '{"receiver":"Missing"}', '{"receiver":"Submit"}', '{"answer":"ok"}'
            ]) as model:
                reply = await bus.send_message("User", "ChairAgent", {"new_task": True, "task": "fixture"})
            self.assertEqual(json.loads(reply["final_answer"])["answer"], "ok")
            self.assertEqual(model.call_count, 3)
            self.assertEqual(chair.calling_count, 0)
            self.assertNotIn("Missing", [entry["receiver"] for entry in bus.get_history()])

    async def test_bad_decisions_exhaust_budget_without_dispatch(self):
        bus = await setup_system(False)
        with redirect_stdout(StringIO()), patch("busma.teams.benchmark.chair.query_chair", return_value="{}") as model:
            with self.assertRaisesRegex(ValueError, "three invalid"):
                await bus.send_message("User", "ChairAgent", {"task": "fixture"})
        self.assertEqual(model.call_count, 3)


class ResearchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from busma.teams.deep_research.team import setup_agents
        self.bus = Bus(False)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline", "OPENAI_BASE_URL": "http://localhost:1/v1"}), redirect_stdout(StringIO()):
            setup_agents(self.bus)
        self.plugin = Plugin()
        self.bus.register_agent("Plugin", self.plugin)

    async def test_each_research_agent_can_request_each_peer(self):
        for source, dest in itertools.permutations(self.bus.get_agent_list(), 2):
            with self.subTest(source=source, dest=dest):
                browser = self.bus.agents["BrowserAgent"].agent
                file_agent = self.bus.agents["FileAgent"].agent
                with patch.object(browser, "run", return_value="reply"), patch.object(file_agent, "run", return_value="reply"), patch.object(
                    self.bus.agents["CodeAgent"], "run_task", return_value={"message":"reply"}
                ), patch("busma.teams.deep_research.chair.query_llm", return_value='{"result":"reply"}'):
                    response = await self.bus.request_peer(source, dest, {"task_id": 1, "sub_task": "question"})
                self.assertEqual(response["result"], "reply")
                recent = self.bus.get_history(2)
                self.assertEqual([(x["sender"],x["receiver"]) for x in recent], [(source,dest),(dest,source)])

    async def test_workers_use_live_peer_tools_and_the_code_address(self):
        for name, other in [("BrowserAgent", "FileAgent"), ("FileAgent", "BrowserAgent")]:
            agent = self.bus.agents[name].agent
            def consult(_prompt):
                return agent.tools["ask_agent"].forward(other, "question")
            with patch.object(agent, "run", side_effect=consult), patch.object(self.bus.agents[other].agent, "run", return_value="answer"):
                answer = await self.bus.request_peer("ChairAgent", name, {"task_id": 5, "sub_task": "fixture"})
            self.assertEqual(answer["result"], "answer")
        worker = self.bus.agents["CodeAgent"]
        with patch.object(worker, "run_task", return_value={"calling":"Plugin","message":"question"}):
            answer = await self.bus.request_peer("ChairAgent", "CodeAgent", {"task_id": 6, "sub_task":"fixture"})
        self.assertEqual(answer["result"], "reply")

    async def test_research_chair_recovers_without_running_a_worker_twice(self):
        chair = self.bus.agents["ChairAgent"]
        with redirect_stdout(StringIO()), patch("busma.teams.deep_research.chair.query_llm", side_effect=[
            '{"calling":"Unknown"}', '{"calling":"Plugin","message":"hello"}', '{"calling":"Submit"}', '{"final_answer":"ok"}'
        ]):
            result = await chair.run("fixture")
        self.assertEqual(result["final_answer"], "ok")
        self.assertEqual(len(chair.responses), 1)
