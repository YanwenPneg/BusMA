import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import os

from busma.teams.benchmark import setup_system
from busma.bus import Bus


class Plugin:
    async def process(self, envelope):
        return {"result": "42"}


class PromptTests(unittest.IsolatedAsyncioTestCase):
    async def test_benchmark_uses_current_registry_for_prompt_and_delivery(self):
        names = {"chair":"Editor", "code":"Calc", "vision":"Lens", "web":"Search"}
        bus = await setup_system(False, names=names)
        plugin = Plugin()
        bus.register_agent("Archivist", plugin, description="Looks up citations.")
        chair = bus.agents["Editor"]
        self.assertIn("Archivist: Looks up citations.", chair._build_step_prompt())
        self.assertIn('"calling": "Lens"', chair._build_step_prompt())
        self.assertIn('"receiver": "Editor"', bus.agents["Calc"]._build_prompt())
        self.assertNotIn("ChairAgent", chair._build_step_prompt())
        with patch("busma.teams.benchmark.chair.query_chair", side_effect=[
            '{"receiver":"Calc","message":"calculate"}','{"receiver":"Submit"}','{"answer":"42"}'
        ]), patch("busma.teams.benchmark.worker.query_worker", return_value={"receiver":"Editor","action":"call","message":"42"}), redirect_stdout(StringIO()):
            await bus.send_message("User","Editor",{"new_task":True,"task":"fixture"})
        routes = [(x["sender"],x["receiver"]) for x in bus.get_history()]
        self.assertIn(("Editor","Calc"),routes)
        self.assertIn(("Calc","Editor"),routes)
        bus.unregister_agent("Archivist")
        self.assertNotIn("Archivist", chair._build_step_prompt())

    async def test_research_renamed_workers_and_registered_plugin_reach_model(self):
        from busma.teams.deep_research.team import setup_agents
        names = {"chair":"Editor","code":"Calc","browser":"Scout","file":"Reader"}
        bus = Bus(False)
        with patch.dict(os.environ, {"OPENAI_BASE_URL":"http://localhost:1/v1","OPENAI_API_KEY":"offline"}), redirect_stdout(StringIO()):
            chair = setup_agents(bus, names=names)
        bus.register_agent("Archivist", Plugin(), description="Looks up citations.")
        with patch("busma.teams.deep_research.chair.query_llm",return_value='{"calling":"Archivist","message":"lookup"}') as model:
            decision = chair.step()
            prompt = model.call_args.args[1]
        for word in ["Editor","Calc","Scout","Reader","Archivist: Looks up citations."]:
            self.assertIn(word, prompt)
        self.assertNotIn("FileAgent", prompt)
        self.assertTrue(await chair.call_agent(decision))
        code = bus.agents["Calc"]
        self.assertIn('"receiver": "Editor"',code.construct_full_prompt({"sub_task":"fixture"}))
        browser = bus.agents["Scout"].agent
        def choose_peer(prompt):
            self.assertIn("Archivist",prompt)
            return browser.tools["ask_agent"].forward("Archivist","lookup")
        with patch.object(browser,"run",side_effect=choose_peer):
            answer = await bus.request_peer("Reader","Scout",{"task_id":9,"sub_task":"fixture"})
        self.assertEqual(answer["result"],"42")
