from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import sys
import unittest

from tasks.solve_new import main as benchmark_main
from bus_agents import Main_gaia as gaia


class FixtureRows(list):
    def to_list(self):
        return list(self)


class ScriptTests(unittest.TestCase):
    def test_benchmark_cli_saves_scoring_fields_after_a_recovered_decision(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "data.json").write_text('[{"pid":7,"question":"fixture","answer":"42"}]', encoding="utf8")
            args = ["solve_new.py", "--data_file", str(path/"data.json"), "--index", "0",
                    "--output_json_dir", str(path/"results"), "--log_dir", str(path/"logs"), "--original-tools"]
            with patch.object(sys,"argv",args), redirect_stdout(StringIO()), patch(
                "ReCall.chair_agent.query_llm_gemini",side_effect=['{}','{"receiver":"Submit"}','{"answer":"42"}']
            ):
                benchmark_main()
            result = json.loads((path/"results/output_0.json").read_text(encoding="utf8"))
            self.assertEqual((result["pid"],result["direct_output"]),(7,"42"))
            for field in ["memory","step_count","history_file","stats_file","system_output"]:
                self.assertIn(field,result)

    def test_gaia_cli_preserves_question_identity_and_result_fields(self):
        fixture = FixtureRows([{"question":"fixture","true_answer":"42","task_id":"case-7","task":1}])
        with TemporaryDirectory() as directory, patch.dict(os.environ, {
            "OPENAI_API_KEY":"offline","OPENAI_BASE_URL":"http://localhost:1/v1"
        }), patch.object(sys,"argv",["Main_gaia","--original-tools","--concurrency","1","--run-name","fixture"]), patch.object(
            gaia,"load_gaia_dataset",return_value=fixture
        ), patch("bus_agents.Agents.chair_agent_deep.query_llm",side_effect=['{"calling":"Submit"}','{"final_answer":"42"}']), redirect_stdout(StringIO()):
            previous = os.getcwd()
            try:
                os.chdir(directory)
                gaia.main()
                record = json.loads(Path("output/validation/fixture.jsonl").read_text(encoding="utf8"))
            finally:
                os.chdir(previous)
            self.assertEqual((record["task_id"],record["prediction"],record["error"]),("case-7","42",None))
