from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import sys
import unittest

from tasks.run_benchmark import main as benchmark_main
from tasks import run_gaia as gaia


class FixtureRows(list):
    def to_list(self):
        return list(self)


class ScriptTests(unittest.TestCase):
    def test_installed_legacy_entry_points_forward_to_the_current_teams(self):
        from ReCall.main_new import solve as previous_solve
        from bus_agents.Main_deep import run_multi_agent_system as previous_research
        from bus_agents.Main_gaia import main as previous_gaia
        from bus_agents.tools.vqa.tool import Image_QA_Tool as previous_vision
        from busma.teams.benchmark import solve
        from busma.teams.deep_research.team import run_multi_agent_system
        from busma.tools.vision import Image_QA_Tool
        from tasks.solve_new import main as previous_benchmark

        self.assertIs(previous_solve, solve)
        self.assertIs(previous_research, run_multi_agent_system)
        self.assertIs(previous_gaia, gaia.main)
        self.assertIs(previous_benchmark, benchmark_main)
        self.assertIs(previous_vision, Image_QA_Tool)

    def test_local_gaia_metadata_and_attachments(self):
        source = {"task_id": "sample", "Question": "Read the attachment.", "Level": 2,
                  "Final answer": "42", "file_name": "answer.txt", "annotation": "kept"}
        with TemporaryDirectory() as directory, patch.object(
            gaia, "snapshot_download", side_effect=AssertionError("unexpected download")
        ):
            base = Path(directory)
            for file_format in ("jsonl", "parquet"):
                with self.subTest(file_format=file_format):
                    split = base / file_format / "validation"
                    split.mkdir(parents=True)
                    attachment = split / "answer.txt"
                    attachment.write_text("42", encoding="utf-8")
                    rows = [source, {**source, "task_id": "no-file", "file_name": ""}]
                    if file_format == "jsonl":
                        (split / "metadata.jsonl").write_text(
                            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
                        )
                    else:
                        gaia.datasets.Dataset.from_list(rows).to_parquet(str(split / "metadata.parquet"))
                    dataset = gaia.load_gaia_dataset(False, "validation", file_format, base)
                    self.assertEqual(dataset[0], {"task_id": "sample", "question": source["Question"],
                        "true_answer": "42", "task": "2", "annotation": "kept",
                        "file_name": str(attachment.resolve()), "file_path": str(attachment.resolve())})
                    self.assertIsNone(dataset[1]["file_name"])
                    attachment.unlink()
                    with self.assertRaisesRegex(FileNotFoundError, "sample"):
                        gaia.load_gaia_dataset(False, "validation", file_format, base)

    def test_benchmark_cli_saves_scoring_fields_after_a_recovered_decision(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "data.json").write_text('[{"pid":7,"question":"fixture","answer":"42"}]', encoding="utf8")
            args = ["solve_new.py", "--data_file", str(path/"data.json"), "--index", "0",
                    "--output_json_dir", str(path/"results"), "--log_dir", str(path/"logs"), "--original-tools"]
            with patch.object(sys,"argv",args), redirect_stdout(StringIO()), patch(
                "busma.teams.benchmark.chair.query_chair",side_effect=['{}','{"receiver":"Submit"}','{"answer":"42"}']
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
        ), patch("busma.teams.deep_research.chair.query_llm",side_effect=['{"calling":"Submit"}','{"final_answer":"42"}']), redirect_stdout(StringIO()):
            previous = os.getcwd()
            try:
                os.chdir(directory)
                gaia.main()
                record = json.loads(Path("output/validation/fixture.jsonl").read_text(encoding="utf8"))
            finally:
                os.chdir(previous)
            self.assertEqual((record["task_id"],record["prediction"],record["error"]),("case-7","42",None))
