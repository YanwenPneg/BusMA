import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from ReCall.image_qa_agent import ImageQAAgent
from bus_agents.utils.llm_interface_gemini import query_llm_gemini
from tasks.score_gaia import score_predictions
from tasks.scoring_engine import ScoringEngine
from test_octotools import endpoint


class PaperExperimentTests(unittest.TestCase):
    def test_gaia_validation_levels_count_failed_runs_and_preserve_input(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            records = [
                {"task_id": "a", "task": 1, "true_answer": "1200", "prediction": "1,200"},
                {"task_id": "b", "task": "2", "true_answer": "blue, 2", "prediction": "Blue;2.0"},
                {"task_id": "c", "task": 2, "true_answer": "red", "prediction": "", "error": "timeout"},
            ]
            original = "\n".join(json.dumps(r) for r in records)
            path.write_text(original, encoding="utf-8")
            score = score_predictions(path)
            self.assertEqual(score["overall"], {"correct": 2, "total": 3, "accuracy": 66.67})
            self.assertEqual(score["levels"]["2"], {"correct": 1, "total": 2, "accuracy": 50.0})
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            path.write_text(original + "\n" + json.dumps(records[1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                score_predictions(path)

    def test_paper_text_backbone_keeps_vision_and_judge_separate(self):
        settings = {"BUSMA_MODEL": "text-model", "BUSMA_VISION_MODEL": "vision-model",
                    "BUSMA_SCORING_MODEL": "judge-model", "BUSMA_TEXT_ONLY_CHAIR": "1"}
        with TemporaryDirectory() as directory, patch.dict(os.environ, settings), endpoint([
            {"receiver": "ImageQAAgent"}, "red", "42",
        ]) as requests:
            image = Path(directory) / "sample.png"
            Image.new("RGB", (2, 2), "red").save(image)
            query_llm_gemini("", f"Inspect the image at {image}", image_path=str(image))
            visual = ImageQAAgent().tool_registry.get_tool("Image_QA_Tool")
            self.assertEqual(visual.execute(str(image), "Which colour?"), "red")
            self.assertEqual(ScoringEngine(use_cache=False)("Extract the answer"), "42")
        self.assertEqual([r["model"] for r in requests], ["text-model", "vision-model", "judge-model"])
        self.assertIn(str(image), requests[0]["messages"][0]["content"])
        self.assertIsInstance(requests[0]["messages"][0]["content"], str)
        self.assertTrue(requests[1]["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
