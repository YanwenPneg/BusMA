import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class ConfigTests(unittest.TestCase):
    def test_import_loads_project_dotenv_and_preserves_environment(self):
        with TemporaryDirectory() as directory:
            project = Path(directory)
            child = project / "examples"
            child.mkdir()
            (project / ".env").write_text(
                "BUSMA_MODEL=file-model\nGOOGLE_API_KEY=file-search-key\nGOOGLE_CX=file-engine\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            for key in ("GOOGLE_API_KEY", "GOOGLE_CX", "PYTHON_DOTENV_DISABLED"):
                env.pop(key, None)
            env["BUSMA_MODEL"] = "deployment-model"
            script = (
                "from busma.model import experiment_model\n"
                "from busma.tools.google_search import Google_Search_Tool\n"
                "search = Google_Search_Tool()\n"
                "assert (search.api_key, search.cx) == ('file-search-key', 'file-engine')\n"
                "assert experiment_model('fallback') == 'deployment-model'\n"
            )
            subprocess.run([sys.executable, "-c", script], cwd=child, env=env, check=True)
