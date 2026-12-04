from busma.model import experiment_model
import os

from .smol_worker import AskPeer, SmolWorker

from smolagents import CodeAgent, OpenAIServerModel
from busma.teams.deep_research.tools.visual_qa import VisualQATool
from busma.teams.deep_research.tools.text_inspector_tool import TextInspectorTool  # 可作为后续扩展工具

# -----------------------------
# Smol Agent (third-party)
# -----------------------------
def build_file_agent(bus, owner):
    model = OpenAIServerModel(
        model_id=experiment_model("gemini-2.5-flash"),
        api_base=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=1,
    )
    visualizer = VisualQATool(model=experiment_model("gemini-2.5-flash"), max_tokens=30000)
    text_limit = 100000
    text_inspector = TextInspectorTool(model, text_limit)
    agent = CodeAgent(
        model=model,
        tools=[visualizer, text_inspector] + ([] if bus.original_tools else [AskPeer(bus, owner)]),
        max_steps=10,
        verbosity_level=2,
        planning_interval=1,
        provide_run_summary=True,
        additional_authorized_imports=["*"],
    )
    return agent


# -----------------------------
# Bus Adapter
# -----------------------------
class FileAgent(SmolWorker):
    include_image_path = True
    role = 'file'
    description = 'Analyzing Files and images.\n  - Read and analyze local files and images.\n  - Provide the file path in your message.'
    """Adapter to register a third-party CodeAgent on the Bus."""

    def __init__(self, bus, name='FileAgent'):
        self.bus = bus
        self.agent = build_file_agent(bus, self)
        self.bus.register_agent(name, self)
