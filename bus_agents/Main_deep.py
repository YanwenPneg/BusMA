"""Original entry point for running a single BusMA DeepResearch question."""
import argparse

from bus_agents.deep_research import run_multi_agent_system, setup_agents

__all__ = ["run_multi_agent_system", "setup_agents"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--image-path")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--original-tools", action="store_true")
    args = parser.parse_args()
    from dotenv import load_dotenv

    load_dotenv()
    print(run_multi_agent_system(args.question, image_path=args.image_path,
                                 debug_mode=args.debug, original_tools=args.original_tools))
