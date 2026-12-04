"""Run the DeepResearch team on one question with an optional image."""
import argparse

from busma.teams.deep_research.team import run_multi_agent_system, setup_agents

__all__ = ["run_multi_agent_system", "setup_agents"]


def main():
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


if __name__ == "__main__":
    main()
