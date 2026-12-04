"""Historical Table 3 entry point. New callers can use python -m tasks.run_benchmark."""
if __name__ == "__main__" and not __package__:
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks.run_benchmark import MultiAgentSolver, main, parse_arguments

__all__ = ["MultiAgentSolver", "main", "parse_arguments"]

if __name__ == "__main__":
    main()
