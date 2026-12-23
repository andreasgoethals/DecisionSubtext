"""Local command for all four DecisionSubtext reports."""

from decisionsubtext.runner import main, run_all_notebooks

__all__ = ["run_all_notebooks"]

if __name__ == "__main__":
    main()
