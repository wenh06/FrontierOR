"""Your agent should be implemented in this folder.

The main entry point is the `find_algorithm` function in `main.py`.
The toolkit calls this function once per problem, with the problem, the toolkit's tools and settings.

This is run by the command `uv run frontieror find-algorithms`
"""

from typing import Any

__all__ = ["find_algorithm"]


def __getattr__(name: str) -> Any:
    if name == "find_algorithm":
        from agent.main import find_algorithm

        return find_algorithm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
