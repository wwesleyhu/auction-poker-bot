"""Marker for the parts of the bot that are still to be written.

Stubs call ``raise TODO("module.function: what to do")``. The test suite reports a test that hits a
TODO as *skipped* with that message, so ``uv run pytest`` doubles as a progress board. Set
``APBOT_STRICT=1`` to make TODOs fail instead (do this once all milestones are done).
"""


class TODO(NotImplementedError):  # noqa: N801 - reads better at the raise site
    """Raised by unimplemented stubs. Subclasses NotImplementedError on purpose."""
