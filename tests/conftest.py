"""Turn `apbot.TODO` into a skip, so unwritten milestones show up as a checklist, not red CI.

`APBOT_STRICT=1 uv run pytest` disables this (use it once everything is implemented).
"""

import os

import pytest

from apbot import TODO

STRICT = os.environ.get("APBOT_STRICT", "0") == "1"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if STRICT or call.excinfo is None or rep.when not in ("setup", "call"):
        return
    if call.excinfo.errisinstance(TODO):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0, f"TODO {call.excinfo.value}")
