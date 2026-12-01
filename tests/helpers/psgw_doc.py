"""The user's real document, for the tests that run on it. The document is not copied into this
repository: it belongs to popstatgenwriteups, and a copy would go stale as the user edits it.

``real_tex_text()`` returns the text of ``relative_covariance.tex`` or skips the test with the
reason. It looks, in order, at

1. the path in the environment variable ``PSGW_TEX`` (used as given);
2. the working copy at ``DEFAULT_PATH``, when its digest is that of ``PINNED_COMMIT`` (the
   version the fixture translation and the inventory describe);
3. ``git show PINNED_COMMIT:<file>`` in that repository (a read-only command).

Nothing in popstatgenwriteups is ever written.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path("/n/groups/price/nuno/popstatgenwriteups")
REL = "writeups/statistical_genetics/relative_covariance/relative_covariance.tex"
DEFAULT_PATH = REPO / REL
PINNED_COMMIT = "f0d1518"
PINNED_DIGEST = "095d439c925f0f7aa5e383fbd90f21a463d51b6a488953f13e7f99151360d5d4"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def real_tex_text() -> str:
    env = os.environ.get("PSGW_TEX")
    if env:
        p = Path(env)
        if not p.exists():
            pytest.skip(f"PSGW_TEX={env} does not exist")
        return p.read_text(encoding="utf-8")
    if DEFAULT_PATH.exists():
        text = DEFAULT_PATH.read_text(encoding="utf-8")
        if _digest(text) == PINNED_DIGEST:
            return text
    if REPO.exists():
        try:
            out = subprocess.run(["git", "-C", str(REPO), "show", f"{PINNED_COMMIT}:{REL}"],
                                 capture_output=True, text=True, timeout=60, check=True).stdout
        except (subprocess.SubprocessError, OSError):
            out = ""
        if out and _digest(out) == PINNED_DIGEST:
            return out
    pytest.skip(f"the document at psgw commit {PINNED_COMMIT} is not available: set PSGW_TEX to a "
                f"copy of relative_covariance.tex (git show {PINNED_COMMIT}:{REL}); the working copy "
                f"at {DEFAULT_PATH} has moved on or is absent")
