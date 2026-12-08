"""Where runtime artefacts may be written.

Code lives in the repository; *run outputs* (checkpoints, metrics, gate
reports) go to ``<workspace>/rl-work``.  The repository's inner directories are
not writable by sandboxed processes in this environment (they carry no
low-integrity label and their owner cannot be changed without elevation), while
the workspace root is.  Keeping every write in one place makes that explicit
and lets a single copy at the end move the deliverables into the repo.

Override with ``JC4004_RL_OUT``.
"""

import os
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_ROOT = pathlib.Path(
    os.environ.get('JC4004_RL_OUT', str(REPO_ROOT.parent / 'rl-work'))
).resolve()


def out(*parts, **kwargs):
    """Path inside :data:`OUT_ROOT`, creating the parent directory."""
    path = OUT_ROOT.joinpath(*parts)
    if kwargs.get('mkdir', True):
        path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def rel(path):
    """Path relative to the repo root when possible (for logs)."""
    try:
        return str(pathlib.Path(path).resolve().relative_to(REPO_ROOT))
    except Exception:
        return str(path)
