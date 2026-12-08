"""Rule kernel for the RL pipeline.

The RL sandbox must not re-implement Tablut.  It imports the *exact* rule core
of the frozen release bot (``zdh-v5-release`` == ``submission/v5/TeamXX.py``,
SHA-256 C2071743...A52A) and only wraps it:

* ``Engine``          - board / make / unmake / quick_result / gen_moves / key
* ``RAYS``/``NEIGH``  - pre-computed geometry used to build the action space
* ``position_key``    - placement hash plus side-to-move, matching the referee

Nothing here may change engine behaviour; :mod:`tools.rl.env` is tested against
``required_files/Tablut.py`` for 2 000 games before any training runs.
"""

import importlib.util
import os
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[2]

#: release file that defines the rule core (override with JC4004_RULES_FILE)
RULES_FILE = os.environ.get(
    'JC4004_RULES_FILE',
    str(_ROOT / 'submission' / 'v5' / 'TeamXX.py'),
)

if not os.path.exists(RULES_FILE):                       # pragma: no cover
    raise RuntimeError('rule core not found: %s' % RULES_FILE)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v5 = _load(RULES_FILE, 'jc4004_rl_rules_v5')

Engine = v5.Engine
RAYS = v5.RAYS
NEIGH = v5.NEIGH
NEIGH2 = v5.NEIGH2
DIRS = v5.DIRS
EDGE = v5.EDGE
EDGE_DIST = v5.EDGE_DIST
NEAR_CASTLE = v5.NEAR_CASTLE
RING2 = v5.RING2
ROWS = v5.ROWS
COLS = v5.COLS

BOARD_SIZE = v5.BOARD_SIZE
N_SQUARES = v5.N_SQUARES
CENTER = v5.CENTER

EMPTY = v5.EMPTY
CASTLE = v5.CASTLE
ATTACKER = v5.ATTACKER
DEFENDER = v5.DEFENDER
KING = v5.KING

CHAR_TO_CODE = v5.CHAR_TO_CODE
CODE_TO_CHAR = v5.CODE_TO_CHAR
START_ROWS = v5.START_ROWS
START_CODES = bytes(v5.START_CODES)
START_KEY_ATTACKER = v5.START_KEY_ATTACKER
position_key = v5.position_key
decode_board = v5.decode_board
encode_board = v5.encode_board

VERSION_ID = getattr(v5, 'VERSION_ID', 'unknown')

#: result codes used by every module in this package
WIN_ATTACKER = 'A'
WIN_DEFENDER = 'D'
DRAW = 'draw'
ONGOING = None

__all__ = [name for name in dir() if not name.startswith('_')]
