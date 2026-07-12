"""Quoridor AlphaZero — Python mirror of the Rust tensor / action-space contract.

This module is the **single Python source of truth** for the numeric contract
shared with the Rust engine. Every constant here MUST stay bit-for-bit in sync
with its Rust counterpart; if you change one side, change the other and update
the round-trip tests:

  * ``src/encode.rs``   — state -> tensor encoder (plane layout, CHW order).
  * ``src/action.rs``   — action-space mapping (move <-> index).
  * ``src/bitboard.rs`` — ``START_WALLS`` (walls each side starts with).

Plane order (CHW, channel-major, canonical side-to-move frame), mirroring
``encode.rs``::

    0  own pawn        (one-hot)
    1  opponent pawn   (one-hot)
    2  horizontal walls (8x8 in top-left; row 8 / col 8 stay zero)
    3  vertical walls   (8x8 in top-left; row 8 / col 8 stay zero)
    4  own walls-left   (constant broadcast plane, normalized 0..1)
    5  opp walls-left   (constant broadcast plane, normalized 0..1)
    6  side-to-move     (constant 1.0 in the canonical frame)

Action layout (mirroring ``action.rs``)::

    0  .. 81    81 pawn DESTINATION cells (canonical frame, row-major)
    81 .. 145   64 horizontal wall slots (slot = sr*8 + sc)
    145 .. 209  64 vertical wall slots   (slot = sr*8 + sc)

The flat tensor index for plane ``p``, row ``r``, col ``c`` is
``p * PLANE_SIZE + r * BOARD + c`` (plane-major, row-major), so the 1134-float
Rust buffer reshapes directly to ``(N_PLANES, BOARD, BOARD)``.
"""

# --- Feature-plane / tensor geometry (mirror src/encode.rs) -----------------

#: Number of input feature planes. Mirrors ``encode.rs::PLANES``
#: (rich 14-plane encoding: pawns, walls, inventories, side, distance fields,
#: shortest-path masks, legal-wall planes, distance differential).
N_PLANES: int = 16

#: Spatial side of every feature map (H == W). Mirrors ``encode.rs::PLANE_W``
#: and ``PLANE_H`` (the 9x9 board grid). NOTE: this is the board *side*, not the
#: ``bitboard.rs::BOARD`` u128 occupancy mask — those are unrelated values that
#: merely both relate to a 9x9 board.
BOARD: int = 9

#: Cells per plane (``BOARD * BOARD``). Mirrors ``encode.rs::PLANE_SIZE``.
PLANE_SIZE: int = BOARD * BOARD  # 81

#: Alias for :data:`PLANE_SIZE`, spelled the way the board-cell count is often
#: referenced elsewhere. Both are 81 and must remain equal.
BOARD_CELLS: int = PLANE_SIZE  # 81

#: Total encoded tensor length (``N_PLANES * PLANE_SIZE``).
#: Mirrors ``encode.rs::TENSOR_LEN``.
TENSOR_LEN: int = N_PLANES * PLANE_SIZE  # 1296

# --- Plane indices (mirror src/encode.rs) -----------------------------------

OWN_PAWN: int = 0
OPP_PAWN: int = 1
H_WALL: int = 2
V_WALL: int = 3
OWN_WALLS_LEFT: int = 4
OPP_WALLS_LEFT: int = 5
SIDE_TO_MOVE: int = 6
OWN_DIST: int = 7
OPP_DIST: int = 8
OWN_PATH: int = 9
OPP_PATH: int = 10
LEGAL_H: int = 11
LEGAL_V: int = 12
DIST_DIFF: int = 13
OWN_DIST_THREAT: int = 14
OPP_DIST_THREAT: int = 15

# --- Action space (mirror src/action.rs) ------------------------------------

#: Number of pawn DESTINATION-CELL action slots (one per board cell, canonical
#: frame). Mirrors ``action.rs::PAWN_ACTIONS`` (spatial rework).
PAWN_ACTIONS: int = 81

#: Wall slots per orientation (the 8x8 interior grid).
#: Mirrors ``action.rs::WALL_SLOTS``.
WALL_SLOTS: int = 64

#: First action index of the horizontal-wall block.
#: Mirrors ``action.rs::H_WALL_BASE``.
H_WALL_BASE: int = PAWN_ACTIONS  # 81

#: First action index of the vertical-wall block.
#: Mirrors ``action.rs::V_WALL_BASE``.
V_WALL_BASE: int = PAWN_ACTIONS + WALL_SLOTS  # 145

#: Total action-vector length (``81 + 64 + 64``). This is the policy-head output
#: width. Mirrors ``action.rs::ACTION_COUNT``.
N_ACTIONS: int = PAWN_ACTIONS + 2 * WALL_SLOTS  # 209

# --- Game constants (mirror src/bitboard.rs) --------------------------------

#: Walls each player starts with. Used to normalize the walls-left planes
#: (planes 4/5) into 0..1. Mirrors ``bitboard.rs::START_WALLS``.
START_WALLS: int = 10

# --- Internal consistency guards (cheap, run at import) ----------------------
# These catch a typo before it silently desyncs training from the engine.
assert PLANE_SIZE == 81
assert TENSOR_LEN == 1296
assert H_WALL_BASE == 81
assert V_WALL_BASE == 145
assert N_ACTIONS == 209

__all__ = [
    "N_PLANES",
    "BOARD",
    "PLANE_SIZE",
    "BOARD_CELLS",
    "TENSOR_LEN",
    "OWN_PAWN",
    "OPP_PAWN",
    "H_WALL",
    "V_WALL",
    "OWN_WALLS_LEFT",
    "OPP_WALLS_LEFT",
    "SIDE_TO_MOVE",
    "PAWN_ACTIONS",
    "WALL_SLOTS",
    "H_WALL_BASE",
    "V_WALL_BASE",
    "N_ACTIONS",
    "START_WALLS",
]
