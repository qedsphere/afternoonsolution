"""
Brute-force L-piece tiling search with visualization.

Problem:
    Fill every edge of an n×n grid with 2+1 L-shaped pieces.
    Each piece covers exactly 3 unit edges:
      - a "long arm" of 2 collinear edges
      - a "short arm" of 1 perpendicular edge attached at either endpoint

    Pieces may be in any of 8 orientations (4 rotations × 2 flips).

Coordinate convention:
    H(x, y)  — horizontal edge from (x, y) to (x+1, y)
    V(x, y)  — vertical   edge from (x, y) to (x, y+1)
    Origin at top-left; y increases downward.

    An n×n grid has:
        Horizontal: (n+1) rows × n cols  = n(n+1) edges
        Vertical:   (n+1) cols × n rows  = n(n+1) edges
        Total:      2n(n+1) edges

    For a perfect tiling: 2n(n+1) must be divisible by 3.
    Valid n: 2, 3, 5, 6, 8, 9, …

Usage:
    python brutesearch.py [--n N] [--perimeter] [--max-sol K] [--no-viz]

    --n N          Grid size (default: 3)
    --perimeter    Tile only the outer boundary (4n edges)
    --max-sol K    Stop after K solutions (default: 16)
    --no-viz       Skip matplotlib visualisation

Examples:
    python brutesearch.py --n 2 --max-sol 32
    python brutesearch.py --n 3 --perimeter
"""

from __future__ import annotations

import argparse
import colorsys
import time
from dataclasses import dataclass
from typing import Callable, Optional


# ─── Edge ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True, order=True)
class Edge:
    """One unit edge on the grid."""
    x: int
    y: int
    kind: str  # 'H' or 'V'

    def endpoints(self) -> tuple[tuple[int, int], tuple[int, int]]:
        if self.kind == 'H':
            return (self.x, self.y), (self.x + 1, self.y)
        return (self.x, self.y), (self.x, self.y + 1)


# Alias: an L-piece is a frozen set of exactly 3 edges
LPiece = frozenset


# ─── Grid Construction ────────────────────────────────────────────────────────

def build_full_grid_edges(n: int) -> frozenset[Edge]:
    """All 2n(n+1) unit edges of an n×n grid."""
    edges: set[Edge] = set()
    for y in range(n + 1):
        for x in range(n):
            edges.add(Edge(x, y, 'H'))
    for x in range(n + 1):
        for y in range(n):
            edges.add(Edge(x, y, 'V'))
    return frozenset(edges)


def build_perimeter_edges(n: int) -> frozenset[Edge]:
    """4n outer boundary edges of an n×n grid."""
    edges: set[Edge] = set()
    for x in range(n):
        edges.add(Edge(x, 0, 'H'))   # top row
        edges.add(Edge(x, n, 'H'))   # bottom row
    for y in range(n):
        edges.add(Edge(0, y, 'V'))   # left column
        edges.add(Edge(n, y, 'V'))   # right column
    return frozenset(edges)


def build_open_grid_edges(n: int, open_sides: str) -> frozenset[Edge]:
    """
    Full n×n grid with one or more outer boundary sides removed.

    open_sides: any combination of the characters 't' 'b' 'l' 'r'.
        't' — remove top    boundary: n H-edges at y=0
        'b' — remove bottom boundary: n H-edges at y=n
        'l' — remove left   boundary: n V-edges at x=0
        'r' — remove right  boundary: n V-edges at x=n

    Two adjacent sides (e.g. 'tl') removes 2n edges, leaving
    2n(n+1) - 2n = 2n² unit edges total.
    """
    edges: set[Edge] = set(build_full_grid_edges(n))
    if 't' in open_sides:
        for x in range(n): edges.discard(Edge(x, 0, 'H'))
    if 'b' in open_sides:
        for x in range(n): edges.discard(Edge(x, n, 'H'))
    if 'l' in open_sides:
        for y in range(n): edges.discard(Edge(0, y, 'V'))
    if 'r' in open_sides:
        for y in range(n): edges.discard(Edge(n, y, 'V'))
    return frozenset(edges)


# ─── L-Piece Generation ───────────────────────────────────────────────────────

def generate_l_pieces(edge_set: frozenset[Edge]) -> list[LPiece]:
    """
    Return all valid L-piece placements whose three edges are all in edge_set.

    Enumeration strategy
    ────────────────────
    For every pair of adjacent collinear edges (the "long arm") we try the
    four possible positions for the perpendicular "short arm":

        Long arm horizontal  H(x,y) + H(x+1,y)
            short arm at left  endpoint (x,   y): V(x,   y-1)  or  V(x,   y)
            short arm at right endpoint (x+2, y): V(x+2, y-1)  or  V(x+2, y)

        Long arm vertical    V(x,y) + V(x,y+1)
            short arm at top    endpoint (x, y  ): H(x-1, y  )  or  H(x,   y)
            short arm at bottom endpoint (x, y+2): H(x-1, y+2)  or  H(x,   y+2)

    Each placement is stored as a frozenset so duplicates collapse automatically.
    """
    raw: set[LPiece] = set()

    for e1 in edge_set:
        if e1.kind == 'H':
            e2 = Edge(e1.x + 1, e1.y, 'H')
            if e2 not in edge_set:
                continue
            # short arm at left endpoint (e1.x, e1.y)
            for vy in (e1.y - 1, e1.y):
                e3 = Edge(e1.x, vy, 'V')
                if e3 in edge_set:
                    raw.add(frozenset({e1, e2, e3}))
            # short arm at right endpoint (e1.x+2, e1.y)
            for vy in (e1.y - 1, e1.y):
                e3 = Edge(e1.x + 2, vy, 'V')
                if e3 in edge_set:
                    raw.add(frozenset({e1, e2, e3}))

        else:  # e1.kind == 'V'
            e2 = Edge(e1.x, e1.y + 1, 'V')
            if e2 not in edge_set:
                continue
            # short arm at top endpoint (e1.x, e1.y)
            for hx in (e1.x - 1, e1.x):
                e3 = Edge(hx, e1.y, 'H')
                if e3 in edge_set:
                    raw.add(frozenset({e1, e2, e3}))
            # short arm at bottom endpoint (e1.x, e1.y+2)
            for hx in (e1.x - 1, e1.x):
                e3 = Edge(hx, e1.y + 2, 'H')
                if e3 in edge_set:
                    raw.add(frozenset({e1, e2, e3}))

    return list(raw)


# ─── Search State ─────────────────────────────────────────────────────────────

class SearchState:
    """Mutable state threaded through the backtracking search."""

    def __init__(self, n: int, *, use_perimeter: bool = False,
                 open_sides: Optional[str] = None):
        self.n = n
        if open_sides:
            self.all_edges: frozenset[Edge] = build_open_grid_edges(n, open_sides)
        elif use_perimeter:
            self.all_edges = build_perimeter_edges(n)
        else:
            self.all_edges = build_full_grid_edges(n)
        self.uncovered: set[Edge] = set(self.all_edges)

        # Stack of placed pieces; each entry is (piece, color_index)
        self.placed: list[tuple[LPiece, int]] = []

        # Accumulated solutions (each is a list of LPiece)
        self.solutions: list[list[LPiece]] = []

        # Performance counters
        self.nodes_visited: int = 0
        self.backtracks: int = 0

        # Pre-compute candidate pieces and a fast lookup table:
        #   edge → [pieces that cover this edge]
        self.candidate_pieces: list[LPiece] = generate_l_pieces(self.all_edges)
        self.edge_to_pieces: dict[Edge, list[LPiece]] = {
            e: [] for e in self.all_edges
        }
        for piece in self.candidate_pieces:
            for edge in piece:
                self.edge_to_pieces[edge].append(piece)

    # ── constraint helpers ────────────────────────────────────────────────────

    def first_uncovered(self) -> Optional[Edge]:
        """
        Return the 'first' uncovered edge under a fixed ordering.

        Strategy: pick the edge with fewest covering candidates (MRV heuristic)
        so we prune dead-ends as early as possible.
        """
        if not self.uncovered:
            return None
        return min(
            self.uncovered,
            key=lambda e: len([p for p in self.edge_to_pieces[e]
                                if p <= self.uncovered])
        )

    def can_place(self, piece: LPiece) -> bool:
        return piece <= self.uncovered  # frozenset subset test

    # ── move / undo ───────────────────────────────────────────────────────────

    def place(self, piece: LPiece) -> int:
        """Place piece; return its assigned color index."""
        color_idx = len(self.placed)
        self.uncovered -= piece
        self.placed.append((piece, color_idx))
        return color_idx

    def unplace(self) -> LPiece:
        """Undo the last placed piece; return it."""
        piece, _ = self.placed.pop()
        self.uncovered |= piece
        return piece

    # ── summary ───────────────────────────────────────────────────────────────

    def summary(self) -> str:
        total = len(self.all_edges)
        covered = total - len(self.uncovered)
        return (
            f"n={self.n}  edges={total}  covered={covered}  "
            f"pieces={len(self.placed)}  solutions={len(self.solutions)}  "
            f"nodes={self.nodes_visited}  backtracks={self.backtracks}"
        )


# ─── Backtracking Search ──────────────────────────────────────────────────────

def search(
    state: SearchState,
    *,
    max_solutions: int = 0,
    on_solution: Optional[Callable[[SearchState], None]] = None,
    on_step:     Optional[Callable[[SearchState], None]] = None,
) -> int:
    """
    Depth-first backtracking over L-piece placements.

    At each node we:
      1. Pick the first uncovered edge (via MRV heuristic).
      2. Try every candidate L-piece that covers that edge.
      3. Recurse; undo on return.

    Args:
        state:         Mutable search state (modified in-place, restored on return).
        max_solutions: Stop after this many tilings (0 = find all).
        on_solution:   Optional callback fired whenever a solution is found.
        on_step:       Optional callback fired at every recursive entry (for viz).

    Returns:
        Number of solutions found in this subtree.
    """
    state.nodes_visited += 1

    if on_step:
        on_step(state)

    # ── base case: all edges covered ─────────────────────────────────────────
    target = state.first_uncovered()
    if target is None:
        solution = [p for p, _ in state.placed]
        state.solutions.append(solution[:])
        if on_solution:
            on_solution(state)
        return 1

    if max_solutions and len(state.solutions) >= max_solutions:
        return 0

    # ── recursive case ────────────────────────────────────────────────────────
    count = 0
    candidates = [p for p in state.edge_to_pieces[target] if state.can_place(p)]

    if not candidates:
        # Dead end — target edge can't be covered
        state.backtracks += 1
        return 0

    for piece in candidates:
        state.place(piece)
        count += search(
            state,
            max_solutions=max_solutions,
            on_solution=on_solution,
            on_step=on_step,
        )
        state.unplace()

        if max_solutions and len(state.solutions) >= max_solutions:
            break

    return count


# ─── ASCII Visualisation ──────────────────────────────────────────────────────

def ascii_solution(n: int, pieces: list[LPiece]) -> str:
    """
    Render a tiling as ASCII art.

    Each edge is labelled with the index of the piece that covers it.
    Horizontal edges appear as '──' (or two digits); vertical edges as '│'.
    """
    # Map edge → piece index
    edge_label: dict[Edge, str] = {}
    for i, piece in enumerate(pieces):
        label = f"{i:X}"  # hex digit keeps it compact
        for e in piece:
            edge_label[e] = label

    lines = []
    for y in range(n + 1):
        # Horizontal edges on row y
        h_row = "+"
        for x in range(n):
            e = Edge(x, y, 'H')
            lbl = edge_label.get(e, '.')
            h_row += f"-{lbl}-+"
        lines.append(h_row)

        if y < n:
            # Vertical edges between row y and y+1
            v_row = ""
            for x in range(n + 1):
                e = Edge(x, y, 'V')
                lbl = edge_label.get(e, ' ')
                v_row += lbl + "   "
            lines.append(v_row.rstrip())

    return "\n".join(lines)


# ─── Symmetry / Deduplication ────────────────────────────────────────────────

# The 8 symmetries of the square (dihedral group D4) acting on an n×n grid.
# Each entry is a vertex transform (x, y, n) → (x', y').
_D4: list[Callable[[int, int, int], tuple[int, int]]] = [
    lambda x, y, n: (x,         y    ),   # identity
    lambda x, y, n: (n - y,     x    ),   # 90° CW
    lambda x, y, n: (n - x,     n - y),   # 180°
    lambda x, y, n: (y,         n - x),   # 270° CW
    lambda x, y, n: (n - x,     y    ),   # flip horizontal
    lambda x, y, n: (x,         n - y),   # flip vertical
    lambda x, y, n: (y,         x    ),   # flip main diagonal
    lambda x, y, n: (n - y,     n - x),   # flip anti-diagonal
]


def _transform_edge(
    e: Edge,
    sym: Callable[[int, int, int], tuple[int, int]],
    n: int,
) -> Edge:
    """Apply one D4 vertex transform to an edge and return the canonical Edge."""
    x1, y1 = sym(e.x, e.y, n)
    x2, y2 = sym(e.x + (1 if e.kind == 'H' else 0),
                 e.y + (1 if e.kind == 'V' else 0), n)
    if x1 == x2:
        return Edge(x1, min(y1, y2), 'V')
    return Edge(min(x1, x2), y1, 'H')


def canonical_tiling(pieces: list[LPiece], n: int) -> tuple:
    """
    Canonical key for a tiling, identical for all 8 symmetric equivalents.
    Two tilings compare equal under this key iff they are related by a
    rotation or reflection of the n×n grid.
    """
    best: Optional[tuple] = None
    for sym in _D4:
        key = tuple(sorted(
            tuple(sorted(_transform_edge(e, sym, n) for e in piece))
            for piece in pieces
        ))
        if best is None or key < best:
            best = key
    return best  # type: ignore[return-value]


# ─── Matplotlib Visualisation ─────────────────────────────────────────────────

def _try_import_matplotlib() -> bool:
    try:
        import matplotlib.pyplot as plt  # noqa: F401
        return True
    except ImportError:
        return False


_INSET = 0.18   # gap inset at free ends of each L-piece (in grid units)
_LW    = 3.0    # line width for piece edges (points)


def _make_colors(n: int) -> list[tuple[float, float, float]]:
    """Generate n visually distinct colours."""
    return [colorsys.hsv_to_rgb(i / max(n, 1), 0.72, 0.88) for i in range(n)]


def _draw_piece(ax, piece: frozenset, color: tuple) -> None:
    """
    Draw one L-piece with:
      • a small inset gap at each free endpoint (the 2 outer tips of the L)
      • no inset at internal junctions (where two edges of the piece meet)
      • square (butt) line caps

    Free endpoint = vertex touched by exactly one edge of this piece.
    Internal junction = vertex touched by two edges of this piece (the elbow
    and the midpoint of the long arm).
    """
    # Count how many edges of this piece touch each vertex
    degree: dict[tuple, int] = {}
    for e in piece:
        for p in e.endpoints():
            degree[p] = degree.get(p, 0) + 1

    for e in piece:
        (sx, sy), (ex, ey) = e.endpoints()
        # dx, dy are the unit direction along the edge (always ±1 or 0)
        dx, dy = ex - sx, ey - sy

        # Inset only the free (degree-1) end(s)
        if degree[(sx, sy)] == 1:
            sx += dx * _INSET
            sy += dy * _INSET
        if degree[(ex, ey)] == 1:
            ex -= dx * _INSET
            ey -= dy * _INSET

        ax.plot([sx, ex], [sy, ey], "-", color=color, lw=_LW,
                solid_capstyle="round", zorder=3)


def _setup_ax(ax, n: int, title: str) -> None:
    """Common axis setup for every grid frame."""
    ax.clear()
    ax.set_xlim(-0.3, n + 0.3)
    ax.set_ylim(-0.3, n + 0.3)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9, pad=4)
    ax.axis("off")
    ax.invert_yaxis()
    for xi in range(n + 1):
        for yi in range(n + 1):
            ax.plot(xi, yi, "o", color="#cccccc", markersize=3, zorder=1)


def _draw_solution(ax, n: int, pieces: list[LPiece], title: str = "") -> None:
    """Draw a complete tiling onto ax."""
    _setup_ax(ax, n, title)
    colors = _make_colors(max(len(pieces), 1))
    for i, piece in enumerate(pieces):
        _draw_piece(ax, piece, colors[i % len(colors)])


def _draw_live(ax, n: int, placed: list[tuple[LPiece, int]],
               uncovered: set[Edge], title: str = "") -> None:
    """Draw the current partial search state onto ax."""
    _setup_ax(ax, n, title)
    colors = _make_colors(max(len(placed), 1))
    for e in uncovered:
        xs, ys = zip(*e.endpoints())
        ax.plot(xs, ys, "-", color="#bbbbbb", lw=1.5, zorder=2)
    for i, (piece, _) in enumerate(placed):
        _draw_piece(ax, piece, colors[i % len(colors)])


class Visualizer:
    """
    Two-window matplotlib visualiser:

    Window 1 — Live search:
        Shows the current partial placement, updated every `live_interval` nodes.

    Window 2 — Solutions browser:
        Shows PAGE_SIZE solutions at a time.
        [◀ Prev] and [Next ▶] buttons let you scroll through all solutions.
        New solutions appear on the last page as the search runs.
    """

    # Solutions per page: ROWS × COLS panels
    ROWS = 2
    COLS = 3
    PAGE_SIZE = ROWS * COLS   # 6

    def __init__(self, state: SearchState, unique: bool = False,
                 live_interval: int = 200):
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec  # type: ignore[import]
        from matplotlib.widgets import Button    # type: ignore[import]

        self._plt = plt
        self.state = state
        self.live_interval = live_interval
        self.unique = unique

        self._solutions: list[list[LPiece]] = []
        self._seen_keys: set[tuple] = set()   # for deduplication
        self._page = 0                         # 0-based page index

        n = state.n

        # ── Window 1: live search ─────────────────────────────────────────
        self.fig_live, self.ax_live = plt.subplots(figsize=(5, 5))
        self.fig_live.suptitle(f"Live search  —  {n}×{n} grid", fontsize=11)

        # ── Window 2: solutions browser ───────────────────────────────────
        self.fig_sol = plt.figure(figsize=(11, 8))
        self.fig_sol.suptitle(
            f"Solutions  —  {n}×{n} grid"
            + ("  (unique up to symmetry)" if unique else ""),
            fontsize=11,
        )

        gs = gridspec.GridSpec(
            self.ROWS + 1, self.COLS,
            figure=self.fig_sol,
            height_ratios=[1.0] * self.ROWS + [0.10],
            hspace=0.40, wspace=0.20,
        )

        self.sol_axes = [
            self.fig_sol.add_subplot(gs[r, c])
            for r in range(self.ROWS)
            for c in range(self.COLS)
        ]
        for ax in self.sol_axes:
            ax.axis("off")

        # Navigation row: [Prev]  [info text]  [Next]
        ax_prev = self.fig_sol.add_subplot(gs[self.ROWS, 0])
        self.ax_info = self.fig_sol.add_subplot(gs[self.ROWS, 1])
        ax_next = self.fig_sol.add_subplot(gs[self.ROWS, 2])
        self.ax_info.axis("off")

        self.btn_prev = Button(ax_prev, "◀  Prev")
        self.btn_next = Button(ax_next, "Next  ▶")
        self.btn_prev.on_clicked(self._on_prev)
        self.btn_next.on_clicked(self._on_next)

        self._refresh_info()

        plt.ion()
        plt.show()

    # ── internal helpers ──────────────────────────────────────────────────

    def _total_pages(self) -> int:
        return max(1, (len(self._solutions) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)

    def _refresh_info(self) -> None:
        self.ax_info.clear()
        self.ax_info.axis("off")
        total = len(self._solutions)
        pages = self._total_pages()
        label = "unique " if self.unique else ""
        self.ax_info.text(
            0.5, 0.5,
            f"page {self._page + 1} / {pages}    ({total} {label}solutions)",
            ha="center", va="center", fontsize=10,
            transform=self.ax_info.transAxes,
        )

    def _redraw_page(self) -> None:
        start = self._page * self.PAGE_SIZE
        n = self.state.n
        for slot, ax in enumerate(self.sol_axes):
            idx = start + slot
            if idx < len(self._solutions):
                _draw_solution(
                    ax, n,
                    self._solutions[idx],
                    title=f"solution {idx + 1}",
                )
            else:
                ax.clear()
                ax.axis("off")
        self._refresh_info()
        self.fig_sol.canvas.draw_idle()

    # ── button callbacks ──────────────────────────────────────────────────

    def _on_prev(self, _event) -> None:
        if self._page > 0:
            self._page -= 1
            self._redraw_page()
            self._plt.pause(0.001)

    def _on_next(self, _event) -> None:
        if self._page < self._total_pages() - 1:
            self._page += 1
            self._redraw_page()
            self._plt.pause(0.001)

    # ── search callbacks ──────────────────────────────────────────────────

    def on_step(self, state: SearchState) -> None:
        if state.nodes_visited % self.live_interval != 0:
            return
        _draw_live(
            self.ax_live, state.n, state.placed,
            state.uncovered,
            title=(f"nodes: {state.nodes_visited}  "
                   f"backtracks: {state.backtracks}  "
                   f"placed: {len(state.placed)}"),
        )
        self.fig_live.canvas.draw_idle()
        self._plt.pause(0.001)

    def on_solution(self, state: SearchState) -> None:
        sol = [p for p, _ in state.placed]

        if self.unique:
            key = canonical_tiling(sol, state.n)
            if key in self._seen_keys:
                return
            self._seen_keys.add(key)

        self._solutions.append(sol)

        # Auto-advance to last page only if the user is already on it
        last_page = self._total_pages() - 1
        on_last = (self._page == last_page - 1 or self._page == last_page)
        if on_last:
            self._page = last_page
            self._redraw_page()
        else:
            self._refresh_info()
            self.fig_sol.canvas.draw_idle()
        self._plt.pause(0.001)

    def finalize(self) -> None:
        self._plt.ioff()
        n_unique = len(self._solutions)
        _draw_live(
            self.ax_live, self.state.n, [],
            set(self.state.all_edges),
            title=f"Search complete  —  {n_unique} solution(s)",
        )
        self.fig_live.canvas.draw_idle()
        self._redraw_page()
        self._plt.show()


# ─── Entry Point ──────────────────────────────────────────────────────────────

def run(
    n: int = 3,
    *,
    use_perimeter: bool = False,
    open_sides: Optional[str] = None,
    max_solutions: int = 0,
    unique: bool = False,
    visualize: bool = True,
    live_interval: int = 200,
) -> SearchState:
    """
    Set up and run the brute-force search.

    Args:
        n:             Grid size.
        use_perimeter: If True, tile only the outer boundary edges.
        open_sides:    Remove outer boundary sides before searching.
                       Any combo of 't','b','l','r' (e.g. 'tl' = top+left).
        max_solutions: Stop after finding this many tilings (raw, before dedup).
        unique:        Show only one representative per symmetry class.
        visualize:     Show matplotlib visualisation.
        live_interval: Refresh live view every N nodes.

    Returns:
        The final SearchState (contains all raw solutions, counters, etc.).
    """
    if open_sides:
        mode = f"open-{''.join(sorted(open_sides))} grid"
    elif use_perimeter:
        mode = "perimeter"
    else:
        mode = "full grid"
    state = SearchState(n, use_perimeter=use_perimeter, open_sides=open_sides)

    total = len(state.all_edges)
    needed = total // 3

    print(f"\nSearching {n}×{n} {mode} for L-piece tilings")
    print(f"  edges          : {total}")
    print(f"  pieces needed  : {needed}  ({total} / 3)")
    print(f"  candidate moves: {len(state.candidate_pieces)}")
    if unique:
        print(f"  dedup mode     : unique up to rotation/reflection")

    if total % 3 != 0:
        print(f"\n  [!] {total} is not divisible by 3 — no solution possible.\n")
        return state

    viz: Optional[Visualizer] = None
    if visualize and _try_import_matplotlib():
        viz = Visualizer(state, unique=unique, live_interval=live_interval)
    elif visualize:
        print("  [!] matplotlib not found — running without visualisation.")

    t0 = time.perf_counter()

    search(
        state,
        max_solutions=max_solutions,
        on_solution=viz.on_solution if viz else None,
        on_step=viz.on_step if viz else None,
    )

    elapsed = time.perf_counter() - t0

    n_raw = len(state.solutions)
    print(f"\nDone in {elapsed:.3f}s")
    print(f"  raw solutions   : {n_raw}")
    if unique:
        seen: set[tuple] = set()
        deduped = [s for s in state.solutions
                   if (k := canonical_tiling(s, n)) not in seen
                   and not seen.add(k)]  # type: ignore[func-returns-value]
        print(f"  unique solutions: {len(deduped)}")
    print(f"  nodes visited   : {state.nodes_visited}")
    print(f"  backtracks      : {state.backtracks}")

    if state.solutions:
        print(f"\nFirst solution (ASCII):\n")
        print(ascii_solution(n, state.solutions[0]))

    if viz:
        viz.finalize()

    return state


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Brute-force L-piece tiling of an n×n grid's edges."
    )
    parser.add_argument("--n", type=int, default=3,
                        help="Grid size (default: 3)")
    parser.add_argument("--perimeter", action="store_true",
                        help="Tile only the outer boundary")
    parser.add_argument("--open", type=str, default=None, metavar="SIDES",
                        dest="open_sides",
                        help="Remove boundary sides before searching. "
                             "Any combo of t/b/l/r, e.g. 'tl' removes top+left "
                             "(leaves 2n² edges when two sides given)")
    parser.add_argument("--max-sol", type=int, default=0,
                        dest="max_sol",
                        help="Stop after K solutions; 0 = find all (default: 0)")
    parser.add_argument("--unique", action="store_true",
                        help="Show only one solution per rotation/reflection class")
    parser.add_argument("--no-viz", action="store_true",
                        help="Disable matplotlib visualisation")
    parser.add_argument("--live-interval", type=int, default=200,
                        dest="live_interval",
                        help="Refresh live view every N nodes (default: 200)")
    args = parser.parse_args()

    run(
        n=args.n,
        use_perimeter=args.perimeter,
        open_sides=args.open_sides,
        max_solutions=args.max_sol,
        unique=args.unique,
        visualize=not args.no_viz,
        live_interval=args.live_interval,
    )
