"""
Brute-force L-piece tiling search with visualization.

Problem:
    Fill every edge of a cols×rows grid with 2×1 L-shaped pieces.
    Each piece covers exactly 3 unit edges:
      - a "long arm" of 2 collinear edges
      - a "short arm" of 1 perpendicular edge attached at either endpoint

    Pieces may be in any orientation and may be flipped.

Coordinate convention:
    H(x, y)  — horizontal edge from (x, y) to (x+1, y)
    V(x, y)  — vertical   edge from (x, y) to (x, y+1)
    Origin at top-left; y increases downward.

    A cols×rows grid has:
        Horizontal: (rows+1) × cols  edges
        Vertical:   (cols+1) × rows  edges
        Total:      cols*(rows+1) + rows*(cols+1) edges

Usage:
    python brutesearch.py [--size CxR] [--perimeter] [--open SIDES]
                          [--max-sol K] [--unique] [--no-viz]

Examples:
    python brutesearch.py --size 3            # 3×3 square
    python brutesearch.py --size 6x8 --open tl
    python brutesearch.py --size 6 --unique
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

def build_full_grid_edges(cols: int, rows: int) -> frozenset[Edge]:
    """All cols*(rows+1) + rows*(cols+1) unit edges."""
    edges: set[Edge] = set()
    for y in range(rows + 1):
        for x in range(cols):
            edges.add(Edge(x, y, 'H'))
    for x in range(cols + 1):
        for y in range(rows):
            edges.add(Edge(x, y, 'V'))
    return frozenset(edges)


def build_perimeter_edges(cols: int, rows: int) -> frozenset[Edge]:
    """2*(cols+rows) outer boundary edges."""
    edges: set[Edge] = set()
    for x in range(cols):
        edges.add(Edge(x, 0, 'H'))      # top
        edges.add(Edge(x, rows, 'H'))   # bottom
    for y in range(rows):
        edges.add(Edge(0, y, 'V'))      # left
        edges.add(Edge(cols, y, 'V'))   # right
    return frozenset(edges)


def build_open_grid_edges(cols: int, rows: int, open_sides: str) -> frozenset[Edge]:
    """
    Full grid with specified outer boundary sides removed.

    open_sides: any combination of 't' 'b' 'l' 'r'.
        't' — remove top    boundary (cols H-edges at y=0)
        'b' — remove bottom boundary (cols H-edges at y=rows)
        'l' — remove left   boundary (rows V-edges at x=0)
        'r' — remove right  boundary (rows V-edges at x=cols)
    """
    edges: set[Edge] = set(build_full_grid_edges(cols, rows))
    if 't' in open_sides:
        for x in range(cols): edges.discard(Edge(x, 0, 'H'))
    if 'b' in open_sides:
        for x in range(cols): edges.discard(Edge(x, rows, 'H'))
    if 'l' in open_sides:
        for y in range(rows): edges.discard(Edge(0, y, 'V'))
    if 'r' in open_sides:
        for y in range(rows): edges.discard(Edge(cols, y, 'V'))
    return frozenset(edges)


# ─── L-Piece Generation ───────────────────────────────────────────────────────

def generate_l_pieces(edge_set: frozenset[Edge]) -> list[LPiece]:
    """
    Return all valid L-piece placements whose three edges are all in edge_set.

    For every pair of adjacent collinear edges (the "long arm") we try the
    four possible positions for the perpendicular "short arm".
    Each placement is stored as a frozenset so duplicates collapse automatically.
    """
    raw: set[LPiece] = set()

    for e1 in edge_set:
        if e1.kind == 'H':
            e2 = Edge(e1.x + 1, e1.y, 'H')
            if e2 not in edge_set:
                continue
            for vy in (e1.y - 1, e1.y):
                e3 = Edge(e1.x, vy, 'V')
                if e3 in edge_set:
                    raw.add(frozenset({e1, e2, e3}))
            for vy in (e1.y - 1, e1.y):
                e3 = Edge(e1.x + 2, vy, 'V')
                if e3 in edge_set:
                    raw.add(frozenset({e1, e2, e3}))

        else:  # e1.kind == 'V'
            e2 = Edge(e1.x, e1.y + 1, 'V')
            if e2 not in edge_set:
                continue
            for hx in (e1.x - 1, e1.x):
                e3 = Edge(hx, e1.y, 'H')
                if e3 in edge_set:
                    raw.add(frozenset({e1, e2, e3}))
            for hx in (e1.x - 1, e1.x):
                e3 = Edge(hx, e1.y + 2, 'H')
                if e3 in edge_set:
                    raw.add(frozenset({e1, e2, e3}))

    return list(raw)


# ─── Search State ─────────────────────────────────────────────────────────────

class SearchState:
    """Mutable state threaded through the backtracking search."""

    def __init__(self, cols: int, rows: int, *,
                 use_perimeter: bool = False,
                 open_sides: Optional[str] = None):
        self.cols = cols
        self.rows = rows
        if open_sides:
            self.all_edges: frozenset[Edge] = build_open_grid_edges(cols, rows, open_sides)
        elif use_perimeter:
            self.all_edges = build_perimeter_edges(cols, rows)
        else:
            self.all_edges = build_full_grid_edges(cols, rows)
        self.uncovered: set[Edge] = set(self.all_edges)

        self.placed: list[tuple[LPiece, int]] = []
        self.solutions: list[list[LPiece]] = []
        self.nodes_visited: int = 0
        self.backtracks: int = 0

        self.candidate_pieces: list[LPiece] = generate_l_pieces(self.all_edges)
        self.edge_to_pieces: dict[Edge, list[LPiece]] = {
            e: [] for e in self.all_edges
        }
        for piece in self.candidate_pieces:
            for edge in piece:
                self.edge_to_pieces[edge].append(piece)

    @property
    def size_label(self) -> str:
        if self.cols == self.rows:
            return f"{self.cols}×{self.rows}"
        return f"{self.cols}×{self.rows}"

    def first_uncovered(self) -> Optional[Edge]:
        if not self.uncovered:
            return None
        return min(
            self.uncovered,
            key=lambda e: len([p for p in self.edge_to_pieces[e]
                                if p <= self.uncovered])
        )

    def can_place(self, piece: LPiece) -> bool:
        return piece <= self.uncovered

    def place(self, piece: LPiece) -> int:
        color_idx = len(self.placed)
        self.uncovered -= piece
        self.placed.append((piece, color_idx))
        return color_idx

    def unplace(self) -> LPiece:
        piece, _ = self.placed.pop()
        self.uncovered |= piece
        return piece

    def summary(self) -> str:
        total = len(self.all_edges)
        covered = total - len(self.uncovered)
        return (
            f"size={self.size_label}  edges={total}  covered={covered}  "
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

    target = state.first_uncovered()
    if target is None:
        solution = [p for p, _ in state.placed]
        state.solutions.append(solution[:])
        if on_solution:
            on_solution(state)
        return 1

    if max_solutions and len(state.solutions) >= max_solutions:
        return 0

    count = 0
    candidates = [p for p in state.edge_to_pieces[target] if state.can_place(p)]

    if not candidates:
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

def ascii_solution(cols: int, rows: int, pieces: list[LPiece]) -> str:
    """Render a tiling as ASCII art."""
    edge_label: dict[Edge, str] = {}
    for i, piece in enumerate(pieces):
        label = f"{i:X}"
        for e in piece:
            edge_label[e] = label

    lines = []
    for y in range(rows + 1):
        h_row = "+"
        for x in range(cols):
            e = Edge(x, y, 'H')
            lbl = edge_label.get(e, '.')
            h_row += f"-{lbl}-+"
        lines.append(h_row)

        if y < rows:
            v_row = ""
            for x in range(cols + 1):
                e = Edge(x, y, 'V')
                lbl = edge_label.get(e, ' ')
                v_row += lbl + "   "
            lines.append(v_row.rstrip())

    return "\n".join(lines)


# ─── Symmetry / Deduplication ────────────────────────────────────────────────

# D4 symmetries (square grids only): (x, y, cols, rows) → (x', y')
_D4: list[Callable[[int, int, int, int], tuple[int, int]]] = [
    lambda x, y, c, r: (x,         y    ),   # identity
    lambda x, y, c, r: (c - y,     x    ),   # 90° CW
    lambda x, y, c, r: (c - x,     r - y),   # 180°
    lambda x, y, c, r: (y,         r - x),   # 270° CW
    lambda x, y, c, r: (c - x,     y    ),   # flip horizontal
    lambda x, y, c, r: (x,         r - y),   # flip vertical
    lambda x, y, c, r: (y,         x    ),   # flip main diagonal
    lambda x, y, c, r: (c - y,     r - x),   # flip anti-diagonal
]

# D2 symmetries (rectangular grids): identity, 180°, flip-H, flip-V
_D2: list[Callable[[int, int, int, int], tuple[int, int]]] = [
    lambda x, y, c, r: (x,         y    ),   # identity
    lambda x, y, c, r: (c - x,     r - y),   # 180°
    lambda x, y, c, r: (c - x,     y    ),   # flip horizontal
    lambda x, y, c, r: (x,         r - y),   # flip vertical
]


def _transform_edge(
    e: Edge,
    sym: Callable[[int, int, int, int], tuple[int, int]],
    cols: int,
    rows: int,
) -> Edge:
    """Apply a vertex transform to an edge and return the canonical Edge."""
    x1, y1 = sym(e.x, e.y, cols, rows)
    x2, y2 = sym(e.x + (1 if e.kind == 'H' else 0),
                 e.y + (1 if e.kind == 'V' else 0), cols, rows)
    if x1 == x2:
        return Edge(x1, min(y1, y2), 'V')
    return Edge(min(x1, x2), y1, 'H')


def canonical_tiling(pieces: list[LPiece], cols: int, rows: int) -> tuple:
    """
    Canonical key for a tiling, identical for all symmetric equivalents.
    Uses D4 (8 symmetries) for square grids, D2 (4 symmetries) for rectangular.
    """
    group = _D4 if cols == rows else _D2
    best: Optional[tuple] = None
    for sym in group:
        key = tuple(sorted(
            tuple(sorted(_transform_edge(e, sym, cols, rows) for e in piece))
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
    Draw one L-piece with inset gaps at free endpoints and rounded caps.
    """
    degree: dict[tuple, int] = {}
    for e in piece:
        for p in e.endpoints():
            degree[p] = degree.get(p, 0) + 1

    for e in piece:
        (sx, sy), (ex, ey) = e.endpoints()
        dx, dy = ex - sx, ey - sy

        if degree[(sx, sy)] == 1:
            sx += dx * _INSET
            sy += dy * _INSET
        if degree[(ex, ey)] == 1:
            ex -= dx * _INSET
            ey -= dy * _INSET

        ax.plot([sx, ex], [sy, ey], "-", color=color, lw=_LW,
                solid_capstyle="round", zorder=3)


def _setup_ax(ax, cols: int, rows: int, title: str) -> None:
    """Common axis setup for every grid frame."""
    ax.clear()
    ax.set_xlim(-0.3, cols + 0.3)
    ax.set_ylim(-0.3, rows + 0.3)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9, pad=4)
    ax.axis("off")
    ax.invert_yaxis()
    for xi in range(cols + 1):
        for yi in range(rows + 1):
            ax.plot(xi, yi, "o", color="#cccccc", markersize=3, zorder=1)


def _draw_solution(ax, cols: int, rows: int,
                   pieces: list[LPiece], title: str = "") -> None:
    """Draw a complete tiling onto ax."""
    _setup_ax(ax, cols, rows, title)
    colors = _make_colors(max(len(pieces), 1))
    for i, piece in enumerate(pieces):
        _draw_piece(ax, piece, colors[i % len(colors)])


def _draw_live(ax, cols: int, rows: int,
               placed: list[tuple[LPiece, int]],
               uncovered: set[Edge], title: str = "") -> None:
    """Draw the current partial search state onto ax."""
    _setup_ax(ax, cols, rows, title)
    colors = _make_colors(max(len(placed), 1))
    for e in uncovered:
        xs, ys = zip(*e.endpoints())
        ax.plot(xs, ys, "-", color="#bbbbbb", lw=1.5, zorder=2)
    for i, (piece, _) in enumerate(placed):
        _draw_piece(ax, piece, colors[i % len(colors)])


class Visualizer:
    """
    Two-window matplotlib visualiser with paginated solution browser.
    """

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
        self._seen_keys: set[tuple] = set()
        self._page = 0

        label = state.size_label

        # ── Window 1: live search ─────────────────────────────────────────
        self.fig_live, self.ax_live = plt.subplots(figsize=(5, 5))
        self.fig_live.suptitle(f"Live search  —  {label} grid", fontsize=11)

        # ── Window 2: solutions browser ───────────────────────────────────
        self.fig_sol = plt.figure(figsize=(11, 8))
        self.fig_sol.suptitle(
            f"Solutions  —  {label} grid"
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
        cols, rows = self.state.cols, self.state.rows
        for slot, ax in enumerate(self.sol_axes):
            idx = start + slot
            if idx < len(self._solutions):
                _draw_solution(
                    ax, cols, rows,
                    self._solutions[idx],
                    title=f"solution {idx + 1}",
                )
            else:
                ax.clear()
                ax.axis("off")
        self._refresh_info()
        self.fig_sol.canvas.draw_idle()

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

    def on_step(self, state: SearchState) -> None:
        if state.nodes_visited % self.live_interval != 0:
            return
        _draw_live(
            self.ax_live, state.cols, state.rows, state.placed,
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
            key = canonical_tiling(sol, state.cols, state.rows)
            if key in self._seen_keys:
                return
            self._seen_keys.add(key)

        self._solutions.append(sol)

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
            self.ax_live, self.state.cols, self.state.rows, [],
            set(self.state.all_edges),
            title=f"Search complete  —  {n_unique} solution(s)",
        )
        self.fig_live.canvas.draw_idle()
        self._redraw_page()
        self._plt.show()


# ─── Entry Point ──────────────────────────────────────────────────────────────

def run(
    cols: int = 3,
    rows: Optional[int] = None,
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
        cols:          Grid width (number of cells horizontally).
        rows:          Grid height (defaults to cols for a square grid).
        use_perimeter: If True, tile only the outer boundary edges.
        open_sides:    Remove outer boundary sides ('t','b','l','r' combo).
        max_solutions: Stop after this many tilings (0 = find all).
        unique:        Show only one representative per symmetry class.
        visualize:     Show matplotlib visualisation.
        live_interval: Refresh live view every N nodes.

    Returns:
        The final SearchState (contains all raw solutions, counters, etc.).
    """
    if rows is None:
        rows = cols

    state = SearchState(cols, rows, use_perimeter=use_perimeter,
                        open_sides=open_sides)

    if open_sides:
        mode = f"open-{''.join(sorted(open_sides))}"
    elif use_perimeter:
        mode = "perimeter"
    else:
        mode = "full grid"

    total = len(state.all_edges)
    needed = total // 3

    print(f"\nSearching {state.size_label} {mode} for L-piece tilings")
    print(f"  edges          : {total}")
    print(f"  pieces needed  : {needed}  ({total} / 3)")
    print(f"  candidate moves: {len(state.candidate_pieces)}")
    if unique:
        sym = "D4 (square)" if cols == rows else "D2 (rectangle)"
        print(f"  dedup mode     : unique up to symmetry ({sym})")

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
                   if (k := canonical_tiling(s, cols, rows)) not in seen
                   and not seen.add(k)]  # type: ignore[func-returns-value]
        print(f"  unique solutions: {len(deduped)}")
    print(f"  nodes visited   : {state.nodes_visited}")
    print(f"  backtracks      : {state.backtracks}")

    if state.solutions:
        print(f"\nFirst solution (ASCII):\n")
        print(ascii_solution(cols, rows, state.solutions[0]))

    if viz:
        viz.finalize()

    return state


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _parse_size(s: str) -> tuple[int, int]:
    """Parse '3' (square) or '6x8' (cols×rows)."""
    if 'x' in s:
        parts = s.split('x', 1)
        return int(parts[0]), int(parts[1])
    n = int(s)
    return n, n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Brute-force L-piece tiling of a grid's edges."
    )
    parser.add_argument("--size", type=str, default="3",
                        help="Grid size: N (square) or CxR (e.g. 6x8). Default: 3")
    parser.add_argument("--perimeter", action="store_true",
                        help="Tile only the outer boundary")
    parser.add_argument("--open", type=str, default=None, metavar="SIDES",
                        dest="open_sides",
                        help="Remove boundary sides: any combo of t/b/l/r "
                             "(e.g. 'tl' removes top+left)")
    parser.add_argument("--max-sol", type=int, default=0,
                        dest="max_sol",
                        help="Stop after K solutions; 0 = find all (default: 0)")
    parser.add_argument("--unique", action="store_true",
                        help="Show only one solution per symmetry class")
    parser.add_argument("--no-viz", action="store_true",
                        help="Disable matplotlib visualisation")
    parser.add_argument("--live-interval", type=int, default=200,
                        dest="live_interval",
                        help="Refresh live view every N nodes (default: 200)")
    args = parser.parse_args()

    c, r = _parse_size(args.size)

    run(
        cols=c,
        rows=r,
        use_perimeter=args.perimeter,
        open_sides=args.open_sides,
        max_solutions=args.max_sol,
        unique=args.unique,
        visualize=not args.no_viz,
        live_interval=args.live_interval,
    )
