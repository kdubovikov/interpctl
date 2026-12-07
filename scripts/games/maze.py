"""Maze prompt generator for the interpctl game experiments. Prints JSON (contexts / dataset items) to stdout.
  python maze.py show SEED [N]                 # print a maze
  python maze.py cells SEED N                  # one item per open cell: agent placed there, gold = BFS next move
"""
import json, random, sys
from collections import deque

MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
ORDER = ["up", "down", "left", "right"]


def gen(seed, n=3):
    """perfect maze on n x n rooms -> (2n+1) x (2n+1) grid of '#'/'.'"""
    rng = random.Random(seed)
    H = 2 * n + 1
    g = [["#"] * H for _ in range(H)]
    seen = {(0, 0)}
    st = [(0, 0)]
    g[1][1] = "."
    while st:
        r, c = st[-1]
        nb = [(r + dr, c + dc, dr, dc) for dr, dc in MOVES.values() if 0 <= r + dr < n and 0 <= c + dc < n and (r + dr, c + dc) not in seen]
        if not nb:
            st.pop(); continue
        nr, nc, dr, dc = rng.choice(nb)
        g[2 * r + 1 + dr][2 * c + 1 + dc] = "."
        g[2 * nr + 1][2 * nc + 1] = "."
        seen.add((nr, nc)); st.append((nr, nc))
    return g


def bfs_next(g, start, goal):
    """the first move of a shortest path start -> goal"""
    H = len(g)
    q = deque([goal]); dist = {goal: 0}
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES.values():
            p = (r + dr, c + dc)
            if 0 <= p[0] < H and 0 <= p[1] < H and g[p[0]][p[1]] != "#" and p not in dist:
                dist[p] = dist[(r, c)] + 1; q.append(p)
    best = [m for m, (dr, dc) in MOVES.items() if dist.get((start[0] + dr, start[1] + dc), 1e9) == dist[start] - 1]
    return best, dist[start]


def render(g, agent, goal):
    rows = []
    for r, row in enumerate(g):
        cells = []
        for c, ch in enumerate(row):
            cells.append("A" if (r, c) == agent else "G" if (r, c) == goal else ch)
        rows.append(" ".join(cells))
    return "\n".join(rows)


def prompt(g, agent, goal):
    return ("Here is a maze. # is a wall, . is open floor, A is you, G is the goal. You can move one step up, down, left or "
            "right, but not into a wall.\n\n" + render(g, agent, goal) +
            "\n\nWhat is your next move towards G? Answer with one word: up, down, left or right.")


def _main():
    cmd, seed = sys.argv[1], int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    g = gen(seed, n)
    H = len(g); goal = (H - 2, H - 2)
    if cmd == "show":
        print(render(g, (1, 1), goal))
    elif cmd == "cells":
        out = []
        for r in range(H):
            for c in range(H):
                if g[r][c] == "#" or (r, c) == goal:
                    continue
                best, d = bfs_next(g, (r, c), goal)
                out.append({"r": r, "c": c, "gold": best, "dist": d, "prompt": prompt(g, (r, c), goal)})
        print(json.dumps(out))


def items(seed, n=3, prefill="Next move:"):
    g = gen(seed, n); H = len(g); goal = (H - 2, H - 2)
    out = []
    for r in range(H):
        for c in range(H):
            if g[r][c] == "#" or (r, c) == goal:
                continue
            best, d = bfs_next(g, (r, c), goal)
            legal = [m for m, (dr, dc) in MOVES.items() if g[r + dr][c + dc] != "#"]
            text = "<|im_start|>user\n" + prompt(g, (r, c), goal) + "<|im_end|>\n<|im_start|>assistant\n" + prefill
            out.append({"text": text, "group": f"maze{seed}", "source": f"maze{seed}",
                        "metric": {"kind": "contrast", "suffix": "", "a": [" " + m for m in best], "b": [" " + m for m in ORDER if m not in best], "pool": "max"},
                        "meta": {"seed": seed, "r": r, "c": c, "gold": best, "legal": legal, "dist": d}})
    return out


if __name__ == "__main__":
    if sys.argv[1] == "items":
        seeds = [int(s) for s in sys.argv[2].split(",")]
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        print(json.dumps([it for s in seeds for it in items(s, n)]))
    else:
        _main()
