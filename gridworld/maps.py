"""按实验配置生成静态地图。坐标顺序为 (行, 列)，左上角为 (0, 0)。"""
import json
from collections import deque
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import MappingProxyType

State = tuple[int, int]
ACTIONS = ("up", "right", "down", "left")
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "gridworld.json"


def load_config(path=DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class GridMap:
    size: int
    layout: str
    walls: frozenset[State]

    @property
    def start(self) -> State:
        return self.size - 1, 0

    @property
    def goal(self) -> State:
        return 0, self.size - 1

    @cached_property
    def moves(self):
        """几何邻接表，按上、右、下、左排列。撞墙或越界指向自己。"""
        cells = {(r, c) for r in range(self.size) for c in range(self.size)} - self.walls
        table = {}
        for r, c in sorted(cells):
            neighbors = ((r + dr, c + dc) for dr, dc in DELTAS)
            table[r, c] = tuple(dest if dest in cells else (r, c) for dest in neighbors)
        return MappingProxyType(table)

    def wall_mask(self, state: State) -> int:
        """第 0 至 3 位分别表示上、右、下、左是否被阻挡。"""
        return sum(1 << a for a, dest in enumerate(self.moves[state]) if dest == state)


def build_map(size: int, layout: str, *, config: dict | None = None) -> GridMap:
    """将母图的每个格子扩成 k×k 块，运动步长仍然为一格。"""
    g = (load_config() if config is None else config)["grid"]
    if (g["start"], g["goal"]) != ("bottom_left", "top_right"):
        raise ValueError("仅支持左下角出发、右上角结束")
    base, height, columns = g["base_size"], g["gap_height"], g["wall_columns"]
    if type(base) is not int or base < 2 or type(size) is not int or size < base:
        raise ValueError("地图边长无效")
    scale, rem = divmod(size, base)
    if rem or scale not in g["scales"]:
        raise ValueError(f"配置未定义 {size}×{size} 的地图")
    matches = [item for item in g["layouts"] if item["id"] == layout]
    if len(matches) != 1:
        raise ValueError(f"未知或重复的布局 {layout!r}")
    tops = matches[0]["gap_starts"]
    if len(tops) != len(columns) or len(set(columns)) != len(columns):
        raise ValueError("每道墙必须有唯一的列和对应的开口")
    if type(height) is not int or not 0 < height < base:
        raise ValueError("开口高度无效")

    walls = set()
    for col, top in zip(columns, tops):
        if type(col) is not int or not 0 < col < base - 1:
            raise ValueError("墙必须位于地图内部")
        if type(top) is not int or not 0 <= top <= base - height:
            raise ValueError("开口超出地图")
        for r in range(size):
            if not top <= r // scale < top + height:
                walls.update((r, c) for c in range(col * scale, (col + 1) * scale))
    grid = GridMap(size, layout, frozenset(walls))
    if len(_parents(grid, grid.start)) != len(grid.moves):
        raise ValueError("存在从起点无法到达的可通行格")
    return grid


def _parents(grid: GridMap, source: State) -> dict:
    parents = {source: None}
    queue = deque([source])
    while queue:
        here = queue.popleft()
        for dest in grid.moves[here]:
            if dest not in parents:
                parents[dest] = here
                queue.append(dest)
    return parents


def shortest_path(grid: GridMap, source: State | None = None) -> list[State]:
    """无偏移的 BFS 路线，含起点和终点，仅用于地图校验和演示。"""
    source = grid.start if source is None else source
    if source not in grid.moves:
        raise ValueError("起点必须是可通行格")
    parents = _parents(grid, source)
    if grid.goal not in parents:
        raise ValueError("终点不可达")
    path = [grid.goal]
    while path[-1] != source:
        path.append(parents[path[-1]])
    return path[::-1]
