"""Tools for the notebook Lab_01_Explore_and_Build_an_Agent: the campus, the pictures, the simulation and the checks.

Keep this file in the same folder as the notebook. You do not need to read it or to change it.
It is written by a script of the course, so changes are lost when the labs are built again.
"""
import base64
import html
import inspect
import io
import random
import textwrap
import tokenize
import uuid
import zlib
from collections import Counter
from dataclasses import dataclass

from IPython.display import HTML, display

# ------------------------------------------------------------------ the campus
# The rules, the points and the maps are the ones of Simulation 4 in the lecture slides.
MOVES = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
NAMES = {"N": "north", "E": "east", "S": "south", "W": "west"}
SIGNS = {".": "free", "#": "wall", "?": "glass wall, not seen by the sensors", "~": "hazard", "o": "coin", "S": "start", "G": "goal"}
COIN, GOAL, BUMP, HAZARD, FALL = 15, 50, 5, 4, 20

MAPS = {
    "trap": """
..........
...###....
.....#....
.S...#..G.
.....#....
...###....
..........""",
    "coins": """
....o.....
..........
...#..#...
S..#..#..G
...#..#...
..........
.......o..""",
    "hazard": """
..........
..........
...####...
S...~~...G
...####...
..........
..........""",
    "maze": """
S#...#o...
.#.#.#....
.#.#.#.##.
.#.#.#.#..
...#.#.#..
...#..~#..
..o#~..#.G""",
    "open": """
S.........
........o.
....#.....
....#.....
....#..~..
..o...~...
.........G""",
}


def next_square(square, direction):
    """The square you reach when you go one step in this direction."""
    return square[0] + MOVES[direction][0], square[1] + MOVES[direction][1]


def distance(a, b):
    """Steps between two squares if nothing were in the way."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def towards(square, goal):
    """All four directions, the most promising first: straight at the goal, then its second direction, then clockwise."""
    dx, dy = goal[0] - square[0], goal[1] - square[1]
    across, down = ("E" if dx > 0 else "W" if dx < 0 else None), ("S" if dy > 0 else "N" if dy < 0 else None)
    first, second = (across, down) if abs(dx) >= abs(dy) else (down, across)
    first = first or "N"
    turn = "NESW"
    order = [first, second] + [turn[(turn.index(first) + i) % 4] for i in (1, 2, 3)]
    return list(dict.fromkeys(d for d in order if d))


@dataclass(frozen=True)
class Percept:
    """What the robot knows from its sensors at this moment."""
    place: tuple          # (column, row) of the robot
    goal: tuple           # the address of the delivery
    free: tuple           # directions that look open
    coins: tuple = ()     # directions with a coin on the next square
    hazards: tuple = ()   # directions with a hazard on the next square
    bump: bool = False    # did the last move hit something?
    taken: frozenset = frozenset()   # coins it already has
    view: object = None   # the squares it can see now

    def __repr__(self):
        return f"Percept(place={self.place}, goal={self.goal}, free={self.free}, coins={self.coins}, hazards={self.hazards}, bump={self.bump})"


class Map:
    """The robot's own map. It is not the campus: it holds only what the robot has seen."""

    def __init__(self, size=(10, 7), walls=(), hazards=(), coins=(), seen=()):
        self.size, self.walls, self.hazards, self.coins, self.seen = size, set(walls), set(hazards), set(coins), set(seen)

    def add(self, percept):
        """Put everything the robot sees now on the map."""
        view = percept.view
        self.walls |= view.walls
        self.hazards |= view.hazards
        self.coins = (self.coins | view.coins) - percept.taken
        self.seen |= view.seen


class Campus:
    """The environment. A robot may ask for a percept and do an action, nothing else."""

    def __init__(self, map="trap", cost=1, slip=0.0, sees="map", seed=1, limit=60):
        rows = [row for row in MAPS.get(map, map).strip("\n").split("\n")]
        if len({len(row) for row in rows}) != 1:
            raise ValueError("every row of the map needs the same number of signs")
        signs = {(x, y): sign for y, row in enumerate(rows) for x, sign in enumerate(row)}
        strange = sorted({s for s in signs.values() if s not in SIGNS})
        if strange or list(signs.values()).count("S") != 1 or list(signs.values()).count("G") != 1:
            raise ValueError(f"a map has one S, one G and the signs . # ~ o ? only{', but here is ' + str(strange) if strange else ''}")
        pick = lambda sign: {sq for sq, s in signs.items() if s == sign}
        self.size = (len(rows[0]), len(rows))
        self.walls, self.glass, self.hazards, self.all_coins = pick("#"), pick("?"), pick("~"), pick("o")
        (self.start,), (self.goal,) = pick("S"), pick("G")
        self.cost, self.slip, self.sees, self.limit = cost, slip, sees, limit
        self._random = random.Random(seed)
        self.place, self.taken, self.bumped = self.start, frozenset(), False
        self.score = self.steps = self.bumps = self.hazards_hit = self.falls = 0
        self.reached = self.finished = False
        self.history = []          # (percept, action, what happened) for every step

    @property
    def coins(self):
        return len(self.taken)

    def inside(self, square):
        return 0 <= square[0] < self.size[0] and 0 <= square[1] < self.size[1]

    def _view(self):
        w, h = self.size
        x, y = self.place
        seen = ({(i, j) for i in range(w) for j in range(h)} if self.sees == "map"
                else {(i, j) for i in (x - 1, x, x + 1) for j in (y - 1, y, y + 1) if self.inside((i, j))})
        return Map(self.size, self.walls & seen, self.hazards & seen, (self.all_coins - self.taken) & seen, seen)

    def percept(self):
        around = {d: next_square(self.place, d) for d in MOVES}
        return Percept(self.place, self.goal,
                       tuple(d for d, sq in around.items() if self.inside(sq) and sq not in self.walls),
                       tuple(d for d, sq in around.items() if sq in self.all_coins - self.taken),
                       tuple(d for d, sq in around.items() if sq in self.hazards), self.bumped, self.taken, self._view())

    def do(self, action):
        """Carry out one action and return the points for it."""
        if action not in MOVES and action != "STOP":
            raise ValueError(f"{action!r} is not an action. The actions are N, E, S, W and STOP. Did you replace every ... ?")
        if self.finished:
            return 0
        before, points, events = self.percept(), -self.cost, []
        slips, side, falls = self._random.random(), self._random.random(), self._random.random()
        way = action
        if action in MOVES and slips < self.slip:
            way = ("E", "W")[side >= .5] if action in "NS" else ("N", "S")[side >= .5]
            events.append("slip")
        self.bumped = False
        if way in MOVES:
            square = next_square(self.place, way)
            if not self.inside(square) or square in self.walls | self.glass:
                points -= BUMP
                self.bumps += 1
                self.bumped = True
                events.append("bump")
            else:
                self.place = square
                if square in self.hazards:
                    points -= HAZARD
                    self.hazards_hit += 1
                    events.append("hazard")
                    if falls < min(.9, 2 * self.slip):
                        points -= FALL
                        self.falls += 1
                        events.append("fall")
                if square in self.all_coins - self.taken:
                    points += COIN
                    self.taken |= {square}
                    events.append("coin")
                if square == self.goal:
                    points += GOAL
                    self.reached = True
                    events.append("goal")
        self.steps += 1
        self.score += points
        self.history.append((before, action, way, events))
        self.finished = self.reached or action == "STOP" or self.steps >= self.limit
        return points

    def trace(self, lines=8):
        """Print the first steps: percept, action, result."""
        for i, (p, action, _, events) in enumerate(self.history[:lines], 1):
            print(f"{i:>3}.  at {p.place}  free: {' '.join(p.free):<8} ->  {action:<5} {', '.join(events)}")
        if len(self.history) > lines:
            print(f"     ... and {len(self.history) - lines} more steps")


# ------------------------------------------------------------------ ready-made thinking (Chapter 3 explains how search works)
def cheapest_path(map, start, goal, price=lambda square: 1):
    """The cheapest way as a list of directions. price(square) says what one square costs. Unknown squares count as free."""
    w, h = map.size
    best, before, done = {start: 0}, {}, set()
    while True:
        open_squares = [s for s in best if s not in done]
        if not open_squares:
            return []
        here = min(open_squares, key=lambda s: (best[s], s[1] * w + s[0]))
        if here == goal:
            break
        done.add(here)
        for d in MOVES:
            there = next_square(here, d)
            if not (0 <= there[0] < w and 0 <= there[1] < h) or there in map.walls:
                continue
            total = best[here] + price(there)
            if total < best.get(there, float("inf")):
                best[there], before[there] = total, (here, d)
    way = []
    while here != start:
        here, d = before[here]
        way.append(d)
    return way[::-1]


def shortest_path(map, start, goal):
    """The way with the fewest steps, as a list of directions (breadth-first search)."""
    w, h = map.size
    before, queue = {start: None}, [start]
    for here in queue:
        if here == goal:
            way = []
            while before[here]:
                here, d = before[here]
                way.append(d)
            return way[::-1]
        for d in MOVES:
            there = next_square(here, d)
            if 0 <= there[0] < w and 0 <= there[1] < h and there not in before and there not in map.walls:
                before[there] = (here, d)
                queue.append(there)
    return []


@dataclass
class Plan:
    stops: tuple    # the coins it visits on the way
    value: float    # points it will collect: 50 for the goal, 15 for each coin
    cost: float     # points it expects to pay: steps and hazards
    path: list      # directions


def make_plans(map, percept, cost=1, slip=0.0):
    """Every plan worth a thought: go straight to the goal, or visit some coins first."""
    step, danger = cost / (1 - slip), HAZARD + FALL * min(.9, 2 * slip)
    price = lambda square: step + (danger if square in map.hazards else 0)
    coins, ways, plans = sorted(map.coins)[:4], {}, []

    def way(a, b):
        if (a, b) not in ways:
            path, here, total = cheapest_path(map, a, b, price), a, 0
            for d in path:
                here = next_square(here, d)
                total += price(here)
            ways[a, b] = (path, total) if path or a == b else None
        return ways[a, b]

    def build(stops, left):
        points = [percept.place, *stops, percept.goal]
        legs = [way(a, b) for a, b in zip(points, points[1:])]
        if all(legs):
            plans.append(Plan(tuple(stops), GOAL + COIN * len(stops), sum(c for _, c in legs), [d for p, _ in legs for d in p]))
        for i, coin in enumerate(left):
            build([*stops, coin], left[:i] + left[i + 1:])

    build([], coins)
    return plans


# ------------------------------------------------------------------ pictures
INK, SOFT, RULE, TEAL, RED, AMBER = "#1c2b4b", "#5c6c86", "#d5deea", "#0d8b8f", "#cb3347", "#b26a00"
FACE = "font-family:Segoe UI,Roboto,Noto Sans,system-ui,sans-serif"
COLOURS = {"reflex": ("R", "#e4572e"), "model": ("M", "#8e5bd8"), "memory": ("M", "#8e5bd8"), "goal": ("G", "#2f7fd6"), "utility": ("U", "#0f9d76"), "learn": ("L", "#c98a06")}
_esc = lambda text: html.escape(str(text), quote=True)


def _card(inner, title="", width=760):
    head = f"<div style='font-size:17px;font-weight:700;margin:0 0 8px'>{title}</div>" if title else ""
    display(HTML(f"<div style=\"{FACE};box-sizing:border-box;max-width:{width}px;color:{INK};background:#f4f7fb;border:1px solid {RULE};border-radius:14px;padding:14px 18px;margin:6px 0;line-height:1.45;font-size:15px\">{head}{inner}</div>"))


# The drawings are the ones of the simulations in the slides. One square is 44 units wide.
S = 44


def _robot(letter, colour, turns="", run=""):
    """The wheeled robot of Simulation 4, seen from above. It faces the way it goes."""
    r = 13
    body = (f"<rect x='{-r * .72:.1f}' y='{-r * 1.18:.1f}' width='{r * 1.44:.1f}' height='{r * .5:.1f}' rx='3' fill='#27365a'/><rect x='{-r * .72:.1f}' y='{r * .68:.1f}' width='{r * 1.44:.1f}' height='{r * .5:.1f}' rx='3' fill='#27365a'/>"
            f"<path d='M{-r} {-r * .6:.1f}Q{-r} {-r * .95:.1f} {-r * .6:.1f} {-r * .95:.1f}H{r * .5:.1f}Q{r * 1.25:.1f} {-r * .8:.1f} {r * 1.25:.1f} 0Q{r * 1.25:.1f} {r * .8:.1f} {r * .5:.1f} {r * .95:.1f}H{-r * .6:.1f}Q{-r} {r * .95:.1f} {-r} {r * .6:.1f}Z' fill='{colour}' stroke='#fff' stroke-width='1.6'/>"
            f"<path d='M{r * .76:.1f} {-r * .5:.1f}Q{r * 1.08:.1f} 0 {r * .76:.1f} {r * .5:.1f}' fill='none' stroke='#eaf7ff' stroke-width='3' stroke-linecap='round'/>")
    last = turns.split(";")[-1] if turns else "0"
    spin = f"<animateTransform attributeName='transform' type='rotate' calcMode='discrete' values='{turns}' {run}/>" if turns else ""
    return (f"<ellipse cx='2' cy='4' rx='19' ry='16' fill='#1c2b4b' opacity='.18'/><circle r='18' fill='{colour}' opacity='.2'/><g transform='rotate({last})'>{body}{spin}</g>"
            f"<text x='-1' y='5' text-anchor='middle' font-size='14' font-weight='800' fill='#fff'>{letter}</text>")


def _wall(x, y):
    return (f"<g transform='translate({x} {y})'><rect x='4' y='5' width='42' height='41' rx='4' fill='#1c2b4b' opacity='.16'/><rect x='1' y='24' width='42' height='19' rx='4' fill='#56657f'/><rect x='1' y='-5' width='42' height='35' rx='4' fill='#8b9ab0'/>"
            "<path d='M15 31v11M30 31v11' stroke='#44526b' stroke-width='1.5'/><path d='M5 -1.5H38' stroke='#b4c0d0' stroke-width='2' stroke-linecap='round'/></g>")


def _glass(x, y):
    return (f"<g transform='translate({x} {y})'><rect x='4' y='1' width='36' height='39' rx='3' fill='#a9def0' opacity='.5'/><path d='M10.6 27.3L24.6 7M18.5 32.6L33.4 11.4' stroke='#fff' stroke-width='3' stroke-linecap='round'/>"
            "<rect x='4' y='1' width='36' height='39' rx='3' fill='none' stroke='#c0412b' stroke-width='2' stroke-dasharray='5 4'/></g>")


def _water(x, y):
    return (f"<g transform='translate({x} {y})'><ellipse cx='20' cy='23' rx='16.7' ry='12' fill='#4b9fc9'/><ellipse cx='28' cy='27.3' rx='12' ry='8.8' fill='#4b9fc9'/><ellipse cx='16' cy='19' rx='6.6' ry='2.6' fill='#c6e8f6'/><ellipse cx='29' cy='26.4' rx='4' ry='1.6' fill='#c6e8f6'/></g>")


FLAG = ("<ellipse cx='1' cy='14' rx='10' ry='3.5' fill='#1c2b4b' opacity='.2'/><path d='M-7 14V-15' stroke='#33415f' stroke-width='3' stroke-linecap='round'/><path d='M-6 -15L15 -9L-6 1Z' fill='#1d8a5b'/>"
        "<path d='M0 -12.5l1.4 2.8 3 .4-2.2 2.1.6 3L0 -5.6l-2.8 1.4.6-3-2.2-2.1 3-.4z' fill='#ffe08a'/>")
HOME = "<rect x='-14' y='-12' width='28' height='24' rx='6' fill='none' stroke='#7f8ea6' stroke-width='2' stroke-dasharray='5 4'/><path d='M-7 3V-2L0 -8L7 -2V3Z' fill='#7f8ea6'/>"
MONEY = "<ellipse cx='0' cy='6.5' rx='9' ry='4' fill='#1c2b4b' opacity='.18'/><circle cy='1' r='8.5' fill='#b27a17'/><circle cy='-1' r='8.5' fill='#f4c542'/><circle cy='-1' r='5.6' fill='none' stroke='#d39a1f' stroke-width='1.6'/>"


def board(campus, size=48, letter="", colour=TEAL, speed=.28, fog=None, floor="", robot=True):
    """The campus from above, with a replay of the run. Click the picture to see it again."""
    w, h = campus.size
    n, key = len(campus.history), "b" + uuid.uuid4().hex[:8]
    fog = campus.sees != "map" if fog is None else fog
    run = f"dur='{max(1, n) * speed:.2f}s' begin='0s;{key}.click' fill='freeze'"
    centre = lambda sq: (sq[0] * S + S / 2, sq[1] * S + S / 2)
    put = lambda sq, drawing: "<g transform='translate({:.0f} {:.0f})'>{}</g>".format(*centre(sq), drawing)
    out = [f"<svg id='{key}' width='{w * size}' height='{h * size}' viewBox='0 0 {w * S} {h * S}' style='border-radius:10px;cursor:pointer;max-width:100%;height:auto'>"]
    out += [f"<rect x='{x * S}' y='{y * S}' width='{S}' height='{S}' fill='{'#ebe4d4' if (x + y) % 2 else '#f2ecdf'}'/>" for y in range(h) for x in range(w)]
    out += [_water(x * S, y * S) for x, y in campus.hazards] + [put(campus.start, HOME)]
    got, first_seen = {}, {}
    for i, (p, _, _, events) in enumerate(campus.history):
        for sq in (p.view.seen if p.view else ()):
            first_seen.setdefault(sq, i)
        if "coin" in events:
            got[(campus.history[i + 1][0].place if i + 1 < n else campus.place)] = i + 1
    for sq in campus.all_coins:
        fade = f"<animate attributeName='opacity' calcMode='discrete' values='1;0' keyTimes='0;{got[sq] / n:.4f}' {run}/>" if sq in got else ""
        out.append(put(sq, f"<g opacity='{0 if sq in got else 1}'>{MONEY}{fade}</g>"))
    out += [_wall(x * S, y * S) for x, y in sorted(campus.walls, key=lambda sq: sq[1])] + [_glass(x * S, y * S) for x, y in campus.glass]
    last = campus.percept().view.seen
    if fog:
        cover, hatch = [], []
        for sq in ((x, y) for y in range(h) for x in range(w)):
            seen = first_seen.get(sq, n if sq in last else None)
            if seen == 0 or (seen is not None and not n):
                continue
            fade = f"<animate attributeName='opacity' calcMode='discrete' values='1;0' keyTimes='0;{seen / n:.4f}' {run}/>" if seen else ""
            x, y, veil = sq[0] * S, sq[1] * S, f"<g opacity='{0 if seen is not None else 1}'>"
            cover.append(f"{veil}<rect x='{x}' y='{y - 5}' width='{S + .5}' height='{S + 5.5}' fill='#dbe3ed'/>{fade}</g>")
            hatch.append(f"{veil}<path d='M{x} {y + 22}L{x + 22} {y}M{x} {y + 44}L{x + 44} {y}M{x + 22} {y + 44}L{x + 44} {y + 22}' stroke='#b9c6d8' stroke-width='1.3'/>{fade}</g>")
        out += cover + hatch
    out.append(put(campus.goal, FLAG))                # the address is known, also when the square is still unseen
    out.append(floor)                                 # Lab 4 draws the learned directions here
    way = [centre(p.place) for p, *_ in campus.history] + [centre(campus.place)]
    if n:
        out.append(f"<polyline fill='none' stroke='{colour}' stroke-width='4' stroke-opacity='.5' stroke-linejoin='round' stroke-linecap='round' points='" + " ".join(f"{x:.0f},{y:.0f}" for x, y in way) + "'/>")
    for i, (p, _, went, events) in enumerate(campus.history):
        if "bump" in events and i < 200:
            (x, y), (dx, dy) = centre(p.place), MOVES[went]
            x, y = min(max(x + dx * S * .5, 8), w * S - 8), min(max(y + dy * S * .5, 8), h * S - 8)
            out.append(f"<g opacity='1'><path d='M{x - 5:.0f} {y - 5:.0f} l10 10 m0 -10 l-10 10' stroke='{RED}' stroke-width='4' stroke-linecap='round'/><animate attributeName='opacity' calcMode='discrete' values='0;1' keyTimes='0;{(i + 1) / n:.4f}' {run}/></g>")
    move, turns = "", ""
    if n:
        angle = {"E": 0, "S": 90, "W": 180, "N": 270}
        turns = ";".join(str(angle.get(went, 0)) for _, _, went, _ in campus.history)
        move = f"<animateTransform attributeName='transform' type='translate' values='{';'.join(f'{x:.0f},{y:.0f}' for x, y in way)}' {run}/>"
    x, y = way[-1]
    out.append(f"<g transform='translate({x:.0f},{y:.0f})'>{_robot(letter, colour, turns, run)}{move}</g></svg>" if robot else "</svg>")
    return "".join(out)


def _style(name):
    for key, look in COLOURS.items():
        if key in name.lower():
            return look
    return (name[:1].upper() or "•"), TEAL


def _ending(campus):
    return "reached the goal" if campus.reached else "stopped before the goal" if campus.steps < campus.limit and campus.finished else "not started" if not campus.steps else f"still on the way after {campus.steps} steps"


def _numbers(campus):
    return f"{campus.steps} steps &nbsp;·&nbsp; {campus.bumps} bump{'' if campus.bumps == 1 else 's'} &nbsp;·&nbsp; score <b>{campus.score:g}</b>"


def look(map="trap", title="The campus", **settings):
    """Show a campus before the robot starts."""
    _card(board(Campus(map, **settings)), title)


def _new(robot, campus):
    """A fresh robot for every run. A class is built, a function is used as it is."""
    if not inspect.isclass(robot):
        return robot
    known = inspect.signature(robot.__init__).parameters
    return robot(**{k: v for k, v in (("cost", campus.cost), ("slip", campus.slip)) if k in known})


def drive(robot, map="trap", **settings):
    """One run: sense, decide, act, until the campus says it is finished."""
    campus = Campus(map, **settings)
    mind = _new(robot, campus)
    while not campus.finished:
        campus.do(mind(campus.percept()))
    return campus


def watch(robot, map="trap", title="", **settings):
    """Run a robot and replay what it did."""
    waiting = _open(robot)
    if waiting:
        return print(f"TODO     {waiting} Then run this cell again.")
    try:
        campus = drive(robot, map, **settings)
    except Exception as error:
        return print(f"The robot could not drive. {type(error).__name__}: {error}")
    name = title or getattr(robot, "__name__", "robot").replace("_", " ")
    letter, colour = _style(name)
    _card(f"<div style='margin:-4px 0 8px;font-size:14px;color:{SOFT}'>{_ending(campus)} &nbsp;·&nbsp; {_numbers(campus)} &nbsp;·&nbsp; click the picture to play it again</div>" + board(campus, letter=letter, colour=colour), _esc(name))
    return campus


def table(rows, head, first="Agent", title="", width=760, note=""):
    """A plain table. rows: (name, value, value, ...)."""
    cell = f"padding:6px 12px;border-top:1px solid {RULE}"
    top = "".join(f"<td style='padding:4px 12px;color:{SOFT};font-size:13.5px;text-align:{'left' if not i else 'right'}'>{h}</td>" for i, h in enumerate([first, *head]))
    body = "".join("<tr style='background:none'>" + "".join(f"<td style='{cell};text-align:{'left' if not i else 'right'};{'font-weight:700;white-space:nowrap' if not i else ''}'>{v}</td>" for i, v in enumerate(row)) + "</tr>" for row in rows)
    foot = f"<div style='color:{SOFT};font-size:14px;margin-top:8px'>{note}</div>" if note else ""
    _card(f"<div style='overflow-x:auto'><table style='border-collapse:collapse;font-size:15px;color:{INK};background:none;margin:0'><tr style='background:none'>{top}</tr>{body}</table></div>{foot}", title, width)


def _dot(name):
    return f"<span style='display:inline-block;width:11px;height:11px;border-radius:50%;background:{_style(name)[1]};margin-right:8px'></span>{_esc(name)}"


def race(robots, map="trap", title="", pictures=True, **settings):
    """All robots get the same campus. Draws every run and one table, with the same columns as Simulation 4."""
    runs, rows = {}, []
    for name, robot in robots.items():
        waiting = _open(robot)
        if waiting:
            print(f"TODO     {name}: {waiting}")
            continue
        try:
            runs[name] = drive(robot, map, **settings)
        except Exception as error:
            print(f"{name}: not ready yet. {type(error).__name__}: {error}")
    if not runs:
        return None
    if pictures:
        small = "".join(f"<figure style='margin:0;width:264px'><figcaption style='font-size:14px;margin:0 0 4px'><b>{_dot(name)}</b><br><span style='color:{SOFT}'>{_ending(c)}</span></figcaption>{board(c, 26.4, *_style(name))}</figure>" for name, c in runs.items())
        _card(f"<div style='display:flex;flex-wrap:wrap;gap:14px 16px'>{small}</div><div style='color:{SOFT};font-size:13.5px;margin-top:8px'>Click a picture to play it again.</div>", title or "The same campus for every robot", 900)
    for name, c in runs.items():
        rows.append((_dot(name), "yes" if c.reached else "<span style='color:#cb3347'>no</span>", c.steps, c.coins, c.hazards_hit, c.bumps, f"<b>{c.score:g}</b>"))
    table(rows, ["Reached goal", "Steps", "Coins", "Hazards", "Bumps", "Score"], title="" if pictures else title)
    return runs


def average(robots, map="trap", runs=20, title="", **settings):
    """The same robots, many runs. With slippery ground every run is a little different."""
    rows = []
    for name, robot in robots.items():
        waiting = _open(robot)
        if waiting:
            print(f"TODO     {name}: {waiting}")
            continue
        done = [drive(robot, map, seed=seed, **settings) for seed in range(runs)]
        mean = lambda value: sum(value(campus) for campus in done) / runs
        rows.append((_dot(name), f"{sum(c.reached for c in done)} of {runs}", f"{mean(lambda c: c.steps):.1f}", f"{mean(lambda c: c.hazards_hit):.1f}", f"{mean(lambda c: c.bumps):.1f}", f"<b>{mean(lambda c: c.score):.1f}</b>"))
    table(rows, ["Reached goal", "Steps", "Hazards", "Bumps", "Average score"], title=title or f"The average of {runs} runs")


# ------------------------------------------------------------------ the simulations of the slides, inside the notebook
_PAGES = {}        # filled at the end of this file


def _page(key):
    return zlib.decompress(base64.b64decode(_PAGES[key])).decode()


def _frame(page, title, height):
    display(HTML(f"<iframe title='{title}' style='width:100%;min-width:320px;height:{height}px;border:1px solid #d4e4ee;border-radius:14px;background:#f0f7fa' allow='clipboard-write' srcdoc=\"" + html.escape(page, quote=True) + "\"></iframe>"
                 "<script>try{google.colab.output.setIframeHeight(0,true,{maxHeight:4000})}catch(e){}</script>"))


def simulator(number, mode=""):
    """Open a simulation from the lecture slides right here. It runs in your browser and needs no internet."""
    page = _page(number)
    if mode:
        page = page.replace("data-demo=", f"data-mode='{mode}' data-demo=", 1)
    _frame(page, f"Simulation {number}", 1100)


_QUESTIONS = ""    # the four questions of this lab, filled at the end of this file


def checkpoint(number):
    """The four questions at the end of the lab, the same ones as in the slides."""
    _frame(_page("quiz").replace(">QUESTIONS<", ">" + _QUESTIONS + "<", 1), f"Checkpoint of Lab {number}", 900)


# ------------------------------------------------------------------ checks
_done = {}


def _open(*parts):
    """A sentence when the student's code still has three dots in it, else an empty text."""
    count = 0
    for part in parts:
        for function in ([f for f in vars(part).values() if inspect.isfunction(f)] if inspect.isclass(part) else [part]):
            try:
                source = textwrap.dedent(inspect.getsource(function))
                count += sum(k.type == tokenize.OP and k.string == "..." for k in tokenize.generate_tokens(io.StringIO(source).readline))
            except Exception:              # no source to read: the test itself still finds the mistake
                pass
    return f"{count} TODO {'line is' if count == 1 else 'lines are'} still open. Replace the three dots." if count else ""


def _result(task, problem, praise, waiting=""):
    _done[task] = not problem and not waiting
    mark, colour, text = ("TODO", AMBER, waiting) if waiting else ("Not yet", RED, problem) if problem else ("Done", TEAL, praise)
    _card(f"<div style='display:flex;gap:12px;align-items:flex-start'><span style='flex:none;background:{colour};color:#fff;font-weight:700;font-size:14px;border-radius:20px;padding:2px 13px'>{mark}</span><span><b>{task}.</b> {_esc(text)}</span></div>")


def _check(task, test, praise, *parts):
    waiting = _open(*parts)
    problem = None
    if not waiting:
        try:
            problem = test()
        except NameError as error:
            name = getattr(error, "name", "") or ""
            problem = f'an action is text, so write it in quotes: "{name}"' if name in MOVES or name == "STOP" else f"your code stopped with {type(error).__name__}: {error}"
        except Exception as error:
            problem = f"your code stopped with {type(error).__name__}: {error}"
    return _result(task, problem, praise, waiting)


def report(lab, tasks):
    """The last cell of every lab: which code tasks are finished?"""
    table([(task, "done" if _done.get(task) else "<span style='color:#b26a00'>open</span>") for task in tasks], ["Status"], "Code task", f"Report: {lab}", 520,
          "The table shows only the code. Your marks also depend on your predictions, observations and explanations.")


# ------------------------------------------------------------------ Lab 1
EMPTY = "\n".join([".........."] * 3 + ["S........G"] + [".........."] * 3)


def check_1(run_robot):
    def test():
        seen, campus = [], Campus(EMPTY)

        def robot(percept):
            seen.append(percept)
            return "E"

        run_robot(robot, campus)
        if not seen:
            return "the robot was never asked. Look at line 2: action = robot(percept)"
        if not isinstance(seen[0], Percept):
            return "the robot did not get a percept. Look at line 1: campus.percept() needs its brackets"
        if not campus.steps:
            return "nothing happened on the campus. Look at line 3: campus.do(action)"
        if [p.place for p in seen] != [p.place for p, *_ in campus.history]:
            return "the robot decided with an old percept. Line 1 must stand inside the loop"
        return None
    return _check("Task 1", test, "Your loop senses, decides and acts.", run_robot)


def check_2(robot):
    def test():
        ask = lambda free: robot(Percept((2, 2), (8, 2), free))
        if ask(("N", "E", "S", "W")) != "E":
            return "the goal is in the east and the way is free, but the robot does not go east. Look at line 2: return direction"
        if ask(("N", "S", "W")) == "E":
            return "it drives into a wall. Line 1 must ask: direction in percept.free"
        if ask(("N",)) != "N":
            return "only north is open, so it must go north"
        return None if drive(robot, "open").reached else "it does not reach the goal on the open campus"
    return _check("Task 2", test, "One rule, and the robot delivers on the open campus.", robot)


def check_campus(text, robot):
    """Is this a campus on which the reflex robot fails although a way exists?"""
    try:
        campus = Campus(text)
    except ValueError as error:
        return _result("Your campus", str(error), "")
    if not campus.walls:
        return _result("Your campus", "", "", "There are no walls yet. Replace some dots with #.")
    if not shortest_path(Map(campus.size, campus.walls), campus.start, campus.goal):
        return _result("Your campus", "no way leads to the goal, so every robot must fail. Open one square.", "")
    if drive(robot, text).reached:
        return _result("Your campus", "the robot still delivers. Where would it have to walk away from the goal?", "")
    return _result("Your campus", None, f"It fails with {len(campus.walls)} walls, although a way exists. Can you do it with fewer?")


def draw_loop(environment, percept, decision, action, change):
    """Draw the loop of an agent with the texts of the student."""
    texts = [environment, percept, decision, action, change]
    if any(t is ... or not str(t).strip() for t in texts):
        return _result("Your diagram", "", "", "Write a short text in every line first.")
    box = lambda x, y, w, name, text, colour: (
        f"<foreignObject x='{x}' y='{y}' width='{w}' height='104'><div xmlns='http://www.w3.org/1999/xhtml' style='{FACE};box-sizing:border-box;height:100%;border-radius:12px;background:#fff;border:2.5px solid {colour};padding:8px 12px;font-size:14px;line-height:1.3;color:{INK};overflow:hidden'>"
        f"<div style='font-weight:800;color:{colour};margin-bottom:2px'>{name}</div>{_esc(text)}</div></foreignObject>")
    arrow = lambda d, x, y, turn: f"<path d='{d}' fill='none' stroke='{INK}' stroke-width='3.5'/><path d='M0 0L-12 -7V7Z' fill='{INK}' transform='translate({x} {y}) rotate({turn})'/>"
    _card(f"<svg width='700' height='356' viewBox='0 0 700 356' style='max-width:100%;height:auto'>"
          + box(10, 126, 190, "Environment", environment, "#56657f") + box(255, 10, 190, "Sense: the percept", percept, "#2f7fd6") + box(500, 126, 190, "Decide", decision, "#8e5bd8")
          + box(255, 242, 190, "Act", action, "#0f9d76")
          + arrow("M105 122V62H242", 253, 62, 0) + arrow("M447 62H595V112", 595, 124, 90) + arrow("M595 232V294H458", 447, 294, 180) + arrow("M253 294H105V244", 105, 232, 270)
          + f"<foreignObject x='215' y='140' width='270' height='76'><div xmlns='http://www.w3.org/1999/xhtml' style='{FACE};font-size:14px;line-height:1.3;color:{SOFT};text-align:center'><b style='color:{INK}'>What is different now</b><br/>{_esc(change)}</div></foreignObject></svg>", "The loop of my robot")
    _done["Your diagram"] = True


# ------------------------------------------------------------------ the simulations, compressed
_PAGES[1] = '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'
_PAGES['quiz'] = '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'
_QUESTIONS = '{"items": [{"type": "mcq", "q": "A glass wall stands in front of the robot. Its sensors do not react to glass. Where does the robot learn about the wall?", "options": ["In the percept before the move", "In the next percept, as a bump", "Never, it stays the same robot forever", "In the action"], "answer": 1, "explain": "The glass is part of the environment but not of the percept. After the robot hits it, the next percept reports a bump."}, {"type": "debug", "q": "The robot drives into a wall again and again, although its rule is correct. Which line is wrong?", "code": ["def run_robot(robot, campus):", "    percept = campus.percept()", "    while not campus.finished:", "        action = robot(percept)", "        campus.do(action)"], "answer": 1, "explain": "The percept is read only once, before the loop. The robot then decides with old information. Line 2 must stand inside the loop."}, {"type": "predict", "q": "The robot always takes the first free direction from this list. Which way does it go?", "options": ["North", "East", "South", "It stops"], "answer": 2, "explain": "East comes first but is not free. The next direction in the list is south, and it is free.", "code": ["wishes = [\'E\', \'S\', \'W\', \'N\']", "free   = (\'N\', \'S\', \'W\')"]}, {"type": "mcq", "q": "Which sentence describes an actuator?", "options": ["It tells the robot how far the next wall is", "It turns the decision “go east” into a movement", "It stores the squares that were visited", "It decides which direction is best"], "answer": 1, "explain": "An actuator changes the world. The first answer is a sensor, the third is memory, and the fourth is the agent program."}]}'
