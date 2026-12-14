"""Tools for the notebook Lab_05_Agent_Evaluation_and_Challenge: the campus, the pictures, the simulation and the checks.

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


# ------------------------------------------------------------------ the robots of Lab 3, ready to use
class ReflexRobot:
    """Looks only at the percept of this moment."""

    def __call__(self, percept):
        if percept.coins:
            return percept.coins[0]
        for direction in towards(percept.place, percept.goal):
            if direction in percept.free:
                return direction
        return "STOP"


class ModelRobot:
    """Remembers how often it was on each square."""

    def __init__(self):
        self.visits = Counter()

    def __call__(self, percept):
        self.visits[percept.place] += 1
        if percept.coins:
            return percept.coins[0]

        def points(direction):
            square = next_square(percept.place, direction)
            return 3 * self.visits[square] + distance(square, percept.goal)

        return min(percept.free, key=points)


class GoalRobot:
    """Plans the way with the fewest steps on its own map."""

    def __init__(self):
        self.map = Map()

    def __call__(self, percept):
        self.map.add(percept)
        path = shortest_path(self.map, percept.place, percept.goal)
        return path[0] if path else "STOP"


class UtilityRobot:
    """Compares plans: what does each one earn, and what does it cost?"""

    def __init__(self, cost=1, slip=0.0):
        self.map, self.cost, self.slip = Map(), cost, slip

    def __call__(self, percept):
        self.map.add(percept)
        plans = make_plans(self.map, percept, self.cost, self.slip)
        best = max(plans, key=lambda plan: plan.value - plan.cost)
        return best.path[0]


# ------------------------------------------------------------------ Lab 3
def practise(map="trap", tries=300, seed=1, alpha=.5, curiosity=.2, Q=None, **settings):
    """Let the learning robot try a campus many times. Lab 4 shows how this works."""
    dice, Q = random.Random(seed), {square: dict(guesses) for square, guesses in (Q or {}).items()}
    row = lambda campus: Q.setdefault((campus.place, campus.taken), dict.fromkeys(MOVES, 0.0))
    for n in range(tries):
        campus = Campus(map, seed=seed * 1000 + n, **settings)
        while not campus.finished:
            here = row(campus)
            top = max(here.values())
            move = dice.choice(list(MOVES)) if dice.random() < curiosity else dice.choice([d for d in here if here[d] == top])
            points = campus.do(move)
            later = 0 if campus.reached else max(row(campus).values())
            here[move] += alpha * (points + .95 * later - here[move])
    return Q


def race_all(robots, map="trap", tries=300, pictures=True, title="", **settings):
    """All five robots on the same campus. The learning robot may practise there first."""
    for robot in robots.values():
        if inspect.isclass(robot) and hasattr(robot, "Q"):
            robot.Q = practise(map, tries, **{k: v for k, v in settings.items() if k in ("cost", "slip")})
    return race(robots, map, title or f"Campus: {map if map in MAPS else 'your own'}, after {tries} practice runs of the learning robot", pictures, **settings)


def _on(robot, want, map, hint):
    """Does the robot drive like the one in Simulation 4?"""
    campus = drive(robot, map)
    return None if (campus.reached, campus.steps, campus.score) == want else f"on the campus '{map}' it needs {campus.steps} steps and gets {campus.score:g} points. In Simulation 4 it is {want[1]} steps and {want[2]} points. {hint}"


def check_1(robot):
    def test():
        if robot(Percept((0, 0), (5, 0), ("E", "S"), coins=("S",))) != "S":
            return "a coin lies in the south, but the robot does not go there. percept.coins is a list of directions: take the first one, percept.coins[0]"
        return _on(robot, (True, 9, 33), "hazard", "")
    return _check("Reflex robot", test, "Coin first, otherwise the first open direction.", robot)


def check_2(Robot):
    def test():
        robot = Robot()
        robot.visits[(1, 0)] = 2
        if robot(Percept((0, 0), (5, 0), ("E", "S"))) != "S":
            return "east was visited twice, so south should win. The line needs 3 * self.visits[square]"
        return _on(Robot, (True, 17, 33), "trap", "The line must add up the visits and the distance.")
    return _check("Memory robot", test, "It leaves the trap in 17 steps, like M in Simulation 4.", Robot)


def check_3(Robot):
    return _check("Goal robot", lambda: _on(Robot, (True, 13, 37), "trap", "The robot needs the first step of the path: path[0]."), "It plans around the trap in 13 steps, like G in Simulation 4.", Robot)


def check_4(Robot):
    return _check("Utility robot", lambda: _on(Robot, (True, 21, 59), "coins", "Utility is what a plan earns minus what it costs: plan.value - plan.cost."), "It brings both coins and gets 59 points, like U in Simulation 4.", Robot)


def check_5(Robot):
    def test():
        robot = Robot()
        robot.Q = {((0, 0), frozenset()): {"N": -4.0, "E": 7.5, "S": 2.0, "W": -1.0}}
        if robot(Percept((0, 0), (5, 0), ("E", "S"))) != "E":
            return "the guess for east is the highest (7.5), so it must go east. The line needs guesses[direction]"
        return None
    return _check("Learning robot", test, "It takes the direction with the highest guess.", Robot)


# ------------------------------------------------------------------ Lab 5
def new_campus(number, walls=18, glass=0, size=(10, 7)):
    """A campus that nobody has seen before. A way to the goal always exists, and it is never a straight line."""
    dice, (w, h) = random.Random(number), size
    while True:
        signs = [["."] * w for _ in range(h)]
        start, goal = (0, dice.randrange(h)), (w - 1, dice.randrange(h))
        free = [(x, y) for x in range(w) for y in range(h) if (x, y) not in (start, goal)]
        dice.shuffle(free)
        for i, (x, y) in enumerate(free[:walls + glass]):
            signs[y][x] = "#" if i < walls else "?"
        signs[start[1]][start[0]], signs[goal[1]][goal[0]] = "S", "G"
        text = "\n".join("".join(row) for row in signs)
        if len(_best_way(text)) >= w + 3:
            return text


def _best_way(text):
    campus = Campus(text)
    return shortest_path(Map(campus.size, campus.walls | campus.glass), campus.start, campus.goal)


PRACTICE = [new_campus(i) for i in range(20)]
NEW = {
    "glass": [new_campus(500 + i, glass=2) for i in range(20)],
    "large": [new_campus(900 + i, walls=60, size=(16, 11)) for i in range(20)],
}
GLASS = [new_campus(700 + i, walls=15, glass=5) for i in range(20)]
WET = """
..........
.##.##.##.
.#......#.
S..~~.~~.G
.#.####.#.
.#......#.
.########."""
SCHOOL = """
S....#....
.###.#.##.
...#...#..
##.#.###.#
...#...#..
.#####.##.
.......#.G"""
REBUILT = """
S....#....
.###...##.
...#.#.#..
##.#.###.#
...#...#..
.###.#.##.
.......#.G"""


def _trips(robot, maps, **settings):
    return [drive(robot, m, seed=i, **settings) for i, m in enumerate(maps)]


def _trial(robot, tests, title):
    """Rows: the condition, how often the robot arrives, how many steps it walks. Then one trip that failed."""
    waiting = _open(robot)
    if waiting:
        return print(f"TODO     {waiting} Then run this cell again.")
    rows, failed = [], None
    for name, maps, settings in tests:
        try:
            trips = _trips(robot, maps, **settings)
        except Exception as error:
            return print(f"The robot could not drive. {type(error).__name__}: {error}")
        good = [(t, len(_best_way(m))) for t, m in zip(trips, maps) if t.reached]
        mean = lambda values: f"{sum(values) / len(values):.1f}" if values else "–"
        rows.append((name, f"<b>{len(good)} of {len(trips)}</b>", mean([t.steps for t, _ in good]), mean([t.steps - best for t, best in good]), mean([t.bumps for t in trips])))
        failed = failed or next(((name, t) for t in trips if not t.reached), None)
    table(rows, ["Arrives", "Steps", "Longer than the best way", "Bumps"], "Condition", title, 820, "Steps count only the trips that arrive.")
    if failed:
        name, trip = failed
        _card(f"<div style='margin:-4px 0 8px;font-size:14px;color:{SOFT}'>{_esc(name)}: {_ending(trip)} &nbsp;·&nbsp; {trip.bumps} bump{'' if trip.bumps == 1 else 's'} &nbsp;·&nbsp; click the picture to play it again</div>"
              + board(trip, 48 if trip.size[0] < 12 else 32, letter="?", colour=RED, speed=.2), "One trip that failed")


def test_1(architectures):
    """Twenty unknown mazes, and the robot sees only the next squares."""
    if not isinstance(architectures, (list, tuple)) or not architectures or ... in architectures:
        return print("TODO     Write the architectures in square brackets, for example [ReflexRobot, ModelRobot].")
    for robot in architectures:
        _trial(robot, [("20 unknown mazes", PRACTICE, {"sees": "near"}), ("NEW: 20 mazes with 2 glass walls", NEW["glass"], {"sees": "near"})], _dot(robot.__name__))


def test_2(Robot, my_measure, danger):
    """The same robot with different prices for a hazard square, on wet, dry and very wet ground."""
    waiting = _open(my_measure)
    if waiting:
        return print(f"TODO     {waiting}")
    weather = {"wet (slips 20%)": .2, "NEW: dry": 0, "NEW: ice (slips 35%)": .35}
    results = {}
    for price in danger:
        robot = type("Robot", (Robot,), {"danger": price})
        for name, slip in weather.items():
            trips = [drive(robot, WET, seed=i, slip=slip) for i in range(100)]
            results[price, name] = [sum(value) / 100 for value in ([t.steps for t in trips], [t.falls for t in trips], [my_measure(t) for t in trips])]
    top = {name: max(results[price, name][2] for price in danger) for name in weather}
    cell = lambda price, name: f"<b style='color:{TEAL}'>{results[price, name][2]:.1f} ★</b>" if results[price, name][2] == top[name] else f"{results[price, name][2]:.1f}"
    table([(f"danger = {price}", f"{results[price, 'wet (slips 20%)'][0]:.1f}", f"{results[price, 'wet (slips 20%)'][1]:.2f}", *(cell(price, name) for name in weather)) for price in danger],
          ["Steps, wet", "Falls, wet", *(f"My measure, {name}" for name in weather)], "The robot", "100 trips for every number", 900, "★ the best value of danger for this weather")
    best = max(danger, key=lambda price: results[price, "wet (slips 20%)"][2])
    watch(type("Robot", (Robot,), {"danger": best}), WET, f"One trip on wet ground with danger = {best}", slip=.2, seed=3)


def test_3(Robot):
    """Campuses with dead ends, then larger ones."""
    _trial(Robot, [("20 campuses with dead ends", PRACTICE, {}), ("NEW: 20 larger campuses", NEW["large"], {"limit": 100})], "The robot that loops")


def test_4(Robot):
    """Glass walls that the sensors do not see, then glass walls on slippery ground."""
    _trial(Robot, [("20 campuses with 5 glass walls", GLASS, {}), ("NEW: the same, but slippery (20%)", GLASS, {"slip": .2})], "The robot and the glass walls")


def _by_experience(Q):
    def robot(percept):
        guesses = Q.get((percept.place, percept.taken), dict.fromkeys(MOVES, 0))
        return max(guesses, key=guesses.get)
    return robot


def test_5(settings):
    """Train ten robots on one campus. Then the campus is rebuilt."""
    if any(value is ... for value in settings.values()):
        return print("TODO     Replace the three dots with numbers.")
    if settings["tries"] > 100:
        return print("Not yet  Practice is expensive: 100 practice runs are the limit.")
    count = lambda tables, map: f"<b>{sum(drive(_by_experience(Q), map).reached for Q in tables)} of 10</b>"
    trained = [practise(SCHOOL, seed=seed, **settings) for seed in range(1, 11)]
    again = [practise(REBUILT, seed=seed, Q=Q, **{**settings, "tries": 20}) for seed, Q in enumerate(trained, 1)]
    fresh = [practise(REBUILT, seed=seed, **{**settings, "tries": 20}) for seed in range(1, 11)]
    table([(f"After {settings['tries']} practice runs", count(trained, SCHOOL)), ("NEW: the campus is rebuilt, no new practice", count(trained, REBUILT)),
           ("NEW: rebuilt, then 20 more practice runs", count(again, REBUILT)), ("For comparison: a beginner after 20 runs there", count(fresh, REBUILT))], ["Robots that arrive"], "Test", "Ten learning robots", 640)
    watch(_by_experience(trained[0]), SCHOOL, "Learning robot 1 after the practice")


def poster(group=..., challenge=..., architecture=..., measure=..., result=..., limitation=...):
    """The card for the presentation."""
    fields = {"Our problem": challenge, "Our architecture, and why": architecture, "How we measure success": measure, "What we measured": result, "Where it still fails": limitation}
    if group is ... or any(v is ... or not str(v).strip() for v in fields.values()):
        return print("TODO     Replace all three dots with a short text in quotes.")
    colours = ["#e4572e", "#8e5bd8", "#2f7fd6", "#0f9d76", "#c98a06"]
    body = "".join(f"<div style='border-left:5px solid {c};padding:4px 14px;margin:10px 0'><div style='font-size:13.5px;color:{SOFT}'>{k}</div><div style='font-size:18px'>{_esc(v)}</div></div>" for (k, v), c in zip(fields.items(), colours))
    _card(body, _esc(group), 860)


# ------------------------------------------------------------------ the simulations, compressed
_PAGES[4] = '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'
_PAGES['quiz'] = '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'
_QUESTIONS = '{"items": [{"type": "classify", "q": "A robot explores a new building every day. The map changes, but the goal address is known. Which starting point fits best?", "options": ["A learning robot that practised in one building", "A robot with its own map that plans again after each percept", "A simple reflex robot", "A fixed list of moves"], "answer": 1, "explain": "Experience from one building does not help in the next one. A map that grows with each percept works in a building that the robot has never seen."}, {"type": "mcq", "q": "Your robot reaches the goal in all 20 practice maps. What do you test next?", "options": ["The same 20 maps again", "Maps it has never seen, and broken sensors", "Nothing, 20 of 20 is perfect", "Only the fastest map"], "answer": 1, "explain": "A result on known maps says little about new ones. Change the conditions and report where it fails."}, {"type": "debug", "q": "This robot should remember a glass wall after it hits it. Which line is wrong?", "code": ["def __call__(self, percept):", "    self.map.add(percept)", "    if not percept.bump:", "        self.map.walls.add(self.target)", "    path = shortest_path(self.map, percept.place, percept.goal)"], "answer": 2, "explain": "It marks the square as a wall when there was no bump. Line 3 must be: if percept.bump."}, {"type": "mcq", "q": "Robot A scores 40 points on average and fails in 1 of 20 trips. Robot B scores 35 and never fails. Which one is better?", "options": ["A, because 40 is more than 35", "B, because it never fails", "It depends on what a failed trip costs. State the measure first", "They are equal"], "answer": 2, "explain": "A lost pizza and a lost medicine are different. Choose the performance measure before you compare, and write it down."}]}'
