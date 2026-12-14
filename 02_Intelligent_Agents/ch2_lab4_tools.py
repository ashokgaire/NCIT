"""Tools for the notebook Lab_04_Train_a_Learning_Agent: the campus, the pictures, the simulation and the checks.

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


# ------------------------------------------------------------------ Lab 4
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

ACTIONS = list(MOVES)                       # 0 = N, 1 = E, 2 = S, 3 = W
UNKNOWN = """
..#..#....
..#..#.##.
.....#..#.
S.#..#...G
..##.#.#..
.#...#~#..
.#.#......"""
WITH_DOOR = UNKNOWN.replace("S.#..#...G", "S.#......G")


class UnknownCampus(gym.Env):
    """The campus as a Gymnasium environment. The robot gets the number of its square and points, nothing else."""

    def __init__(self, goal=50, step=-1, bump=-5, hazard=-4, door=False, limit=100):
        self.campus = Campus(WITH_DOOR if door else UNKNOWN)
        self.points = {"goal": goal, "step": step, "bump": bump, "hazard": hazard}
        self.limit = limit
        self.width, height = self.campus.size
        self.observation_space = gym.spaces.Discrete(self.width * height)
        self.action_space = gym.spaces.Discrete(4)
        self.reset()

    def _state(self):
        return self.square[1] * self.width + self.square[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.square, self.moves = self.campus.start, 0
        return self._state(), {}

    def step(self, action):
        there, reward, event = next_square(self.square, ACTIONS[int(action)]), self.points["step"], "step"
        if self.campus.inside(there) and there not in self.campus.walls:
            self.square = there
            if there in self.campus.hazards:
                reward, event = reward + self.points["hazard"], "hazard"
        else:
            reward, event = reward + self.points["bump"], "bump"
        self.moves += 1
        ended = self.square == self.campus.goal
        if ended:
            reward, event = reward + self.points["goal"], "goal"
        return self._state(), reward, ended, self.moves >= self.limit and not ended, {"event": event}


def _best(Q, state):
    """The best known action. If several are equally good, take one of them at random."""
    return int(random.choice(np.flatnonzero(Q[state] == Q[state].max())))


def _run(Q, env):
    state, _ = env.reset()
    points, finished, ended = 0, False, False
    while not finished:
        state, reward, ended, cut_off, _ = env.step(_best(Q, state))
        points, finished = points + reward, ended or cut_off
    return ended, env.moves, points


def test_robot(tables, runs=100):
    """Test trained robots: no curiosity, no learning, 100 trips each. tables: {name: Q}"""
    rows = []
    for name, Q in tables.items():
        trips = [_run(Q, UnknownCampus()) for _ in range(runs)]
        rows.append((_esc(name), f"{sum(t[0] for t in trips)} of {runs}", f"{np.mean([t[1] for t in trips]):.1f}", f"<b>{np.mean([t[2] for t in trips]):.1f}</b>"))
    table(rows, ["Parcels delivered", "Steps per trip", "Points per trip"], "Robot", f"{runs} test trips: only the best known move, no practice", 640)


def show_route(Q, title="One trip after the practice", door=False):
    """Drive one trip with the best known moves, and draw the direction that the robot prefers on every square."""
    campus = Campus(WITH_DOOR if door else UNKNOWN, limit=60)
    while not campus.finished:
        x, y = campus.place
        campus.do(ACTIONS[_best(Q, y * 10 + x)])
    turn, marks, top = {0: 270, 1: 0, 2: 90, 3: 180}, "", max(1.0, float(Q.max()))
    for state in np.flatnonzero(Q.any(axis=1)):
        sq = (int(state) % 10, int(state) // 10)
        if sq in campus.walls or sq == campus.goal:
            continue
        marks += (f"<rect x='{sq[0] * S}' y='{sq[1] * S}' width='{S}' height='{S}' fill='#c98a06' opacity='{.42 * max(0, float(Q[state].max())) / top:.2f}'/>"
                  f"<path d='M-9 0H5M-1 -6L6 0L-1 6' fill='none' stroke='#8a5a00' stroke-width='3' stroke-linecap='round' stroke-linejoin='round' opacity='.75' transform='translate({sq[0] * S + S / 2} {sq[1] * S + S / 2}) rotate({turn[int(Q[state].argmax())]})'/>")
    _card(f"<div style='margin:-4px 0 8px;font-size:14px;color:{SOFT}'>{_ending(campus)} &nbsp;·&nbsp; {_numbers(campus)} &nbsp;·&nbsp; arrows: its favourite move on each square, darker means more points ahead</div>"
          + board(campus, letter="L", colour="#c98a06", floor=marks), _esc(title))


def smooth(values, window=10):
    """The average of the last 10 values, so that the curve is easier to read."""
    return [float(np.mean(values[max(0, i - window + 1):i + 1])) for i in range(len(values))]


def _first_five(steps, limit=100):
    """The first practice run that starts five deliveries in a row."""
    good = [s < limit for s in steps]
    return next((i + 1 for i in range(len(good) - 4) if all(good[i:i + 5])), None)


SETTINGS = {"alpha": (0.5, "learning rate"), "curiosity": (0.2, "curiosity"), "goal": (50, "points for the goal"), "bump": (-5, "points for a bump"), "episodes": (300, "practice runs")}


def experiment(name, values, robots=10):
    """Train 10 new robots for every value with the student's train(), and compare them with measures that stay fair."""
    import __main__ as notebook
    train = getattr(notebook, "train", None)
    if train is None or _open(train, notebook.choose, notebook.learn) or not all(_done.get(f"Task {n}") for n in (1, 2, 3)):
        return print("Finish the Tasks 1, 2 and 3 first (the checks must show Done), then run this cell again.")
    if name not in SETTINGS:
        return print(f"{name} is not a setting. Use {', '.join(SETTINGS)}.")
    colours, rows = ["#2f7fd6", "#c98a06", "#8e5bd8", "#0f9d76", "#e4572e"], []
    figure, axis = plt.subplots(figsize=(8.6, 3.2))
    for value, colour in zip(values, colours):
        world = {name: value} if name in ("goal", "bump") else {}
        how = {name: value} if name in ("alpha", "curiosity", "episodes") else {}
        runs, trips = [], []
        for seed in range(robots):
            random.seed(seed)
            Q, _, steps = train(UnknownCampus(**world), **{"episodes": 300, **how})
            runs.append(steps)
            trips.append(_run(Q, UnknownCampus(**world)))
        firsts = [_first_five(s) for s in runs]
        found = sorted(f for f in firsts if f)
        good = [t for t in trips if t[0]]
        rows.append((f"<span style='display:inline-block;width:14px;height:4px;border-radius:2px;background:{colour};margin-right:8px;vertical-align:middle'></span>{name} = {value}",
                     f"run {found[len(found) // 2]}" if len(found) > robots // 2 else "never", f"{np.mean([s[-20:] for s in runs]):.0f}", f"{len(good)} of {robots}", f"{np.mean([t[1] for t in good]):.0f}" if good else "no arrival", f"{np.mean([t[2] for t in trips]):.0f}"))
        axis.plot(smooth(np.mean(runs, axis=0)), color=colour, linewidth=2, label=f"{name} = {value}")
    axis.set(title=f"Steps per practice run, average of {robots} robots", xlabel="practice run", ylabel="steps (100 = gave up)", ylim=(0, 105))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.25)
    axis.legend(frameon=False)
    plt.show()
    table(rows, ["Five deliveries in a row, from", "Steps per run at the end of practice", "Test: robots that arrive", "Test: steps", "Test: points"], "Setting", f"Experiment: {SETTINGS[name][1]}", 900, "The test uses only the best known moves. The points are counted with the setting of the same row. If a line is missing in the picture, it lies under another one.")


def door_experiment(values=(0, 0.2, 0.5), robots=20):
    """Robots that know the campus. Then a door opens on a shorter way, and they practise 300 runs more."""
    import __main__ as notebook
    if not all(_done.get(f"Task {n}") for n in (1, 2, 3)):
        return print("Finish the Tasks 1, 2 and 3 first, then run this cell again.")
    rows = []
    for value in values:
        short = 0
        for seed in range(robots):
            random.seed(seed)
            Q, _, _ = notebook.train(UnknownCampus(), 300)
            Q, _, _ = notebook.train(UnknownCampus(door=True), 300, curiosity=value, Q=Q)
            short += _run(Q, UnknownCampus(door=True))[1] == 11
        rows.append((f"curiosity = {value}", f"{short} of {robots}"))
    table(rows, ["Robots that use the door (11 steps, not 17)"], "Setting", "A door opens", 560)


def check_1(choose):
    def test():
        Q = np.zeros((70, 4))
        Q[12] = [1, 5, 2, 0]
        if any(choose(Q, 12, 0) != 1 for _ in range(50)):
            return "without curiosity it must take the action with the highest guess. Line 2: np.argmax(Q[state])"
        seen = {int(choose(Q, 12, 1)) for _ in range(300)}
        if seen != {0, 1, 2, 3}:
            return f"with full curiosity all four actions 0, 1, 2 and 3 must appear, but I saw {sorted(seen)}. Line 1: random.randrange(4)"
        return None
    return _check("Task 1", test, "Mostly the best known action, sometimes a new one.", choose)


def check_2(learn):
    def test():
        Q = np.zeros((70, 4))
        Q[5] = [0, 0, 10, 0]
        Q[4, 1] = 4
        learn(Q, 4, 1, -1, 5, 0.5)
        want = 4 + .5 * (-1 + .95 * 10 - 4)
        if Q[4, 1] == 4:
            return "the guess did not change. Line 2 must write into Q[state, action]"
        if abs(Q[4, 1] - want) > 1e-9:
            return f"guess 4, reward -1, best next guess 10 and alpha 0.5 should give {want}, but your table has {Q[4, 1]:g}. Line 1: got - guess. Line 2: guess + alpha * surprise"
        return None
    return _check("Task 2", test, "Guess 4, got 8.5: the new guess is 6.25.", learn)


def check_3(train):
    def test():
        random.seed(0)
        Q, points, steps = train(UnknownCampus(), 120)
        if not Q.any():
            return "the table Q is still empty after the practice. Line 2 must call learn( ) in every step"
        if len(points) != 120:
            return "there must be one number of points for every practice run"
        ended, moves, _ = _run(Q, UnknownCampus())
        return None if ended else "after 120 practice runs the robot still does not arrive. Line 1: choose(Q, state, curiosity)"
    return _check("Task 3", test, "After 120 practice runs the robot delivers.", train)


# ------------------------------------------------------------------ the simulations, compressed
_PAGES[5] = 'eNrNvduW48ixKPY+X5FityRymkQDIABeqrrmjEat0SzPRT09GvmoXPs0iEsRKhbBBsCq4pS41n45e+3HY/ks26/+hGOvbb/b7/oIfYkjIjORmQDIquqe7eXZW10EkJfIyMi4ZWTk6S9++90XP/zHP7xmy+p6dXaK/7JVuL581UvWPXhOwvjs9DqpQhYtw6JMqle9bZWOpvCtyqpVcvY2u96uwirL18w/fcnfnZbVDv58Mi/yvLqP8lVejMpomVwn81V2uaxORqNsfTV/5kzcYBzC0/W2SuL5s8CeeFN83oTrZDV/lqYpPKyydTJ/Fk8TN4nhsUpC+GRPJ+k0gsfLfAU1w1kQOu7+k0/vF/ndqMx+ytaX80VexEkxgjf7TxZ5vLu/DovLbD23TxZhdHVZ5Ns1VE3tdJKGJwTl/NnY9xaBc5Lm62ruBJu7l47ls6/WVVIMt9moDNflqEyKLB2Wu7JKrkfbbDgKN5tVMuIvhr23yWWesD9+1Ruq0tD/tqry9bBMVklUDbP1ZlsNq+SuCoskvKfesvUSilZ7XvI+2hYlALTJM+x8/4lVrrI4GeE4WFkV+fryXoDshG7iTfZ6gSpcrJL72yyulnPHtn95IlABNVbhpkzm8ofZbrUcGo/xPa83dzZ3rMzhC3sWTxInWZxswjhGHDv25u4EBzIKYWrX81WSVic3SVFlUbgS76p8Y0K3vNcnIIlTL13ICeATa5Yv5utqOYqW2SruJzfJekCg6XM4SWdpBIOJk+v8vobNBbAdT/wjvjIxE/yBz0fHMKMoniW+SShAjZJKXC8OfInVIoyzbTmfAiZk1zPsFLo/IXJchnF+O7cZwuPD/5450djzPDs0YZovc8DcUH9lcQATORMjAUDgL2YLz8SZAWwyTadpYLZv8T+jTZHBStgZGHTsaTxzZIM4VLND8R0pdXSb4CKeT3x7f6R5PhqjE4AznnoCKCtyYaFei0U5AiKZ2/tPXn7KQrbOq2SR51csK9k6LIr8NimAasI1fCO6GGKXrLrNGYC3vV6XsCSy1YqlWcU+ffnJf7hO4izsX4d3o3oNAJ0O7kWfDP9CzXKE1DRfhmUf39CqGdxfFlkMXOZ6A2wtGYkO5k5a/CK73uRFFa6r/b7uA0DnfUzdzi4ONAf1ALy+PXQse5oWA6ZewJPWUzfIgKF+A+5DgBfJJgmrvjs0ejjaxfh4U+MjTa0uR8AGN4eGbcFYGR8y/HHoX99voBZo4ItluAG2x1xG7C+MquwmAcEERBlWeYEsECRMyfokTxiukW2RAI2AjBlYSAMd5OXgCiUKBgGRzK1ZkVyfoHQZLTlFO5bnyyXgRt7YxwUqkLP0avHBbNZoaUItJRWAOio3YYQswHJceEmssSpAEqR5cT3fbjZJEYVl0mB3dTeccyuqsvknoqQ4KwGbuzmi9uRDyOrkMgQsAC88IcY8yqB+OS9BCFUnYnDIz5nWKZHb0yhLq/xEQhJoqIBlNAaLcKOkaSGGNIX7JpvuEFuLxAf1weTYxKFraYGlnXGTZ3uCk7NnrjeeeKE9bQNR5flqERY1zOkqAfKAf0a3BUCO/9AQJg3MRwkSt0T9VGEeKUHoARqVTT0kMwnvBAFzSK5BjTRLVnENQLYmsq5xN26Qa4ANGbzctiVFerY/DRKtVfzBG2y2T+PsGBB2GRiQSUErgYevuIbEaJPLzpY7MOh3YrBuZgQcAshBH6rXHOpUDVXomwfXaHNF29PkWvR1Ha6MfqbYjdmsmFYcqi0n9jpf51zdc1zL5+qlz0CzxA/YTzJ8+7tv4Pfo++QS9Opi+EW+BhIOy2FdopNDVWG1LQ2AXA0i3w3CqQDhMs/jWnV0pp6fNimBBMIirEtFtue4i1YpTvpha+4Wqzy60sktCLrYox0cY49tXaap7Bgr2dcXMiA8QF7BOT9qpHNP0loMBkknvFJRgIpSGtjEC4xuQJUWzRZUBvtpaLvXWRyvxPoBlXVTPsgW/BpYhLPmvlC3G9QO7jaOkyRsADubzTSsIAubdbGBhh4dplEXJ0BorDxN73Ocv2o3t8ZTPntxEqFQBgNwTjBWS2jscrmva0XLvAQZ0qFtdqqYmgraXLbhGjRL6gk5f75h1tgvNfgW23LXlAVe3FRlk2k0myYKvvzqvkVtTdjCaRxFgVhrqIEWT5DGDmqGJOFA2/FA5/FRfcCZn3YLhEPLeBz742DWQSscJEZmpW72hRG2KAdhTwDB7l6rkG8rrEH93YRFBvrXaL29Bjs0moMmggwIn0sJwHTiT+yomxOAfa+JbZ2PH2bc7ZEaq6uWEKj/AR+EgazT7PLBBeU9rTPUDWsGsUouk3X8mC64gdeSNYeFgJir26MMyNUYkNtiQGPF1ziKvDYDGlE1jaLjCHSfRPZu3aLo0r97Cz+ejPfi8xL4V2O5aioVspE4LJcJ2sgkF2S9OCsqo9bCnizG9WdgAWVifJ+kcRBF8vt2fbXOb41+uZYIzItcQECKl4gFmMu+58fJ5fAZDGuROiBdAS3DZ6kPC3eBv5H9D+rxhD+FhekumKWxm/qyQJRn5nCT2cIdh23WzzGY3IGMyq4BjNIwLuwG1gFpYWp3MOvUjqNFcEwVnQqXhUGxyKxbELBye022vOkuOqTw8PXbbmWV3beZCpkiRPb3aMmnq/x2dDcPt1WufX+Mk+mkoSdp1cnlpB46HU5pMknSE11znDzsc9KlsGx8nmZFWXE/0v3tEngDaSMJWNM4ShOsB11Uxsp3OzUcrzHW4jwOq3BU5LcXTf+eXorUr6Ssml6uBClq0iqarcsN6NbNAWpWDJRIKrJk0HYVglaHjATHebXbJK9AF7tMLsS0TlC/6RIi3ehusSZhAYBqB6LkXrdzujxlxnpoLScPVnfUpfsQdxMe2zGp1MFHadQn3dSeFNePsTO7NLGgoZ36tTa6epQaEd6h5KtgFhhoEab80QXMSdNY3PNOWCxkfJsjCB1PlotrJ4eYOsDT8t7Qu+gVsyageP2Hq2SXFuF1UrK6rP3Le8N+5v/3LPH8iZtMp3vkFO0S3MLmhUChaDYNuh42rAyFEkgv6VvTwT7oeO9YjjvgPbU+DaBx9DAhqtltXqziUrqLCPugrJpiDIVKGndNdZC4SdMQIbat8fG9arm8UZqLaXMA7xQiH+ntpMq30VLoPMCb1snJtkS+QiY0vZC+D+AdtH5J/0pArAuuEhV5CfjNhGVMn9JsJbZUcPvgKgF+4iQzkFD8UXpKTwhjGfWNVZjl1jo2NGPdZPAxiWVzDrCk6b7+SroF/8S1irozTcmgkkLNaEMlrE0DKlc+ouoRFgVg0GNjDSpSPnhboN6n4VQ1N5vFgd4vVwd42UWauKkqO4GZTgJVdgt8s4ZxupiFYVSXFY+1OeT5QlW9RGZ5kyW3zKCpeo6stEgSNW69N64BiWEkqQtGbz1XXgLaxP5xPbSwIZwP2TrjJZEUJfF5usWLPNssegzsjlLLpJCldDGzSFZZkqLkMzXr2rGnq+ukbpNXUjp2UHXkjfqTaLaIXbdGjBOG3ix8kFwC5p0IWUsuzarkK0uj9pCIfVqaZiZ1DnZbULIkLBOQtiOwmkBipjD4KmlyKg4rKIsGvONwLz2FV0BQWqc1f6KuWbRdZBFg66csKfrWeGhNhvCvM+iCXWuR9skON6uXXIarXBnxDl+7/BPY8cm9xKtakhKpeitc1Tnc44la1ySYQeKQs5KpbVO1O/rA4Ih+ttcb1hiuOU3L8Ar4oFfujXopTao5QlOaQYH0jsH0mhXJu2AizaiHb6hWc/4RjntXSh6U4/MRV6o94yV/F5gFx/Ryarx06V1L2BLc915NaMIYa5YjyKFQPePBCQgxmwtH+dKGd24gSDTOrgWZ1nV8wdsWIF0EY6HFUzMnbjAZ5DI2lxFVRa2BryJcQkAst8CKWyjkvVT5PQJVM1hbrqAizFb3jeVeQ+pKZk4m41+AruYkxvW3EfAcermv21PbrHVLE78xHiFzV+GaWrlvjLaD4yjgralvogOLMQcNLzRsa27SvRJM9GBVxI7WYZ6moODPR44rkARK3NV9V1vyo1WFxgw7Pm27/QE1ikTqRXMGVYsdQ8bOIhhVBhDggsrAZNxkSYQbcH8pX9rOfyo3BYBfWn8pByxcx1QiAn0Qy0VXJQNrK1oygIABtLdlvUPHWzkIKv98pvQmxRpqdeOFVtDajPDVsKFlNIpcImBDQ1o2SuCrYUNlaPWDMSFN4d0oJEW66fDRtDekOGFtzFGzWqzMr8xU34grbMICsCQXn8JVo0ZTU6P/pnZ381LVkQTh7I+U0gapu4PbLW9AUY52I9rBF2AEqReC9aH6QbL70zKscO+WkWrDSFm4AeLKShYX4e0aCIdtwg3gG0MDmOiiJqKGQtSEevig0tSsMc/KPuk7Q4tTAicqMZsDidEwjTS9NZ6CPh01tOn9UQA5tZ7Rbj48VPlmMDxeHjla1bEaDteARqUCm079ODhRFlEtY/5jfyodZocbQifDldRqQOeS7vCOSQ69ILH9x0h+nUEeZAJaB9Yiu9R2uZyJtLCWWYlxAYS+VX6pQr2ELca3gRzLFbuB5HD7oN03tMalvuyj6lovYOUsAAiAtevumKEGZOPTfYdbqelc5w3WO4+N1tSO5ArejSg2gktofQ9sxEcv/dOLSTobc1xkFajfEUhn9M51TpRQDZIIeEq+bgQjzdLYj7hFIEuM0D2nu0eDg97MkpQyPSzDp2/IGPi+EgBX7RhSPLfJKcSn7XpA2tM07xRWZ7DYy80JsCYeZX3v6+Lz5HpT7czFVn8U+G4Sg9Yb8ZhanU6mYNB5Wv2fkiKvv4IpGS4WbR1iXBu5VKcCWTpUj+FdVmqPtPetPd+Eq20iNptt3GzuXoKCL9N2xb6rtu414oXFznOja2n3a7uGGBSh2QiEcVLSaXb/8Przt+wF1xOyNIt4FKlg6sn6Bp2TD++eBsJklRVk4MQTYxVkE1lkBF04lqP87vA5TsrIdGTqlOvWZXFnEThXvnrc7i+sEkFGYz2MMKj9ouR4qjdeZuh7etBjSo4rFVBCvBS0b76z3NoHln16YqO4YzP5QFtakOKTIwoPNUkuZNP7PU6DJGk04o8X/rTesHacie2l++4Wbylm1kAQcCvlq5W7w+OZPakDPUN7PHYE96OmaFE/wmd7IDaqDgPSWGPtJVxso6ukKxi129Noa4QyMYlo4rY3o066tojawSt8+ep+ER0/YNyXQ9UwPuqwy5jPrlhVAxwfmDPfGuQVzxb3hzZX1PrjRfnyfdQesIZk5XLPrst2cFmgfX7M9DoO7dFpzvgDW/lygnwRlNJYVVq3FrDS9WVjEcG8TZJAGeat+KbpkfAmnRPHYj2UyaVkkDpozcgQtU2HvaZJEiNUPJqP42DuvBw5LSISw5MxN5yAaySge6Mjqoa261uhHbXbWYeAbSTz5a6S5ncK5ujiEAZSx8AYJ+266/y+kxeYPANoVwjl6ha1rUW4XgPNmwv66dtbeqSKvvaTNEpmdkt36oqFkX4+UEx299r+KPFSLnLT7CYBTTrCzU8eMlvy8xuwtKVJHoJa1bFEGguqXjHcYjAjnR5mjH4XY/SbIkZruynWVVxox2Zwc7NYJ0u/xu1NWPRHvI9BOy7KDAx2W4MVADHJufTW9s2yXFs0Q0P0CDm13g4PvVvMpi4Qc3jS2lFDt6EOEqNNYN6H2DF+5Paj4+q8rl7DtYXVubuvupCbj2QJ8lhAsLtm3cpoV8RlV6i03nzcNvYWOSDsej5WUy/e6FpU4mH0SKu9DVgjdYN6lAB8IBkj7EdHxm8+0YDkHRbbVVI2mUYTk3XBQ2Eej7AceX0c1GPG8mRruCN68PCpmKlmIK1WCUi7km3bRqssbisa6+JG+0ZLq+y+ZWG2ilgx9HBv6IutQOg2a5UWyyoJizWAJhxVgmPSWzDR883HaoY1U43y682HKoJce28of91ss7n5VepKZDDVoWGtkOegM+jFaS7Ypnayr1tctOKV1Tdob31vEqf3gVEdevAzts2DcPDXq83lRVun0VCg1bL4GZSGhhDNpqEdNLE9TaZthoyMU5R3D3jhMHJvoLoMQTxvjMCsdoAHkWW+SbinpGSodkI1QZn5phw95mDCA8rrtNbbPvychRgWel6UOODW9QfO68FTb0c4kCdGYsraq4xcOcpVRmEYD9uFnaStN2rlZmShiG04aBOLTTwhkv5CRxMb1kDqdYUUjmMvCo+FFAbGwA2dVcQOGZP9GI1Vt55NjXXhhvU5qmnoRk54wPeH9Pm4Q3J+6zCTauHRgTVPiOFRrSfxpdoVx6iPhX3y0N6fyyadO45dm4DAdZvbgHu9b2u5vQZeqOJZEKMKvLxYyHiLyF14C+VSdwJVagEip7Vx29o+tfd6eSRecw8XXjJrqrZwWzu32Iu+2Twxe/Kb285doUdGHNfYH+zVKNbQkcY8vOMuTdcZTzzUJkBXGvGZ5/3VWzawmsZJY98a3XGdW8g1brSzNvPAx9i1h5yrdhCEE//nhwTPnelC8hgMXgxmR/BUGIyVsAiBHFmUFdEqMaMOzBLk++8KALEPgKjNcB4DwYcrYys+wCGAPALlJdzVYXxmndsww0hxpi8Lg3ixAO64PyaIB8tqOwnJLHQdba9qppEkvEOfnQAwLvKNkPp9GC8Ml+Iabdv2BcBXm+wpZvL4gJbY6T+Etj/4JKTdkBWoQ+pg1j0ozUy3XT/4RF0glD5seWH43W1fa5ev5RoICw+x1Za3OMYm27GACtU3XaSGm02R34QgbxqynXwsZhlTZ/rLtqyydCfDcOekiAC/q26TZP0YFYrL2CPGaBinUdjypx328kg4mbR6hP1UgJp+5LjO1LYbfgbZTsMrKH2arfMtncfqygrE7s/iHB+bgc0SV4HR02M68YXXgrkHjgPJpdQcodYPINdULKR/vdOHqa894Xbs3PzSmrdW+a25y0Eh0Iq/4F5296aucneQoaz2IWetTemWc8toHw1n3UPrdXpN6sMrqZdO2vHte7NBY3+7I3yctJ5DaoQKJDeZ2TjyRPi4eq9FxOzNUVWZVBYo/ODDbIzpeOaHE6E05xg4/HjyDh6w8BvH1oN0li4eYMu6bTq1pQskX7Glr2cn8DuyEzyJJXecDuC9mI5MHTsE95PFj7lRwBoHQwUWJhoSxOmu9uEbk114DfF1hJFSV10O2n391cLpvddArgUHX62qIHGJhEd78Deh0ExGEYiQ/FrtjhntUACl1k4UrjEQSdeCfP+koyaPHNBqxskqg7WvMsbopTlX4k6DKglheYLKdJOVW5CJHVEVYZxkIOuL/FrT2Ts9F3TgrlKBxbouT4ETkujj5LDVaeZlslNnoWzlOKJTYB3LwzxN/+SjP52HfRDOM1J0TPZfM1wuohoeVWPTtGOPtG619iW1Dh163snhc1uCSuq2NOnUcZLURQglQcdTZzY7aSsK3QdLpG4QJ4vtZXPjpWVhNzdfurmzZAV2Yw7txgzrubAewreGquPAd+Qi4vGQjqc5Y/aHqndEI3CVMwgO12nHG3BVNBBm+ftt9lN3lhP1XQRHPXxkon3CeSbdqaqdhoI9Lrr3Vt7/POlUbHmI9XAogdzhfX9o25YP4NDGrKjc4ZkODnmmH5eOp1tjfq8HtXF/rNKQ23lUdJMl35B3tj3dvpDhkoJEQbnmGkvLJHCz7M8WMdNo9qPDZt7jSeNVCIJED5tq+LL9bmOHKASFFfpcsogn/2KAQdAaS237JTYtxynpAzL518xWgXl43uAJKhxKhFGaVVKTc22ZyWGg5SQSmZP03B3NE+dPWUX6CUKHzCG/mZSIvLmBlpQoPGmcakHJDcaGD/OYV0sFlZZJzx0ozRxYF2IElD9unjSKjjuKOm5nUa+r6LSzqN9R1PU6iwYdRaUCh0Ub6blMDdFpOxLqeof3V2YH8udQNe7gB1WvaMjFh7nQ0axgByJ5BFtq6bgSotUKFoQcCZ2ltRt5rfy2Q78VI2ZjxOCBWAkjAaARp6tBYN2GRStzRKD865JX2LPFON7rFatsc98K0Qk6WZdggptVVn2sr6E7FZo8dBgdTmzEYxkmh6Klj22KEic4mAqn48C4KxwxT8k7hApt66ylOdAiqaJl7QNpaMEn3aSkcTjRw1mc3dxj63NHS4tGCW8es1nYufvS1CIOsDads2nQCG3g8Kr0PmzX2uiHTAOOT1CeU6l+SelHyWhPWrqWMY71Fl3lDo7jMS5pKk4+6Q7767/vj9H+kpbBzeOyEzmWi/kXRVyPax9JrUZtjq7DzZHIyboMQ5p4tMr6czispx3JeGYtjEvKMWWiDvVDwlGKsQN1OqVkcLyOd0wGHqjTJTfH7vE6XQLUK5s4aEbhqiU9DlSCJAocfCSJBRqJOVNz48KZNttkwHWrLF9/mB8pUF/txdSfHuUsSO/cNVxnvDAgsaJ8vVa5gQ03ihsGaWQ3QF+OdQ2E+mpwGWFzN4Q/uXQl2hdBOvFPWtsg3aBhl0chqnUih+vcgfIIdPSkAq1lC6My3Bmatet3pkztxuB2dewUlllWJSDSMmXVX2PVkllN5jXRrYgD5pjm01PVY2PKzIxLaEc02wt8W4lKCqEJ17tbzHnQgDist6ZiPw0TPudAzUlByBMHdseS/jcZ1TvsY1HWDKUZNqIa9MyteuBKK5phk61WjzpP00gGK+t2pcmexUm8aEdX1/nU3akf+7OjmQk9kci0lZ9NbHQd8z0Z0R0fnrSlPWbZNWaP70hSEs4WURQ34hcsnlIMa/EzbSIDB8Uk1fkquL5nRmBoNS+3Kj2J0J7rM2SkNx/ulAeKiKpQUYd3MknjabuqHKbYs0fVdkIHNh8KJ9DsKKwuQSi3C3ni7NHnzfT6S2nLHw8YaOtvHq5UHmyhubKwSVhwVx05C6Zp6C2mD+YNmbCgI2jHmrVjduoOC4Coo8POiW936Nhs2shAsgGtJWjnCqhFyCgHowCPRJBMcwJydzTSUkAbmDRAiZ0ir0BS98eBHSeXUndE8DFDqox70NI6dGcEiZMqzFYl8b5w8bM4Duvkd2ZaZLOnJ+a9E9Ta3Ya599MdS23sepMqZLZ1nm+S9YWZ1woBpxkRThpHirVw8bPslBPfbIaNqwh82Y22N8i1AG1f4LGZ7I65Thu9HZH6jgZa+XA+vkOSXN4QIRuiTaWOHW7tBgk6FpNdJ0YSa90Jaxq84hyNqHCm2zNH5moWaMckiKT/vc2dhw1jOQbWeb7uWMrXRn0Lw4gPRj/4prnfTNc5syldJ+eAw2eBG7uRO2ilX+UR9kKDwjsgStZXFwGUmBcATydR5hgY90A6gHlRi/7ICJ32LGthwGbGV1Fd/CKd9+FZSsZJmDrHZolvgDStUiOoSUvg3QDi5+AP0wMDxJaIpn+OUU67lDfFhHjXy0DXsxvJ6D/ETdqRzrQxSKhz2zqJukiTceyquyZOGgEYUTrTLqLoavZ6h5lBjUZTO0qj4FCjCSp/3Y3mNac0vGy6jfRJ+yqT2bS+ZgQjp4fGRQ1DPah6WNv2w9pjOjQs+IM3newfvMFBFtJP/z3trgcVUvO0evs2TgLt6hWenPsg0NzXJXbdKBjzaXdbGAfBh7rkGx5axscRiAeOj5d4BJI6wdRO+R3uoMbmpkjSpChHRRJvoyQeXeckWPijwC3mthsaWbCGeqT6UFe5h7o6PGw7T2vRhUqycf0LigHtVjGa0XLOtTT0aoCJAE2WQ2BSlDToNi+uMI6FRAN58IHjgKDC/OZrKlFGRZKseb4gTG2DfdW355TZ9UAkQwQk9p0xz9YO1uVA8fJA6lpcpNdhoGK/gGA0W6z9TLi4o1V4veljK0PXCm5uh2OQPgPmBvpJFJ7KE3MPVcthFQ+MyzKCxkZxveTFjTGtw9tHCh/qg0vE9ljY0tHaF2OxUJLBaDwYDeqMA/O+C7EzKleoCM/oaLt7B1eEdHVVFxrdkezUTc2PON+ZVqPrlp2DTKV5rZrUO43qj9Nq0f3X0FsPeJMeYHIwrziHIMSHwmM6DHEzaJUMhV0ypGtXyqQa8rQw+Wq4XQ1X2RDWubh+jof9DFrjkK3zio2y+pVav6yL8zOz+qdWXJVOj3U63EZz+09OX/KrA09f0s2Dn5wi3s9OcV+H0sS86qnp6Bnv6SIy3keP0Qk/fPOqJ49sQumXUFz8+8kp8IRsU50Zd02Viuvg0YqrrAK2A3Z5AkZUsgLlo2TbEh4WO5EZr6uq9Qlj7DV+rii8rtiuwXbPcadzB8Y7MaQF8MESrAHQchnoOEmxDldg3y+KkHLs5aD+JhXyNYbJt0ueL6+fbtc016w/YPfQSw+AwbsAs6jqncAzcKWyAphc9or1b7M1mKEWPAEvLeFN48Vf/8ru9wNV7du3UKa3rKrN/OXL29tb63Zs5cXlS9e27ZcwV1oPf4SS93t8hsasbZWt4MUfTz6BF3+03mPneO/jUNz5kxcD9uqM4Svr/RbQ8la87tffT3jN8EDVz9ExYmEYYr/dyuerlWpItJSUETRFGYygPs4He1uhHOrTu4EFYnMFS7L/8vxXp2e9X1+8vByyCLvq3/d+1Zuz3q+Ax530hqx3Sk+rih7O6OGSHn7d+zU+vN/m/Nuv6duz8eyktz+PLiQogDkcVRVCD2FVFSXhbsh4UBw8rLerFY3ynuDkGMYjLfAtzqMtJui3QH6B4H69SvDp27f9b98OgRldUh8MzSHW5xXP8YjUkA/9guUp+26BpwgtPBUKlNUnEAYD6sAC7vA5PGeLbZX0tYqi2SxlfQ7mQIBrhaCBr+MvaEcJmxAliwT0yTU1ii/2fOgRLj0cIQ1GDhA4Ikggqm0Rp6TWBETA9YFvqPb1EkbLMD2IVgJ3CKvrdkginxD5TVgtLVSG6DV/AsGO3+UAxeSk15XWSpxdYtrKV8xtzUea3cGyf8W+3V4vkkJSUZX/Dt/3eUUTFy//aWT3/wfLfjH47PlLC5TCqk+NDNhnvDWUKxEeZGJz/kIbXwk6BvXXAs0h0PhrdvYKBO1nrPeiB230/vGvf+sN2As+rD4NG6SMgFU2IQYulLxvSMfDfqhZwSFAL4uW36D0Yb/6Vftlv3dIV2RCWewNePGkJJ6A6hwlrWNpWNLaTmJSQ8Cwi/NrBhZEQrf6sT7wUMBvsRvDFJTIGtUVFXgYmmu7JISRIdJI1ri+sEk1Z2BLslC+PTs7A9tKn5q+Nr2MCvZDwJt9F8TuYjJL/YFeiTeHdBLKF/hA+EWe36/YP8H6piqOD4iu2F9hmlTZf3oF/7zorjAR5QNVQQJptOsNBEwD9pJ57sybBRN3FvA6e0E5HNWfw1rdlhy/8v4UOgtRwNLLQWDgslxvN5hcswzTBCQdQ9kkSifxalcjt6IIp5o+FHaXMHOrRHAvA7kSraQZ99P1kF2Xg/ot4GOZlVZZ5Zt+PWKmmgOORHftAtHKurLUfli3jJW1JpFP8RYGNLiibkK87ehIwa21fAkjA2mN2oLRgRiaqPyLV53VtVn4o/Xbr75Hccqb+HbO7uO7ObNhEe7mbOSAJMBclrhm/+V/BNmBrBceQD+slj3R3GtRyeGVbL3O31QdsEQrWeWt2Y/Rzf+kqpT5VnXzJ1Fn1NXPf1GVbhPZj2BR33z342sc4nnvW5R+r/Gft/jPn3oXvMRVskPKuRuyHVHPu+f3d/vh8/vd/h0vsF3zIvTvGf6xSFPv94bEQTZ9zm4FzwJzNiOp2EdmP2R1w3ecEQKv2tW/7tgpu+WvTtmSN3Adrpcg/0JieOGQLZS0QEYZWndsxBbW3UCuVv52R293Ayl68ujqNitJPGcFtiCQcd4XPwDSOLn7LgW5UGBbwLN/ybwLuUB/A7IcNN4RiTageMzGhIZqSFdSWOx7ojZgeAzPfaEMx5MgJUP9hy8rXLKoRfIWLnPQHVN0Nw1JcQTSrBfwIkWh0b/nGKPKQ1j4X0IVGL84q8JQ5mI5Af++Jf6o4n9Hk0Xz2qcX1p1oUiBHlgbpcJPlW2xxndwCKjf983PZxJAAvLgwaoBCh5oa46UuNK2GmA3gCz7aJ/zXKS9uYUqXaileviDRKJcsb5XSVr/ipc+x1IVcssgxOBb6lNYYBkJ/dwN92YvRACUgaBeKiyBQVxo2Gm2ogkLXgTJ6u7Llc6TgC2qFlgKVO9GKYdeYcnmZpVX/Hkvvje8cBoluC9hXo4l9k4VhizXfEn817REJAQmOCKKNivUddMcHS3oGcrlzLHthxXcnzcI7WXjXKrxrFQYjSKevNQx2rY8EZ+wXkgcIBiAKoSVT4wBdC6Ix+iBoXDY4wP5AIm4T1XRdF4SPrDvsnlkNIE6Dm225hJmZEyzAPtfaDHH87g0FWYiNWlj/NvvLFRhwIWZFL1BJpBnCdOkJqDtRDlojZ3MgrHHF4xucINpLojxEnMr7X/FNYcSgGPKgZgKx7KTFCbC59mpH/njLPmVLfYnGyIv4gv7dKg+rwCOrrL8eWLhZXAPQ4gSiEsjksWtWGTlGYUzMJAr/MVtXU1mYl8H+zwW3AdhugaYEE7og3mCyDH7wingG/3nK1vKnySqwNN219Qpk4Im+JPBLxtvIeP1M1CViRHDPswuUMQQb/Dxl9TTA2z41ewryCOhQFaFf+AlMRNlzpjMmWQ2+gqS4kp+oP6qHZsCJwekWuDCp3i/ZbePTTiqr6SoHm5tKvWS3g5PDy1/IgQMMYPHYxb84uvCPrOiuVSoFUYJ2Hy2Mbh7BVQYrK39HQRJ9rHGkQRLVSHWSqNZ3ZoNquojioHsxhVTzwuTr2gdSDxpVDd4OS0MVxVJttq1zECWMfsgNtUonZDkaOZg7na5aqNGHMWiyqCMCUEg13hkqXDoSGjJrLmACuiQGqVEi/4CkqEs1OQQNP02B1ZJle9MCwXGhs2WuYYnGWqPlYigwaSjtSKO/4RkdDA1RqnWwtOM+rRF4GXbJQPYKbAPQIHH5h11yTxRAqhWG8Y9fipvIMsDyKtzhyV2Gu4ebki7SiFZgg72Mi/CSX3uATL/cbnAHo2bw2MCPmLEfoMY7DYZMsvnsJ2SpHmj1lyEunDGoiGu65EPYQENGXl50/X1ZX4jW02WC8ONQwwa/5p4t8nD1e+gghG5xc+U3Ocz6O9zofX6PYgSB2MPvpfz9bsh9tmBWaL5gqF7kK7Q1smt86GFsAs9325tzKPcwqCYUhLKydkgqouX3FrziOAAqdb0T9vIlSVG8tiqk5Kf8WiqGoc8gTXaodNNRNaCX8LIIrzU/GLWnKB0gtmgUXwNlWWEc93vquoTewFxCRPAKWYQqGAw8KDaMRYAbrpPi9z988zUU1rye91zXnXOxDDX7/wnUeEGcVPMt3b/Sz/hC01cZrTBOCoOBhUmE+j0J377pPkRrDyXAeY9sDpwGUJwr/Iu3xtALdOwD1vEn3Z1DL+nCIPqV3vWAK/JpIW/kRWPgYu7f0TYIlBo9v8di+3cGRpQKX2rMpxbMOy6YuXUHfxr6P1bjytn5xaAl1e94ZbIR8Y9ZWVQ/313wFjSmzYehvWCsVyQR4Md4h2zvTlA78ABcei+ZS/xv1/Gab4Dw1yN8DWTOA22Md8XdXDkzA7G4XzJvYCwnhB2ngXZA7mDl3MmHHTzs9iakfJosGrD+ZaAeGgK2XggdU9qrr4WBlypsg72rD6r0n9/faSxBYmM/wMnXgRkYS+GP9PIP1DTxdEHPXao2TnDNKV+xNFyVSZOkfgeL6vUN978n/O9Zw3gE3RLdQeK7xR/R+i9Rgfqs83W/x1NL3l300Kuri1Ihm0SrnxGJCGeyaANrggVi3Q2IULo/7gZ7o2GD56Fj7A9q5Kabsxsle+XpF3LhURwOvYuKx2FB+EwIxbLozu33RERmnN+ugRpaWG4Y6cas9Kl0U7PDIlJN0aw3Na6q0PU7MZ6GCTekUopwHjcIZHndgyDIJAxt6J44Rj7EQ5DTvHWALjz0B6HfbnpDgzgM7t/0295cDnUuKh/44qx9sLD6VDHsRFe2zjXmJ7gUcr/2ywvZRpxgYDGQvbERwXeDHjuoYZcznNL0knAS3u9NzlMRMB6AkpRc8wrZF2/fKp7FVM4C5QynVmBdESqQ62H815DxyDXgzxQdh8bZuG1Tk0bXLQh78pbBnuSBhggkPvhATb4dDtWpG7l9hxUbbLTIF3kldAUOLzoBVrnZJYbdqR7xqbNTPnCS/pSmYB0t8wJ3QflJ1B73KPdsa+wn1wgdwSJ6wioW/vOFuNj4lUDkSc3Fob/KcNXTRgwS66vGjo4kXhq+pCnqTT7w7d4NkOgGVlK4vqx3AXTBT/UtikCwFC28MgXY5m6P7cCPHfwYvFNLGG8yA2LCY5whu8ww3kYEK5HaSciHVYzX5lHcUrhjWcUwtRyZ3rHFfiDPL97Nx+OW0CtE5ch1IUhR8QsxDrEhgVYH4Qz+kqKw3G3yCgYNGgS+P7fR7tnJJwfUtDPc65TY4HuG1JPYPqzCtdvXa0B9rTXcjOIl//AVLucBmJGfspl90gGk3DUZ8BkElasP//FvI3qHXvJxYKPH3Pfs+mnEnKnWoiCKcz6VF7rhiOTeMXfioMPze+xkj4cdtCkjMjxWadSuVetQmy0w5D6ti29Bg21TkhKfnJVpZRUIN3kmLD704P4GzCd9a6zZEMrhdiuNPShkV4LyPheTK/Yq+vevaZPn7RzmaYjbP4DdIW5RjWb2fnAOxS7YZ5/h+uIc9JsM+eSKDFUKBKcLnyyGx3AwKu/8njaYJR8R9uRQ5DXcX0juiXW/wKpIaChk2D1vQui/aKa6ttR8kYtO4Gn3tbROgZvc6Q+7P4NYlspMl72qTAkU7UaoQ0+YqdCMtFMRBDJSqfv9O9ONSfsP9xSXC1ACq+fauQMQYiQ5c+CdSMrA3MBQykIS/XyoYJKFFW6HlAhuaXHMkTcUGF+/4Z8xzdwc89fXG88Y3eAMmWVZouXrZqtie0S6rImf5ughAIDEN1BDa3sCWgpxcc4lZ6WNFxhmdw3oXtVwlBJJszIQPdWN2xShoUWVUMMjKnbKnGQ0U0uHPr3QPJxYaFQ/686wEu24DAcNE2Th7ADr6EtMnUIdgNcGAMkIrj8AQyE+1ed0N1K1+U+a3IHp6kBz80b2BFOOHTlQvn/Dh0GcUI2Kty9IeVRX4r84oQwaBm3FbVKCe4x/u3a0REQT4QQg0HuEDiuEYmx6HhDwctfXw3qkGdvDJYmC/c6Z1ziAVebOmY4ZQgesNygEknPn0h/d4Kzvuus1XBoN/eFurmM6EObwC+Z1NIeBBx2KRbKuO2noDo1wF3T4OLYt6ZXLNPFpLiJkRGiNY2jDSJ2cLGkbmRBMYRcfijNAvj3geBM/W4PFmwBN3LUx19X6nNUUFnQ0i7cDPgmHnL8egkCNFjqeHeqvu+Wd1rLmbSrR1cQZmKJ0sqiaXKzlvxeMGW0BVLnr8sgH+zfSOfbu+X15189UpJYzwAgEXBDGu3fSMcZ6Terd5KudnHTeHRhieDoS4zXotTgeCTAICdjTD0n28AOfvb/+Fc2gXvPEJ5UQaYA/Yz2feRTOJVrvNTKA4xQSOcM3mWwR6oufKLodg5RMI6/ELfudaSP9Pi+ynwC9mAI4LKR854fWQLwLeS5WixgiHm5Qsh2qNUQ71W5I9iK//b0U7i4QLD/EJRmrWJO4HkGoZhUpLb3ecckuzJUcLSte5zPmIsf39O+1SsEZN8EmBdqnGlgvWPDRCgNSL0Ey6FhCNq0dZ/y0xUPN6ePhpI6yj0aCJI+/EFH41xLRiY/SKppyGqS60EoMDHJFoKF6dBQk5g6s13H1t4XAv2RivvGVxDjRgBThB6QqLiAhugvB97CGxDwhA4jqdRgt+4SRId9NGrS9eztFDbTfpJHBYeklJNe0llyKdMD4OSDJ+AbGU9gwzeFKMcwDu3faVOuGRzfYTwKZhO8R2HDx41z0/vHP/7V30ggxaW7WcXzf2cik7/o6qekDMNn6naOXplNNnaXFWLkHnnvdbV2tEI71uhngvneotd2hGJYudoURmlr0snuSxVOnguVpaAJ+97CuAz290LScxyCehncA85xb6rMu+LvGeITi0qmsADpx1KipiJ+oncAa4LpJrUl4j1BQtA1TtDBvkiK8TOpoZeL76L9DRmAPZAC+LqDr3StzVVJEtAzcL0WAtEEEAKBo+wUJioz+NpzsVE+EOPfVNi7G+C6GPISWFxERZDUe9wO0vOlmYrF9yHczSGchf4w6H0IbpYAl2mXDIYfoLGWbLbq+yiF39vAt3AKsjnBbhOuKp7GEsdIZkR+MFkEZWq92GAHL/cU0C3gCmu6eZ3QPPVuGP4VFjLHucZysh0zeSG8x5Hp8J5nXBtUC1CrsBi1Q0LMwfpwPZ0hQ0XjQ8QGKB/RZLvNb7pbCMJxqCZJZxHDzwCOExmJv6xN3qxhjksRuEHZDEUv5GiYQW1/nOrJW+WUWsTjBwwM4TgDmKSda/tg6vUKHTlSBdc4DMtdNt+uNlFol8Jw1sHnHnVi4MMeOY01QlHjjiT+1fM8fGx5FlEDaLuqNOn0gdnSlzNLtC2yfyMuxxQrR9mZl0AYsI66bniLfYnevemJPbN9jO3zYiQfiXvgCH/j6lE/InfB3H2MQdugqc1F1fJYsEi/m6uOz1E2iOO3tey/P3hE0QmVGEqhDk5G2gCEQPGIR1WB5BI+vAwJIcU1g4M0Y3hS8PIdLXETUk/rpq57lBACG0YE4tbUZpQXwuB526AgEUDf2/kjHzqzZpR8E/iQ92AnwOa2L0cODmrUGxW9+0nqguJi6B9TNYRjxq943z+/TfgmTaFtjb4A6IjbojPc3jqN9C6aNbz1hSUBfnue7wUK+GAlYHct/TPc+G0HJ3/Omg73W7MKL7NhuNuvWL8RVVa+EgQGEw92Kl1wgHCMTp4HRaQujvsDouMZoOIuT1NbJpDU+E50uR2eNQXew/1o9+oHx1YFHra7nGl8nnlF3YtZ14VHDW5qmTaSNDyPtZ0MQWYAKCp49/PDs1QblK7Ih69lDyTEHw4wfvGkeqKtDS5zAiCsxJXNIx7iAyfbpTA2ozYCnMfLPwHKnpvYW1zz3fVH1W7UmJLKxqlgjbkN8vzvlN0wp4sZj7Fc9FhGvxDniKhR1EuVlP8TWYpyyaNdRBHk/L0IdTrFgwcvhfQEv2iNzHCzuWt5AY7bnwGUWMAUz1OafTWI/GvOfeBbHC3sX5xh9M74QHJcrFXXAzVDwW9oqNVcSyOtsgwdz6vERwQbmgIjE3YEgEo3H8PEY5dyJAvyZt5il0UwjzO7+Aq/dX9DRH2+70d/Tuxt3DM8bt7tz/HZ3dqD1FwXJNA0eHl5Hf0G7O3vW0d3Y7+pPLC+hgslJVXzLJu4OdIiMhv9gNn9Lb/Cp/qBeylf6yh9HSRy3xcFYQiGPRdZBMk1lo3EKlJQAfsSmL06MxkV4eyEUk0u19ERsVu/s+T2WQC6CysoYdShUVByghtOXl2fv9NAysXOEAWNckyyzSqZiII1oKK4pjfEtKva2jFYXgchQtdZR8HzLvHu1OHxGHY9Po2PzqRuDIDmsi7hdQmY0YY7348jxNbSPx57jfwjnV60GIIv9rx0QybOv4cH5s4Irnob+oquSDXVcy1/hhbeuNWVjZnkj13LhAdnV+Gso4FvBaoQfoZAVjMb4Hf7nsPHI8n6qO0nTxJ6GilYpYn7eluEjhwsp6LgWU+5UCShXIDg4IJom6TQJgyeIpi78j38cuTi26dcTNnJ/HCtciebrYUR4E2I3RdicIgKkAIR4xiniqG461QCSoodLbJASU42WFu4kdCZQWi82apdLvcj33O5WRXGYwAO4jMez0Enbiz1oLHaxRmQ0Cl/FEYYL0f5MSe7TdhzK4WBMavA5vCkxQvdQ+F50hywq2mkhe8L+vjRiTbA1Hv5p2FWXjbOqlNQFj7skK+AGPEKixABsOu0WLvKbxGJfyagJcvudEB/hwSI07FKak8yMcKFsAjK+RUlcORukAhToikHBwBleHduyDFe5Ev3UxF5OqGa4pf1RwRVIEoE77Z0DhDXQjZi0z197JGiV7sffg3DXpRF/5eqC1Z2MAz98NBBFbWX8+8Fg6OijQujQAhqQrm+63s/8Vrnm598bEL1RcLuNulPxqH21u4q3S1PL2lPd7SHoW8Ab76H4n1v00qIqzArbjTw1gfrw/MAYPeo9tPvQKq+KH+AqSZhO2laMNsuaxdNhB8oF+33blUXOMS1dUzBkeLEYrt1txQIbjwF5U36W4YDQB4YkG5NCn2ei09Wp0dhmwTKwbxw/HINQpIzNI/i1HPme/mY0VgIwnE6mXoQcW2sHJOky8G6C5SjQZGU0m02DSadscqYgkOylq3UDf8cdkLgNSG5GehlmwFavJb0nEH1OsHTdGwdbc1VpTF2Xpo3SY1QVlo7Lf06XU23G/SBYJB3GfscAUT9xPGjnxpmuUJmAwbjyr65NmP0jWmbLgP76y0DrexrOJuEB/4WQ4VcZOhfXrSm2cYpd5/FTPAmm/qw9xSOvY47D2cKPgkNzPFmOgxvA52gcqCpCCTTx7oK1/H48mrKA2Yf+angDHczt1npcl2bQnb632RTqTZfw+B5+2CN4PEorqFo6S0NhFaWaCqvlH17Z+qiQCsYAvg+9z7juWj9qvczCcLqIOpS9NuM56FESlxTu5pq1T3roRGj0E65UdSDgSPGxpfS8KI2nideo4NpPab5RurP1jikN2PS9C1PoOLAiHXflsdlysgIV3oE/I4f5sLDhpQN/cbUBUwO2oU01MOo4MBcarnNYBMHDc/0U4wRWGwKFzGZmMhue+LmxpmxiEq6rOxSBuzqLLh5j2kDj5exB0L0HiUYce2uxjBlJBfejpYL/NKlAa9dfOi2pMAFk2sD5J0/h/NQarGePOJCjgRDPolna6Rn1YP7GS9cOfeaLfuDXzUw9w+IFMnPGK7CvgpvRRP8y8m5GM73qyFedThN/EU8bC0KsNmiPFoTblAxaUTQoH1vWdY6XFdOfrfEgQM6ZRoOKvRtv+k39y5BEgTuetWmtRdow+Tb9clEC6TQ+ns66qLWTJHxSFJwxiW9n3EFHhsixqPyNM9b6E8R5fE2hmjBdzm6AYkYz1YudzuKJyTtGXHdxnBuEyNHKhhPPNyGadrfKL7k1Sk4ONApsI3YW3bgBljd9DwvR8YDUQMnx3k8ZLDoQpVpX0ziKbHMA/iPqxdMomJnyDMRZsHRsvpzsjpmonQmga2ZrzD/VIKwAyWk5cW88bzmaaOxREFVL5UDS8W7GDRaSOkkQpd0cmLOQwNN9KVyfaTF2k1tMOO8ZE+vWCa2ppI1msqQ7Pl6yLgg47ijYOaOg/034Dx9/BOJFoJ5B6H0D+hK9x7/+0n+EohgcGm5jDELJ7R5wo2wHGR8qyhOVKxqhizVM6nBmzPHe2/R3Bv9W9ENXNfEOsJYk9FegHrBA1+2a8wDceDUGUh+DRjjuVAI73Uoe8U50gdaEPk2DBt04JMTfjxzSYQF6t3LwrqL3I280ga+jSYVlJlqnsKRdu8Uvgb+B0AXZEtjHmRxMHfAU38Oyvtchg1t0BZLQW05vgK6nP32DpDVeejcgU3WpvAC1fNJwiFGyMgyVUTvroyl3a84stePrBO19ZPfw8vEsvp+6nPHfrvoZPIqUfd1+HtX/8RNBypyOQp7Zhfu2eMpSkfpYryUjLvPblRZWgLHjQ34mesiu6jSB6Mmv/XivesYpXDp+ux+wMgpX+OJqP0An//n5aDaE1XoxZOf1D2gUlsfFhdgwwIgauVVgbraE9RbLQviRyC1aSI+sRHKcjuNU93nOInvmtXGH60fbWdjrdAWUPPkCzTZYd/gPvfizRovj0EVJRLsTJxz9P9Cpqwwdh9zVKBCuzQNmY12XFLQSLsj1CJ9E1Ap3WpArIyuFg8N3GU8sObX5SUKMs6lwe1XOFe9QzdZ9sqPY1mf+NPajGT8qvRPnV/eUyUD3VtYY3pF6T+QqcDp9YJejrkubI8IVPtEm4pA7jzwe4y9Au4Q/sAKBt41goKgmuV+IB/GNlwSegcX4v/jmz5r4S/10oS+UxWyx6Jhsr+XaBFaFwOIK9tQCdmftBaxhYuxEY+JX9S7W7QgwXirvHDzte2ctJuGpLXofu5V9SB7BhZKsNX5KJSDBT1qbPK7zNSln/o9gKvxZvFEv2pRMTTy/J2r5TBdG5J+avBk7gPgxQ2EJit1DCPcUHRw32c0dt6nQ1f2pGGEg1re+W5OG04MVUbnurhinSZDi1D2/1zlc35kC/wncITo8p4P9Owxv6u3lmv6cXW4TkVZUbBvQPiOGFQ354kVWWi/fofJM4sK1WLnMCuAEN0lRELflebZW+bZQCVawB7WC13h4jWrJJCrRMknrw2hqCes7L9Eqp1h4XvGvf2Xn3NafBhREMA39ELCGPxe+Px5H9HMcBylMHf7042ko3oJJEgBFUBhC6EcerxZ63iTAMIQ1+yWbXhjx2yGe/qMeQyd2ePnxwg1BsuNPeBeCYY8/gwXYs2PRime0Ul5la95KPAvtyYTKg5axCHjVxA5jGA2vOjb3fd49v1+LMDVDi0LN0f6CuPmYLBVG2iT5Qadf8z9fiLeiEK+jedtxdBR0wQmjK0DqckRo7wnZAVa5YG42U3/0Nmm29m1Lyn2DGhSoZvj7a3RteL8fBVpFRNK+uUXoCeVMW3OqZIcvElQOz/8c/jjSOOev3qAGic4geupAgeEd88WK87hZ7Viav4uTgVnhUeV1u2w0nrz3geUD39ctZlG4xeAnj+M3Ah8wB7ioOuhl/CPYV5/PQOZz3KBePZlqLyaNZ6wVeD9CTZw9H4mK2vmzofY9Mt5C4z57qVbc5phgapmUFmhfIlUf5jg4YRVG09o8VHbFQ2MdfMIE8Gsj5iEtMspXRDVQ/BeXiz4qZK7vDJmLOZxcF09wnzuTYAg494bMC0Apawc6N05BGSGqL1h/gYnoRuyGzgxCb4M6L9AQdKyByM56nV/niuWRUjkUwGFYTpeCaeiShuIixKHjPyZAwwlajmkfND2kfYaLEKcV1uAX9JO/piIOzLSDXjT+B15pK4TQ26fhaqE18n19LkGO8QWGKPkDbVPM0FPMaA3QlMYEGVCWR0DJ1w69BrN3jP/K1y6+RcMGvRjiHdWb0VgcZnfv4n0ItMd8/1Iz/qNVJqvv8yo7PN/Tp803RrM+dcL1+kJHcBxpPsw+ACNuB0KmzZ5GNkZiPKkzk4hGtfrXJFuYfO8N0gQR7ExtHzT2ZvXwUoUUz29P5vTByVRHGLQtWZ/945//K/taWpV0ZdOcW5nAqqCFy6VItZ5g/H4fbNwBnVD4nL0ZrYxqWG6Vg73EQnYd/pRYZFOloCxxUYv30df2K78cCvjb9QZGLJO4o9a1Qi2ZnxsIS75fTLkV8a6MOQNI6LgLApPwOw9AxQLSzKKhMo7FF+KpGzDn4FGlkn/6hRnmAQPz8IG85kK9/ebzP79WGb7L7HqDqevuRbbst/QMeP9//hfmU2K7WzxL2XtrwX+oK1nP4P/ED/HG0t582bsQGR3wEpjttWr5G3oGCQctT8yWn+lta63Ln/Bf3ZV8+0wra5k946ytkjvV9Rf8BTAp6Htm9P2MmhTNPMOurGeiU96s7Ja64x0/48DVX2roRJ1ncgDPtAbom4SRhxHh3NQ0ASp4PeV4VYg8GUfXhujhSXXwmHaDjLgoqXdWH2k7patiVFq0Rmm8IwbPgp0ZOdVOeUZFVYxu4mF0IRedyDr7BhYOO+WXlvCraoAp4GpCD0wjVJMITYZqXg3ZtfS85BsaJp2VQt50tcd/KBlMj1NND8+EiJtUkrjHFRfo4dqimM7Tl7wJ08PykpcHfkLDaAwNr+7SRlYmlz3K2ggaNuYp6TGVtPFV7zuRKPCso5o4F3n2dpnfzqFTKGB2BZ0ttlWFUaO7DbTPH8TNPiIF4Ss8nZ1FuzrQph7rGf/Ac9mXpy957bPHNMkP4Z3xVAuY/PBptbMyq4CE6G/CD2Np/bcGKm4jOkhilB0Tk172akKhVAtnD1U8QJudQxC1+OMIdAC8FVd1eIvnwHpn//if/0/2J/xJJ8SSTVbmcVIP7ZNHTt2K/JDZ2rF7Zz/gD+Amjv0RzRjtfFBDl0WS4G1SSItcvFAo4rb6oNGBbEyq3tn3+KcWVgcaepBTvN3goYQmqyjxLZCAyQLcAFDxdpXf1gu7UcDBzQG5RM6+pdvIDpUdQ1u/C8tKfT/CGB6iRYzu2pYKReK5ScPNx1Yj0ZVBzqfi6jOtEKwu5CqnS+/s64NKSB9jTwanL6GQOR1mhzR3o1Web3ot1tSUGtcbMTr8CWwJbxuj0NazP3z/3W++fv0N+/L1t6+///yH774HRNKH08XZ3/9txNUpUtOARgSnlHjCZkBzE1yjheVHQZIoSF5//7vvvv/m82+/eM1eA0ivv/1BgyVa5pjDkoXRAViSj4YlWd/UwLz+9sevvv/u2wYQmPsdiSNp90+VPxIArkLWMHzx/Vc/fPWF1n2R3IZFXF+0sY7hqQ2JbOUjgVmpmfn69efff/vVt192TMt2E1OSwjdtOFYPzUjXKxMo1LLBSFArU744e9Mvh+GA/eNf/gsTP1+wv/83ds4wYPrv/wf7v/8vUP/vTsvt4iz8xz//7wAE/MKi8DDEN1D3X/8m6150gbLRFzeOt3eG2fOwdbzEBS8KYosEkJVIhwron1mKXhKOFdYN5HmhdX1h6SZMVpLswoR6Vc4W2wy4bdiyKE6MTTjBP/CWFpDodHGucOCEcYLHwmFKiiRbA+oibpDImtbpy43JJgXDejwT+0NYgKpWJUXZwa6a0oNffdurOR8rEEl//2+ndIWjEFdgvV+C8Qm2MljZlg1GJswjHXZAA0y+E1LARouYaAO+hKvNMkSps62gOSC4+keXpngIuN9mZQQmawXTfBguAZRtzWYaXI4G10zBdRleX388XK8VI2Z//7dHgOYfwJirIEs2ZbYC3eBjYcOLahhnTgcBkxPp2xIuBRQGMtbYgrY+GqDfbK83YKWvw1W1OwjRyKmRJUFSMzjSCGsBrX00SG/RffAgSG4TItvSYHIUTPj1cTB1rGqD25kPbXOT1Tdt64bnUa7wPZdTG2A/tRoOr08xI7/WOKVkqpN4cBarqanYBv+GmhjUPesaylFAEOnlx8GBiC4/EozfJMB8E3YD2kuKe/s1Q+9z1R7dSlzfI/zXghzkcFgkvYaUxlf1XbENSBqTya/a1eprFxaidN9eoyUF9skORUqZ6Bcaosjkn09zjaBOV9nZW7Ac/v5vJAVF/pCksphm5Vjst7mQikI6rW7x9gK8oYLe4ir/jP1puUNRpemYbA34SOLPgI6zdp88JYhaRygk9b4M24huy6OcigVeO4bXJ/B8tdhvBlbiRsouWHJX0AK/4qjgtVG04wGuA5BwHUCOObwM8cBfFK61IXP3ZSiAuV0ma55AhV+Mhvfp0lBg/JzUD44a1BpMFQnUQ7+AI8zxihMYAXVR0q2VeMQO54J/wKsTK8yv2hgA8IkVkg6nCxH2I12Gz3G3GO9XoGxn78VFt+/OJTnKo7YXzeSjgEY6GEMCeI7nfPA6D6Ad/D0bMiFm8MkdiuOymHAN+eqcjfwhYQLv+DMyk9aXO8p7HvtarlD0RqknTH+mpWDGs0zqkSbgazBX1as3elV0iGilaTK0F8QAfp+VGNmr3i5oSatn4WDBuBnh81HfyD9hJIoWacdCugOK7gjtO+7Y8wdiQmon4QqUOPTGmVe0YVpx8nT0G4mp0JmE2Q3QJ3cOVS4sfCPLIM5wnm4pqVR5bl+IDENDtuSv6mfKFjSnu66ABPuDoTyay8MJ+Bzi732dHAGr19nNCrzZdlfnVsL/zi0LoblQhSK8JHFg5qsXeeaX3E/4rDfgXnyCh3IL83vPKJW7cdecXu2trMZvI4Qh0910h4p/KYvTTYXt0vv6tomBjkoroitrOHzsU/4DM/Z5el40JM0BEaglksg3J01cgqNl8/Fcm71UacF4D0PRgRr2Db9SR92v03/e5963wZBmWVZcip/ixh2RAxm99UgRMnmUuZHSU/n76wWkzubqWSf1yzVW4Xok3ncnoaSAjNAOMF0XIUVcqiHWj7qWViSzF2nt+3pZfpeLTHCvtSlz3cOrr3sy4b2WX20qLiWhA4VT7VonkmDSLOnXmSnNtdgodGw1vtGultSmq+R3JLe+CJ5jXGKlsx3jA+c88IrrDt9v1/32TDXSQ/LEoLhHofKHUsb5Hwi5aq3UX4GShBesmeit922ub8btEuAK/LL5NzxBHEof4O5lroThr0EHWeYZHpGma5LpXmWrp8a/jhV73+tCqeS3LpZcKNHVnnStZ+NKz4KyuZXtxDC4T4xt9NVFvZSt8A3dxHg1GLA3dK/iFQ8jFf9/0UzZ9oZfXjnouNUkLC6Btr7nV0W/qpNfNgFZNLJjN/NTKqlH2TE608X2b/j9XPyGl4yhyBzUiTQp03TGLzxrXusCjZ5rDAYnoE/hFZnKYXtRD86k+2R9g3o0ptYImwmf6cK9Ur9qTF42G17o9+5pt+6V+r1jRumdMUP11Xsm+zOu1dRkA06ncTenujLuHi/NnLN7zEYObIevtrlQXCzSwl7IJ9RJhnSX4ZxHy0k1hYJfG8Ph11CY12s2cg2JOyP5zWu1kOE3sK13jbe7xrQR4IcA7lPbn8m3JLvmFD+IHyTYPOLPWFgvP2XfQc0Ub2Ro7oTvIry6XN3wWyRRjh5HISKAhW3DVfZTqF08omsr2BqnlSahiG15wIWgvVMJuNAOTby9x4L5bb+5OjDPk2zqM9ZF0R4m0NbXZP99U0lKyu2Kbk7SCbs9td+ESNy8tCWQjbl79SWMMIoSWKWZKDRfoYL3Hsj7pPvyJlFXOHZrKiTtGQYjwJCVsSGohK3WRUnpxpSzos0Rfm7IHOJwxAV1WIeonNDny67PtMDsQVcCy3vE2FBOBOXa5TWH2PlQgj0U4xwKfyiQMI5gf0C8btevuZHeN28/JdsCulBSql5kXNuvSGuz9ZckPZsvxWLUrpdqI6jsQkvZiQxxzSRdtIrLmfd5WuuG7etJC7pERq0R7ZoPGsQLIAhBC+oTb1a/cYARSgqaJvVOjK4gUm1fSUkaBr8wjjobdCka/Du9ac051eKmWsl5zIGJ1PSSj5pH83bP8qJ1TZ6a5BbuTzS0tecBucub1vTq8v+kY+Z0dmHyl0dOZMek0W2kHOmNq7b4PCoZVmAQEi4hFERiGuZylDwUjuYHW9wfuJFUNSJEm2hFYq2rkebsampji8mf8/Q+yKNIX+c3bzU1NqHcW/zKI17loMrNFcO6H5liXTcHMAZCy3PcLkA3QzY4c52j/LxNV9rdjVznaF/g2H1ZI1dHum5s1NVRzYLVLVKBMX6z4/ndRUOFJysL87uLOxSf3zeUn6sBhdPckveSxwC3DGSl9Qr9kkhPF2hS0R0MDl33W2PwmuSjyrmejAIt7TqprvLWi6ZchPI/SmuombSd817eSH/QbSsTriiA+f8fc4e4bU1H16XOD6yUzoZr1xL6Knj0D4obNZf3xg5EI7Fwc17ZS5q5E6NOR6JydRle62LQ1pWgXutCUI8nKvelG+CGzBLKASzOgFMOYHHkVbspQiVgtyb+ULs2ZcATCvkUOWv7g4b/wGACOrF2Y5FHQSEaBb114/LfHS/1CWENBTC8KY0ycNmnWqZSTSu5wmmsF9HH4UKGqGkkhb9/ISnGIuO+T8mkuf1p8wL9TqOmZdMcIFAlg68GncSopaqPuHUVmRf7cMBHFELHFtnlEy76a2Gr4eNoWKfvLbqF4bvUYJUg98Fqpe67kd3kmzwnXls00SUquL8kGKDiB0pVQhGqPe30SwYOtkp7qd2N8gkbmhOlmqxvQ0OXorEVN6gvRlN3q82lfimS2SmXnI/RxWJR4L0vdYVGcv5+3YBDVxC1HHuiDdfy9xf109i21Qpzxra8gg2vr+CmRE9e0TbHK6Crepta8242Bqvv93WPVVeYNVD5Qn70gM1WzFHXPOFnGDX1I++jE26MplFNm5KdDkUhdWlnrOQrY5GW/UPOZb5HoOh0yLLyS9orUJevPo5rDNlilUdXqKuqqp3uHr4V0ByTuNKW3ymIujgpvnRaa6GHr+Z53DuTX//xv/5nDGNi2Zo9vy/I0VLu+XzjsSqz6iKEmnGGVwmgTwGPCByrr3tW5S6ueYn0u9MNRlTxzWJqp2/LfetyMMcDZzCoPvf/DvYY4iT8BngeFW8n4p8socQ7GC2tBfjw5r/F+EtsGyAURiH3/+07+iLK6OyKvhzuqR069VbS0CYvy2yB+S3RWY1d1eT1WU1p8vqjEXNQUcCLXAQiLX5OBGZLuJtLmHFYU9DOG4vf252nTGrHaltmpFMPL8dvYUfI33WbH6iBwy+8FxNmTLdC3odie1TcqI3fL2A+5d5WhHQXaddiVvnl5QrU+JDag/UY1XdmY10if+pk0PTV8ZDma5iYOQWHdbnsaMN3md+ukfTosMsGFgge92u66GhZit0K40oz2qSszc2OPY2n7C3IHc/7ct40+YccNLpsisiHfglDFG/hIo9jY3Ox6aWh9q1OX4381OWx0WxXWUxblTyMvLXd8Y///L+xt3g/Q2290mY0Hw5v5wd4M5Q3oqMMofjngXkd0N6ciLpiv2lF404GfTXc4bfNy7tp0ixCptTKlJ6Fd1OT51ZzOP2hSFANgEq6r0HRuKxjKQcrRvji+ttot6kTruB9E1Ed1d+Jn78QOz7EPbhKVZcOL+jAPC+aVaxPgSXP703v8F6/Exf7T1r9vwPSB6YGo7Pu8BI9/IEJRHjg8KGua08JS1ZQqolUwxBUqKJoXw0jOmHJ1smJavp06m/omx9INwhd0ksSBePMTDxTP4cQjeVxkvBvgoGi0vZ/R7c1Y3QMIUQDSKJGf7XTkHsADe4BNIhQYxNm+bI5PwXNKxcfNQRcrJAI0eAS3vYe66M28IsBDqo1bNYnNPa0A8/aEDrhXRl0rFx7wHmvs0otEN6TOaxVB8m9qQdUWOT5xny3//iXv2mvheubPpk0LGOZG1rAm36flAc+VQWn4qEi3wLplgcVd3T+Qi0d2hnY42G4c62khnC9MO04UGFVtHbj06j+9W9d/aEHA7SK7vGioqGN+dY64h29tboc3fC2w2tq7hcf365+JzYVWFPfQclAmg3tpxG/4PqaUnbKnKVhoRGt0nfedXlrUeTIcZy96twIaLjiRZOGBdx2yIs2jVKHR1zI5VMPPc3WePo/njOp6coYPK6q3hqqKus3dD193AOLuLVsOdpijqJUmBDNlqx35rhaOkX3ZDav6mtb0jVvUmwK5TxmBNGFLZ4y3qyySslAGZUgAvQxYm+RYG6EDZrOsRgHlkAWWt9DxhFyZMNTso6P3ff8kP1Nvk/6iD06Y79z36mVmIywaI5GbssWVnl4w/ToXunRbVJkbWqvE58O7nYWD+2ZPrQRengP9OHtTxxMc6tT2+IkDt2JXm0J1Jit1clciwhqhwzqcgzfNlAojvy90hRZXVHknweiWEvF7To52eu2iehUY399NPyJx1FyTqNt6NVu94y73TNYDGv8wz3uxEe1TeB6A4w3pAuG/y/inN5RbG+CbHC9B3ZQ1JgBQ6Xmn7dhWUPIzX7+sBep264t9gMJPRUyNWeHTW/FMTtjohQhgbH3Jblr+o8JCz3m3BEbrIVFe5H8TkvM5WLbjzf9NnyZA2shL3HX3p/K4KLdZd01SdjWOTWofAAXj5gvw8nztR4JPm95Y1A1rqewr8efgzATIo7OejU+DXnyrW1RYJ/iDHeM4efKCaRIAxogkpB6QO3B4FHjSFKW6XmgNABhHL/GTMLoN8B0Ebj3x6+bT25oqM3QshyFBn6yeLyFFa3wqGTVF84J4e6/MFlCrqslKnw5r/0S4t2JdnVv0+2hWq49HwuEb9Hh+ajPvg/ZgoyKXN9jbGoBe+Py2HbPhreFH6dp42VLVwLjRwv9bevqNT9AZ73fJsXuLQEEsrXHD8/02l5PNMX7PPQOyjTvGqaG9btuGdVRg+Al2vNJ7wEP/UbwM5dk57yanIYNCkHhW+jqstnpvnHxLqwYSt0w6CKsJR0+Asqi661lsHkiCclwYGguksMkqvxLqpY8T3+sHkcFFy6OPWhVfkptvbo4O38U5JqXqmr8kPyxWkY0sKooXT9HcG3OuuZ7+1DHkjw1UM+fzK8xMFLcmf12qh3HA9b3IqcYz+Fz+rIES39TnX1yKn/IWNwcl0ecR9uuxcbXb5xc58SQzLQ25z3p3uxd8AQpJ6LVNKvqxXgPU72Df0XdFM/xyKVNVwZb4rposQceJdmqX8OzyOOdBSDnqxW/8RqVPA/+19vc9U7YHqwCVIX6SVHgvUz3aEbwjI14OOYqQfmBoQtpVmDqQt7Tpy+hIuAGY7u/T9C//N2iTArgj32AfGDl/MmEAgYHHw1kgskMH+DPsrpenf2/2wf3Pg=='
_PAGES['quiz'] = 'eNq1vduW40aSIPiur/BiZlWRlSQCd4KMyNBIWaqumpFUUqWk3qmYaCWISxCVDIIJgBFBUTynn+bM427PnJkPmHP2E3bfd9/3I+pL1szcHXAHQEZElqa6lUEAfjE3N7ebm5tf/Or3f37z3X/85gu2rG5Xlxf4L1uF65vXg2Q9gOckjC8vbpMqZNEyLMqkej3YVukkgG9VVq2Sy7fZ7XYVVlm+Zh+22U8XZ/z1RVnt4M8n8yLPq32Ur/JiUkbL5DaZr7KbZXU+mWTr9/MX1tT2nRCebrdVEs9f+ObUDfB5E66T1fxFmqbwsMrWyfxFHCR2EsNjlYTwyQymaRDB402+gprhzA8t+/DJ7/aL/GFSZj9l65v5Ii/ipJjAm8Mnizze7W/D4iZbz83zRRi9vyny7RqqpmY6TcNzgnL+wvHchW+dp/m6mlv+5uHMMjz2p3WVFONtNinDdTkpkyJLx+WurJLbyTYbT8LNZpVM+Ivx4G1ykyfs+z8Nxk1p6H9bVfl6XCarJKrG2XqzrcZV8lCFRRLuqbdsvYSi1YGX3EfbogSANnmGnR8+McpVFicTHAcrqyJf3+wFyFZoJ+70oBaowsUq2d9ncbWcW6b563OBCqixCjdlMpc/9Har5Vh7jPe83tzaPLAyhy/sRTxNrGRxvgnjGHFsmZuHcxzIJISpXc9XSVqd3yVFlUXhSryr8o0O3XKvTkASp266kBPAJ1YvX8zX1XISLbNVPEzukvWIQFPncJrO0ggGEye3+b6GzQawLVf8I74yMRP8gc9HzzCjKJ4lnk4oQI2SSmw39j2J1SKMs205DwATsusZdgrdnxM5LsM4v5+bDOHx4L8XVuS4rmuGOkzzZQ6YG6uvDA5gImdiIgDwvcVs4eo404BNgjRIfb19g/+ZbIoMVsJOw6BlBvHMkg3iUPUOxXek1Ml9got4PvXMw4nm+Wi0TgDOOHAFUEZkw0K9FYtyAkQyNw+fnP2OhWydV8kiz9+zrGTrsCjy+6QAqgnX8I3oYoxdsuo+ZwDe9nZdwpLIViuWZhX73dkn/+42ibNweBs+TOo1AHQ62os+Gf6FmuUEqWm+DMshvqFVM9rfFFkMXOZ2A5wtmYgO5lZa/Cq73eRFFa6rw6HuA0DnfQR2bxdHmoN6AN7QHFuGGaTFiDUv4EnpqR9kwNCwBfcxwItkk4TV0B5rPZzswjndlHOiqdXNBNjg5tiwDRgr40OGPxb963kt1AINvFmGG2B7zGbE/sKoyu4SkE1AlGGVF8gCQcKUbEjyhOEa2RYJ0AjImJGBNNBDXhauUKJgEBDJ3JgVye05SpfJklO0ZbieXAJ25DoeLlCBnKVbiw9mslZLU2opqQDUSbkJI2QBhmXDS2KNVQGSIM2L2/l2s0mKKCyTFruru+Gcu6Eqk38iSoqzErC5myNqzz+GrM5vQsAC8MJzYsyTDOqX8xKEUHUuBof8nCmdErk9j7KUys8kJIGGClhGa7AIN0qaDmJIU9i32XSP2FokHqgPOscmDl1LCyxtOW2e7QpOzl7YrjN1QzPoAlHl+WoRFjXM6SoB8oB/JvcFQI7/0BCmLcxHCRK3RH3QYB4pQegBCpUFLpKZhHeKgFkk16BGmiWruAYgWxNZ17hzWuTqY0MaLzdNSZGu6QV+orSKP3iD7fZpnD0Dwi59DTIpaCXw8BXXkBhtctPbcg8GvV4M1s1MgEMAOahDddtDDZqhCn3z6Bptr2gzSG5FX7fhSusnwG70ZsW04lBNObG3+Trn6p5lGx5XLz0GmiV+wH6S8ds/fAW/J39JbkC1LsZv8jWQcFiO6xK9HKoKq22pAWQrEHm2HwYChJs8j2vV0QpcL21TAgmERViXikzXshedUpz0w87cLVZ59F4lN9/vY4+mf4o9dnWZtrKjrWRPXciAcB95Bef8qJHOXUlrMRgkvfBKRQEqSmlgEi/QugFVWjRbUBnsp6Xt3mZxvBLrB1TWTfkoW/BqYBHOmvtC3X5Qe7ibEydJ2AJ2NpspWEEWNutjAy09OkyjPk6A0Bh5mu5znL9qNzecgM9enEQolMEGnBOM1RIau1ke6lrRMi9BhvRom70qpqKCtpdtuAbNknpCzp9vmOF4pQLfYlvu2rLAjduqbBJEsyBp4Mvf7zvU1oYtDOIo8sVaQw20eIY0tlAzJAkH2o4LOo+H6gPOfNAvEI4tYyf2HH/WQyscJEZmpWr2hRG2KAdhTgHB9kGpkG8rrEH93YVFBvrXZL29BTs0moMmggwIn0sJQDD1pmbUzwnAvlfEtsrHjzPu7ki11VVLCNT/gA/CQNZpdvPognKf1xnqhjWDWCU3yTp+ShfcwOvImuNCQMzV/UkGZCsMyO4wIKfhaxxFbpcBTaiaQtFxBLpPIns37lF0qd/dhRdPnYP4vAT+1VquikqFbCQOy2WCNjLJBVkvzopKq7Uwpwun/gwsoEy079M09qNIft+u36/ze61friUC8yIXEJDiDWIB5nLoenFyM34Bw1qkFkhXQMv4RerBwl3gb2T/o3o84U9hobsLZmlsp54sEOWZPtxktrCdsMv6OQaTB5BR2S2AUWrGhdnCOiAtTM0eZp2acbTwT6migXBZaBSLzLoDASu3t2TL6+6iYwoPX7/dVlbZvstUyBQhst+jJZ+u8vvJwzzcVrny/SlOpvOWnqRUJ5dT89DrcEqTaZKeq5rj9HGfkyqFZePzNCvKivuR9vdL4A2kjSRgTeModbAedVFpK9/u1XDc1liLqziswkmR31+3/XtqKVK/krJqe7kSpKhpp2i2LjegW7cHqFgxUCKpyJJB21UIWhUyEhxX1W6TvAZd7Ca5FtM6Rf2mT4j0o7vDmoQFAKodiJK9auf0ecq09dBZTi6s7qhP9yHuJjy2DqnU/j+kUZ/3U3tS3D7FzuzTxPyWdurV2ujqSWpE+ICSr4JZYKBF6PJHFTDnbWPxwDthsZDxXY4gdDxZLq6dHGLqAE/LvaZ30StmTEHx+nfvk11ahLdJyeqy5q/3mv3M/+9F4npTOwmCA3KKbgluYfNCoFC0mwZdDxtuDIUSSC8ZGsHo4Pe8twzLHvGeOp9G0Dh6mBDV7D4vVnEp3UWEfVBWdTGGQiWN+6baT+ykbYgQ21b4+KFpubxrNBfd5gDeKUQ+0tt5lW+jpdB5gDetk/NtiXyFTGh6IX0fwDto/ZL+lYBYF1wlKvIS8JsJy5g+pdlKbKng9sH7BPiJlcxAQvFH6Sk9J4xl1DdWYYZd69jQjHGXwcckls1ZwJKCQ/2VdAv+iWsVdWeKkkElhZrRhUpYmxpUtnxE1SMsCsCgyxwFKlI+eFug3qdh0DQ3m8W+2i9XB3jZRZrYaVN2CjOd+E3ZLfDNGsZgMQvDqC4rHmtzyPWEqnqDzPIuS+6ZRlP1HBlpkSTNuNXeuAYkhpGkNhi99Vy5CWgTh6f10MGGcD5k64yXRFKUxOeqFi/ybL3oKbB7Si2TQpZSxcwiWWVJipJP16xrx56qrpO6TV5J6dhB1ZE36k2j2SK27RoxVhi6s/BRcvGZey5kLbk0q5KvLIXaQyL2oNTNTOoc7Da/ZElYJiBtJ2A1gcRMYfBV0uZUHFZQFjV4nfAgPYXvgaCUTmv+RF2zaLvIIsDWT1lSDA1nbEzH8K816oNdaZH2yY43q5Zchqu8MeItvnb5J7Djk73Ea7MkJVLVVriqc7zH82Zdk2AGiUPOStZsmza7o48Mjuhne7threHq07QM3wMfdMuDVi+lSdVHqEszKJA+MJhevSJ5F3SkafXwDdVqzz/Csbel5EE5Pp9wpdrVXvJ3vl7QoZeB9tKmdx1hS3Dv3ZrQhDHWLkeQQ6F6xv1zEGImF47ypQnvbF+QaJzdCjKt63iCty1AugjGQounZk7cYNLIxdGXEVVFrYGvIlxCQCz3wIo7KOS9VPkegaoZrClXUBFmq31rudeQ2pKZk8n4N6CrOYlx9W0EPIdeHur2mm3WuqWp1xqPkLmrcE2t7Fuj7eE4DfBG4OnowGLMQsMLDduam/SvBB09WBWxo3SYpyko+POJZQskgRL3ft/XlvxoVKE2w5ZH227foEaRSL1ozqBqsWPI2FkEo8oAAlxQGZiMmyyJcAPub+WZaf1YbgoAvzT+Vo5YuI6pRAT6IJaL3pcMrK1oyQACBtDel/UOHW/lKKj882WjNzWsoVY3XikFjc0EX41bWkaryA0CNtakZasEvhq3VIZOPxgT0hberUJSpOsOH0V7Q4oT1sYcNavFSv/KdPWNuMImLABLcvE1uGrVaGtq9L/A7G9eqjqSIKzDiVLKIFV3cLflDSjK0W5CO/gCDD91Q7A+mn6Q7P55GVa4d8tItWGkLNwBcWUli4vwfg2EwzbhBvCNoQFMdFETUUshakM9flRpateYZ+WQ9J2xwSmBE5WYzZHEaJhGit4aB6BPRy1t+nASQE6tl7SbDw9VvhmNT5dHjlb1rIbjNaBRqcCmgRf7541FVMuY/zgMpMPseEPoZHgvtRrQuaQ7vGeSQ9dPTO8pkl9lkEeZgNKBschulF0uayotrGVWYlwAoW+V3zShXsIW49tAlmGL3UByuH3U7hta41Jf9lB1rRdw4ywACIC1q+6YsQJk69O+x63Udq7zBuudx1ZrzY7kCt5NKDaCS2h1D2zCRy/904tpOnM4LrIK1O8IpDN653onSqgGSQQ8JV+3gpFmaexF3CKQJSbonlPdo/5Rb2ZJSpkaluHRN2QMfF8JgKt2DCme2+QU4tN1PSDtKZp3CqvTXxzk5gRYE0+yvg918Xlyu6l2+mKrPwp8t4lB6Y14TK1OJwEYdK5S/6ekyOuvYEqGi0VXh3BqI5fqVCBLx81j+JCVyiPtfSvPd+Fqm4jNZhM3m/uXoODLtF1x6Kuteo14YbHz3Opa2v3KriEGRSg2AmGclHSa3W+++Owte8X1hCzNIh5IKph6sr5D5+Tju6e+MFllBRk48cxYBdlEFmlBF5ZhNX53+BwnZaQ7MlXKteuyuLMInCtfPW33F1aJICNHDSP0a78oOZ7qjZcZ+p4e9ZiS46oJKCFeCto331nu7APLPl2xUdyzmXykLSVI8dkRhceaJBey7v12Uj9JWo14zsIL6g1ry5qabnrob/GeYmY1BAG3any1cnfYmZnTOtAzNB3HEtyPmqJF/QSf7ZHYqDoMSGGNtZdwsY3eJ33BqP2eRlMhlKlORFO7uxl13rdF1A1e4ctX9Yuo+AHjvhw3DeOjCruM+eyLVdXA8YA5861BXvFysT+2udKsP16UL98n7QErSG5c7tlt2Q0u85XPT5ley6I9OsUZf2QrX06QJ4JSWqtK6dYAVrq+aS0imLdp4jeGeSe+KTgR3qRy4lishzK5kQxSBa0dGdJs02GvaZLECBWP5uM4mFtnE6tDRGJ4MuaGE3CNBHRv9ETV0HZ9J7SjdjurELCNZL7cVdL+TsEcfRxCQ6oDjHHarbvO9728QOcZQLtCKFf3qG0twvUaaF5f0M/f3lIjVdS1n6RRMjM7ulNfLIz084Fistsr+6PES7nITbO7BDTpCDc/echsyY9wwNKWJnkIalXPEmktqHrFcItBj3R6nDF6fYzRa4sYpe22WG/iQns2g9ubxSpZejVu78JiOOF9jLpxUXpgsN0ZrACISc6ltnZol+Xaoh4aokbINevt+ND7xWxqAzGH550dNXQbqiAx2gTmfYgd4yduP1q2yuvqNVxbWL27+00XcvORLEEeCwh216xfGe2LuOwLlVabj7vG3iIHhN3OnWbqxRtVi0pcjB7ptLcBa6RuUI0SgA8kY4T9aMn4zWcakLzDYrtKyjbTaGOyLngszOMJliOvj4N6yliebQ33RA8ePxUTKAbSapWAtCvZtmu0yuJmQ2N93OjQammV7TsWZqeIEUMPe01f7ARCd1mrtFhWSVisATThqBIck96CiZ5v/lHNsGaqUX67+VhFkGvvLeWvn222N79KVYn0AxUa1gl59nuDXqz2gm1rJ4e6xUUnXrn5Bu2t9zpxuh8Z1aEGP2PbPAgHf73e3Fx3dRoFBUotg59BaWkI0SwITb+N7SAJugwZGacobx/xwmHk3qjpMgTxvNECs7oBHkSW+SbhnpKSodoJ1QRl5pty8pSDCY8or0Gtt338OQsxLPS8NOKAW9cfOa9HT72d4ECuGIkua99n5MppXGUUhvG4XdhL2mqjRq5HForYhqM2sdjEEyLpb3Q0sWUNpG5fSKETu1F4KqTQ1wau6awidkib7KdorKr1rGusCzusz1EFoR1Z4RHfH9Ln0w7JeZ3DTE0LTw6seUYMT9N6Et80u+IY9bEwzx/b+7PZtHfHsW8TELhuexvwoPZtLLe3wAubeBbEaANeXixkvEVkL9xF41K3/KbUAkROZ+O2s31qHtTySLz6Hi68ZEbQbOF2dm6xF3Wzear35LW3nftCj7Q4LscbHZpRrKEjhXm4p12atuVMXdQmQFea8Jnn/dVbNrCanKS1b43uuN4t5Bo3ylmbue9h7NpjzlXT98Op98tDgufOVCF5CgY3BrPDfy4M2kpYhECOLMqKaJXoUQd6CfL99wWAmEdAVGY4j4Hgw5W2Fe/jEEAegfIS7uowPr3OfZhhpDhTl4VGvFgAd9yfEsSDZZWdhGQW2payVzVTSBLeoc9OABgX+UZI/SGMF4ZLcY2maXoC4Peb7DlmsnNES+z1H0LbH30S0mzJCtQhVTDrHhrNTLVdP/pEnS+UPmx5ofndTU9pl6/lGggDD7HVlrc4xibbMYAKm2+qSA03myK/C0HetGQ7+Vj0MrrO9LdtWWXpTobhzkkRAX5X3SfJ+ikqFJexJ4zRME6jsONPO+7lkXAyafUI+6kANf3EcZ3ANFt+BtlOyysofZqd8y29x+rKCsTuL+Icd/TAZokrX+vpKZ14wmvB7CPHgeRSao9Q6QeQqysW0r/e68NU155wO/ZufinNG6v8Xt/loBDohr/gXnb/pm7j7iBDudmHnHU2pTvOLa19NJxVD63b6zWpD6+kbjrtxrcf9Aa1/e2e8HHSeo6pEU0guc7MnMgV4ePNeyUi5qCPqsqkskDhBx9nYwTOzAunQmnOMXD46eTtP2Lht46t++ksXTzCllXbNDClCyRfsaWnZifwerITPIsl95wO4L3ojkwVOwT3s8WPvlHAWgdDBRamChLE6a7u4RudXbgt8XWCkVJXfQ7aQ/3VwOndKyDXgoOv1qYgcYmER3vwN6HQTCYRiJD8ttkd09qhAEqlnShcYyCSqgV53nlPTR45oNSMk1UGa7/JGKOW5lyJOw2qJITlCSrTXVZuQSb2RFWEcZKBrC/yW0Vn7/Vc0IG7qgksVnV5CpyQRB8nx61OPS+TmVqLxlaOIzoF1rM89NP0zz7603vYB+G8JEVHZ/81w+UiquVR1TZNe/ZI61ZrX1Ln0KHrnh8/tyWopG5LkU49J0lthFASdBxYs9l5V1HoP1gidYM4WWxv2hsvHQu7vfnSz50lKzBbc2i2ZljNhfUYvhVUnQa+JxcRj4e0XMUZczhWvScagaucvn+8TjfegKuivjDLMWFaf5aT5rsIjnr8yET3hPNMulObdloKtlP07618+GXSqZjyEOvxUAK5w/vh2LYtH8CxjVlRuccz7R/zTD8tHU+/xvxBDWrj/thGQ+7mUVFNlnxD3tnudHtChksKEgXlmmstLZ3A9bK/WMRMq9l/OGzmA540XoUgSNSwqZYv2+s3dohCUFihzyWLePIvBhgErbFUtl9i3XIMSB+Qyb9mZhOYh+cNnqHCoUSYpFklNTnblJkcRkpOIpE5Sc3d0T5x/pxVpJ4gtMgc8tpJicib6ytJicLz1qkWlNxgbHgwj3m1bKBSMunZo0YzB9aFGAHlj5snraJOT1HL7i3q9hUNeot6PUVtt7eo31NUKnBYtJWeS9cQra4joa53fH9ldiR/DlXjDn5Q9YqWXHycC53MCnYkkkewpY6OKyFarWBByJHQWVqzldfK6zr0OzFiJkYMHomV0BIAanG6CgTGfVh0Mkf4jX9d8gpztnDig1qxyjb7ToiO38u6BBPcrLLqH/U19KdCk4cOo+OJjXgsw/RYtPSpTVHiBEdT4fQcGLeFI+Y5eYdQoe2ctdQHWiRVtKx9IC0t+LyflBQOJ3q4jLO7PbY+t5S0aJTw5imbhb27L20t4ghrUzmbAo3QBo6vSvfjdq21fsg04PgE5TmV6peUfpSM9ryja2njWG/RVW7hOJ7ikqbi5JPusb/+t6GD9pe0DO6elp3IMmzMvyjiemzzRGo1anNyG25ORE7WZRjSxJNV1l/CYR30JOOZdTAuKUeXiSrUjwlHKcaO1OmVkv7pOu4pGXikTp/cdOzTdfoEqFu2cdCOwm2WtOM3CZIocPCJJOYrJGYF+saFFbTbZMB1qyxff5wfyW++movAC05yFqR37hquM15okBhRvl43uYE1N4od+mlktkBfOqoGQn21uIywuVvCn1y6Eu0LP516551tkH7QsMuTENU6kcV1br/xCPT01ARayxYmZbjTNGvb602Z2o/B7erUKSy9bJOASMmUVX+Nm5b0ajKviWpFHDHHFJ9eUz3WpkzPuIR2RLs93zMbUUkhNOF6d485D1oQh/XWVOylYcLnHKg5KQh54sCuI+l/k1G94z6WxpqhNMNaVIOauVUNXOlEM2yy1epJ52layWBl3b402bM4iRfd6Oo6n7odeLE3O5mZ0BWJTDv52cRG1ynfkxbd8fFJW7pjll1j9vieJCXhbBFFcSt+weApxbAWP9MmMnBQTFKdr4Lre3oEhlLzZtukJxHac32GjPTm453yQBFRFSqq8E6naRx0q8phij17VG2ndGDzsXACxY7C6hKEcruQJ86efN5Mrb+UtvzpgIGu/ubiSuXBFoorC5uEBfe+J2dBkIbuIng0b8iU+T1BO8asG7NTd1gARD0d9k58t0PLZEErA8kGtBa/myugFiGTHIwCPBJBMs3yyd3RSksBbWDSgEbsFHkFknro+Gac3EjdEcHHDKky7kFJ69CfESROqjBblcT7wsUv4jisk9/paZH1np6Z905Qa38b+t5Pfyy1tutNqpDe1lW+SdbXel4rBJxmRDhpLCnWwsUvslNOfLMdNt5E4MtulL1BrgUo+wJPzWR3ynXa6u2E1LcU0MrH8/Edk+TyhgjZEG0q9exwKzdI0LGY7DbRklirTljd4BXnaESFS9WeOTFXM185JkEk/b/a3HncMJZjYL3n606lfG3VNzCM+Gj0g6eb++10nTOT0nVyDjh+4duxHdmjTvpVHmEvNCi8A6Jkw+YigBLzAuDpJMocA+MeSQcwL2rQHxmh051lJQxYz/gqqotfpPM+PkuJk4SpdWqW+AZI2yrVgpqUBN4tIH4J/hAcGSC2RDT9S4wy6FPeGibEu176qp7dSkb/MW7SnnSmrUFCnfvOSdRFmjix3dw1cd4KwIjSmXIRRV+ztzvMDKo1mppRGvnHGk1Q+etvNK85peZlU22kT7pXmcyC+poRjJweaxc1jNWg6nFt249rj+lYs+CP3nRyePQGB1lIPf33vLsempCa59U7dHHiK1ev8OTcR4Hmvi6x60bBmM+720I7CD5WJd/42DI+jUA8cHy6xBOQ1AumcsrveAc1NjdFkiZFOSmSeBsl8eQ2J8HCHwVuMbfdWMuCNVYj1ceqyj1W1eFx13laiy5UkrXrX1AMKBeL0YyWc66loVcDTARoshwDk6KkQfd58R7jWEg0kAcfOA4IKsxvvqYSZVQkyZrnC8LUNthXfXtOmd2ORDJEQOLQcni2drAuRw0v96WuxUV6HQYq9gsIRr3F2s+EiztahbebIbYytg3/7n7sgPQZMdtXT6LwVJ6Ye6hajqt4pF2W4bc2iuslL26M6RzePlH4WB9cInbHwpaW0r4Yi4GSDEbjwmhQZxzp912InVG5QkV4Rk/b/Tu4IqSrr7rQ6E5kp25rfsT5LpUafbfsHGUq7WvVpN6pVX+aVovuv5beesSb9AiTg3nFOQQhPhYe03GIm0GrZCzskjFdu1Im1ZinhclX4+1qvMrGsM7F9XM87GfUGYdsnVdslVWv1Pp1XZyfmVU/deKqVHqs0+G2mjt8cnHGrw68OKPLBz+5QLxfXuC+DqWJeT1opmOgvaeLyHgfA0Yn/PDN6wGGv0BJYAHZpmKU4nqAF/aJdDNnfyvztaiARS+//f6Lt9/96c9fvwVQqA7AAt2Ifz8RDV1qd1SVDbfCIxnvswrYFdjzCRhfyQqUlpJtS3hY7ERGvb6qxieMsS/wc0VhecV2DTZ/jjukOzD6iZEtgH+WYEWAdsxAN0qKdbhiq2xRhJSbLwe1OamQHzJM2l3yPHvDdLsmGmHDEdtDLwMABu8QzKJqcA7PwM3KCmCy2Ws2vM/WYL4a8AQ8uIQ3rRc//8z2h1FT7eu3UGawrKrN/Ozs/v7euHeMvLg5s03TPIM5Vnr4HkruD/gMjRnbKlvBi+/PP4EX3xsfsHO8L3Is7grKixF7fcnwlfFhC2h5K14P6+/nvGZ4pOpn6FAxMHxx2G3ls9WqaUi0lJQRNEWZj6A+zgd7W6H8GtK7kQHidgVLeXh29ZuLy8Fvr89uxizCrob7wW8Gczb4DfDG88GYDS7oaVXRwyU93NDDbwe/xYcP25x/+y19e+HMzgeHq+haggKYw1FVIfQQVlVREu7GjAfTwcN6u1rRKPcEJ8cwHoWBb3EebTGxvwFyDwT+F6sEn75+O/z67RiY2A31wdCMYkNe8QqPVo350K9ZnrI/L/D0oYGnSYGyhgTCaEQdGMBVPoPnbLGtkqFSUTSbpWzIwRwJcA1YcMk6fkM7UdiEKFkkoIeuqVF8ceBDj/A8NY6QBiMHCJwUJBfVNojDUmsCIpAWwG+a9tUSWsswPYhWAncMq+t+TKoCIfKrsFoaqETRa/4ECgF+lwMUk5PeVkorcXaD6S5fM7szH2n2AMv+Nft6e7tICklFVf4HfD/kFXVcnP3LxBz+J8N8Nfr05ZkBymQ1pEZG7FPeGsqjCA9AsTl/oYyvBN2E+uuAZhFo/DW7fA0C+lM2eDWANgZ//y//NhixV3xYQxo2SCcBq2xCDFwoh1+Rboj9ULOCQ4A+Fy2/QqnFfvOb7svh4JiOyYSSORjx4klJPAHVQEp2x9KwpLWdxKS+gEEY57cMLI+EbgNkQ+ChgN9i58AUlMgam6st8BA115JJeCNDpJGscX1hk82cgQ3KQvn28vISbDJ1aobK9DIqOAwBb+aDH9uL6Sz1Rmol3hzSSShf4APhF3n+sGL/AuubqlgeILpiP8M0NWX/5TX886q/wlSU95sKEkitXXckYBqxM+baM3fmT+2Zz+scBOVwVH8Ga3VbcvzKe1foDEUBSy8HgYHLcr3dYFLOMkwTkHQMZZMoncSrXY3ciiKjavposLuEmVslgntpyJVoJY16mK7H7LYc1W8BH8usNMoq3wzrEbOmOeBIdEcvEK2sK0sdxnXLWFlpEvkUb2FEgyvqJsTbno4auJWWb2BkIK0xMYTWgRiaqPyr173VlVn43vj9n/6C4pQ38fWc7eOHOTNhEe7mbGKBJMAcmLhm//P/AbIDWS88gF5ZLQeiuS9EJYtXMtU6/9bUAQu2klXe6v1o3fzXpkqZb5tu/lnUmfT18783le4T2Y9gUV/9+YcvcIhXg69R+n2B/7zFf/55cM1LvE92SDkPY7Yj6nn3cv9wGL/c7w7veIHtmhehfy/xj0Ea/nAwJg6yGXJ2K3gWmMEZScUhMvsxqxt+4IwQeNWu/vXALtg9f3XBlryB23C9BPkXEsMLx2zRSAtklKHxwCZsYTyM5Grlb3f0djeSoieP3t9nJYnnrMAWBDKuhuIHQBonD39OQS4U2Bbw7F8z91ou0M9BloOmPCHRBhSPWZzQwA3pKguD/YWoDRgew/NiKMPxBEnJUP/hywqXLGqRvIWbHHTHFN1UY1IcgTTrBbxIUWgM9xxjVHkMC/+foAqMX5xxYShzsZyA/9ARf1TxP9Bk0bwO6YXxIJoUyJGlQTrcZfkWW1wn94DKzfDqSjYxJgCvr7UaoNChpsZ4qWtFqyFmA/iCj+Y5/3XBixuYCqZaipevSDTKJctbpXTXr3npKyx1LZcscgyOhSGlQ4aB0N/dSF32YjRACQjadcNFEKj3CjZabTQFha4DZdR2ZctXSMHX1AotBSp3rhTDrjFV8zJLq+EeSx+07xwGiW4D2FeriUObhWGLNd8SfxXtEQkBCY4IoouK9QN0xwdLegZyuSsse23ED+ftwjtZeNcpvOsUBiNIpa81DHatjgRn7FeSBwgGIAqhJVPjAF0SojH6IGhcNjjC/kAibpOm6bouCB9Zd9w/swpAnAY323IJMzMnWIB9rpUZ4vg9aAqyEBu1sP599rf3YMCFmE29QCWRZgjTrCeg7kQ5aI2czYGwxhWPb3CCaA+K8hdxKh/+iW8mIwbFkEc1E4hlJx1OgM11Vzvyx3v2O7ZUl2iMvIgv6D+s8rDyXbLKhuuRgZvMNQAdTiAqgUx2bL3KxNIKY0InUfj7bF0FsjAvg/1fCW4DsN0DTQkmdE28QWcZ/MAW8Qz+84Kt5U+dVWBpuqPrNcjAc3VJ4JeMt5Hx+pmoS8SI4F5l1yhjCDb4ecHqaYC3Q2r2AuQR0GFThH7hJzARZc+ZyphkNfgKkuK9/ET9UT00A841TrfAhUn1fs3uW592UllNVznY3FTqjN2Pzo8vfyEHjjCAxVMX/+Lkwj+xovtWqRRECdp9tDD6eQRXGYys/AMFVwyxxokGSVQj1UmiWj/oDTbTRRQH3YsppJrXOl9XPpB60Kqq8XZYGk1RLNVl2yoHaYTRd7mmVqmELEcjB/Og0lUHNeowRm0WdUIACqnGO0OFS0VCS2bNBUxAl8QgFUrkH5AUVakmh6Dgpy2wOrLsoFsgOC50tswVLNFYa7RcjwUmNaUdafRznglC0xClWgdLOx7SGoGXYZ8MZK/BNgANEpd/2Cf3RAGkWmEY//BP4gazDLC8Cnd44pfhruOmpAs4ohXYYGdxEd7w6xKQ6ZfbDe581AweG/gBM/0D1HgXwphJNp/9hCzVBa3+JsSF44CKuKbLQYQNNGbkHUbX3z/VF6kNVJkg/DjUsMavuWeLPFzDAToIoVvclPk8h1l/hxvEL/coRhCIA/xeyt/vxtzXC2aF4kOG6kW+Qlsju8WHAcY08Dy5gzmH8gCDakNBKCtrh2RDtPy+g9ccB0CltnvOzs5IiuJ1VyElTeXXWTEMmQZpskOlm464Ab2EN0V4q/jBqL2G0gFig0bxJVCWEcbxcNBcszAY6UuICL5BFqEKBgMPDRvGIsAN10nxx++++hIKK17PPdd151wsQ83hj6DGC+Kkmm/p3pZhxheauspohXFSGI0MTD40HEj4Dm33IVp7KAGuBmRz4DSA4lzhX7xthl7ghgBgHX/SnTv0ki4aol/pwwC4Ip8W8kZetwYu5v4dbZ9AqcnLPRY7vNMw0qjwpcJ8asG844KZW3fwp6X/YzWunF1djzpS/YFXJhsR/+iVRfWr3TVvQWHafBjKC8YGRRIBfrR3yPYeBLUDD8Cld8Zs4n+7ntd844S/nuBrIHMeoKO9Kx7mjTPTF4v7jLkjbTkh7DgNtBHyACvnQT7s4GF30CHl02TQgNUvo+ahJWDrhdAzpYP6Ohl42YR7sHf1AZfhy/2DwhIkNg4jnHwVmJG2FL6nl99Q08TTBT33qdo4wTWnfM3ScFUmbZL6AyyqL+64/z3hfy9bxiPolugOEt8N/ojWf4kK1Ke9r4cDnpLy4XqAXl1VlArZJFr9lEhEOJNFG1gTLBDjYUSE0v9xNzpoDWs8Dx1j3zQj192c/Sg5NJ5+IReexOHQu9jwOCwInwmhWBbducOBiOSM8/s1UEMHyy0jXZuVIZVua3ZYRKopivXWjKsqVP1OjKdlwo2pVEM4TxsEsrz+QRBkEoYudM8cIx/iMchp3npAFx76o9BvN4OxRhwa92/7be9uxioXlQ98cdY+WFh9TTHsRFW2rhTmJ7gUcr/uy2vZRpxgQDKQvbYRwXeDnjqocZ8znNL7knAS3u9NzlMYMB64kpRc8wrZm7dvG57FmlwHjTOcWoF1RahArodxY2PGI96AP1NUHRpnTtemJo2uXxAO5O2EA8kDNRFIfPCRmnwbHapTN3L7Diu22GiRL/JK6AocXnQCrHK9SwzXa3rEp95O+cBJ+lN6g3W0zAvcBeUnWAfcozwwDcdLbhE6gkX0hFUM/OeNuBD5tUDkec3Fob9Kc9XTRgwS6+vWjo4kXhq+pCnqTT7w7d4NkOgGVlK4vql3AVTBT/UNilwwGlp4rQuwzcMB24EfO/gxetcsYbwBDYgJj3+G7CbDOB0R5ERqJyEfVjFet0fxTuGOZRXDlHRkescG+448v3inH493Qq8QlSPXhSDFhl+IcYgNCbQ6CGfwlxSF5W6TVzBo0CDw/ZWJds9OPlmgpl3iXqfEBt8zpJ7E9mEVru2hWgPqK63hZhQv+c2fcDmPwIz8HZuZ5z1Ayl2TEZ9BULmG8D/+bULv0Evu+CZ6zD3XrJ8mzAqUFgVRXPGpvFYNRyT3nrkTByRe7rGTAx6SUKaMyPBUpUm3Vq1DbbbAkIe0Lr4GDbZLSY345KxMKduAcJdnwuJDD+7nYD6pW2PthlAOd1tp7UEhuxKU95mYXLFXMdx/QZs8b+cwT2Pc/gHsjnGLajIzD6MrKHbNPv0U1xfnoF9lyCdXZKhSADldFGUwPL6D0XxXe9pglnxE2JNjkQ/xcC25J9Z9g1WR0FDIsD1vQui/aKbaptR8kYtO4Wn3pbROgZs8qA+7v4JYlspMn73amBIo2rVQh4EwU6EZaaciCGSkUveHd7obk/Yf9hTPC1ACq+fauQUQYgQ6s+CdSObAbF9TykIS/XyoYJKFFW6HlAhuaXDMkTcUGN+w5Z/Rzdwc897XG88Y3WCNmWEYouXbdqtie0S6rImf5ughAIDEN1BDa3sCWgpxcc4lZ6WNFxhmfw3ovqlhNUokzcpI9FQ3blKEhhJVQg1PqNgFs5LJrFk69OmV4uHEQpP6WXWGlWjHZThomCADZwdYx1Bi6gLqALwmAEhGcP0BGArxqSGnu0lTm/+kyR3prg40N+9kTzDl2JEF5Yd3fBjECZtR8fYFKU/qSvwXJ5RRy6CtuE1KcDv4t29HS0Q0EU4AArVH6LBCKBzd84CAl7uhGtYjzdgBLkkU7A/WvMYBrDJ7zlTMEDpgvUEhkJw7m/6oBmd9R96g5dJo6Q8PcxXTvjCHXzG3pzkMPOhRLJJ13UlLd2iFu6DDxzJNSa9cpolPcxEhI0JrLE0bRurkZEnbyIRgCrv4WJwB8s0Rx5v42Rks3iCo466Lub7W56ymML+nWbxV8Fk45Pz1GATNaKHj2bH++lveKS0r3qYSXU2cgTWUThZVm4t1/PeCMaMtgCp3XR754PBOOsfevdyXD8OsidSyRhiBgAtCe/dOOsbYoE29m3y1k5POuwNDDE9VYrwGvRbHKgEGIQEH6uHKAX7gs/fzz2gGDdonRamESB/8KRt4zKVwLtH6oJU5HKeQyBm+ySSNUF/8RNFtaaSkG3klbtnvdBvpj3mR/QToxdTBYSHlOz/sBuJdyHOxWsQQ8VBEI9uhWku0U+2WZC/y+z9K4W4DwfLDX5KxijWJ6xGEalaR0jIYnJbswlzJ0bLidT5lNnJ8V/1eqxSccRNsUqD9TgHrFfP/YYUBqZcgGfUsIZPWjuU8b/FQc+p4OKmj7KORIMnjL0QU/jVEdOKTtIq2nAapLrQSDYNcEWipHj0FibkD67Vs9W0h8C+ZmKd9JTFONCBF+BGpigtIiO5C8D2sITFPyACi+iKMlkPCyJjvJo263r1dQw2036SQwXHpJSRXUEuuhnTA+DkiyfgGxnPYMM3hqmGYR3bvlKlWDY9+sJ8FMgnfE7Dh4se5GPz9X//b4LwVYtLerOP4fjCRST8MVVJTB6Cz9QdLLU2noXpLi7FyDzz3upuqWiEc63UzwH0fUGt7QDEsXewNRmhq0cvuShZPnQqWp6AJ+N3jug709ErRcp6CeBreEcxzbqnOuuDvCuMRikuvsgLoxFGjpiJ+onYCa4DrJrUm4T5BQVE2TNHCvEuK8Capo5WJ76P/DhmBOZIB+KqArnev9FVJEdEycL8UAdIaEQCAou1XJCgy+ttyslM9EeI8bLZxMcZ3MeYhtLyIiCCr8XgYoeVNNxqL7UO+m0E6C/ljmvMhtFEKWKJdNhxyiM5Sttmi66scc2cP38ItwOoIt0W4rnj6SxgrnRH5TmsRlKH1aocRsNxfTLOAJ6fpznpG99ezZfhTWMQY6x7HyXrM5E32BkOux3eSeW1QLUCtwm7QAgU9C+PH+XDGBBWNBx0foHhAn+Uyv+duKQzDqZYgmUUMNw88QmgM9rY+qbeKMSZJ7AZhNxSxlK9hArH1da4ia5XfZBGLEzw8gOMEYJ5zouX7zukVOnTSFFjnPCBz3Xa73kmpVQLPWQObt+ypgQvTsSxjiqLEdaZeYHiu52geRZRAyi7qXXP6QOzoSpml2hfYPpGXZYoVouzNyqANWEZcN71AvsUeXg/EnthhwHb4sBMPxL3wBT7w9SmfkDvh7yHGIOzQVWaj6vgiWSRuzNXHF6mdRHE6OAzOLt8RNEJlRhKoQ5ORtoAhEDxiEdVguQSPpwICSLF1YOCNA28KXp7DJS4wGkj99PXAsHwAQ+tAnPbaTNICeNwAO7QEAqgb83CiY2vW7tLzfW+aHu0E+JzSxeTxQc06g+I3Rik9UFxM3QPq5jCM+PXgq5f7dFjCJJqG445QR8QGLedwZ1nKNz9ofRsISwL6cl3P9hfyxUTAahneU7r32ARK/pE37R+UZhduZMZmu1m7fiGuuHotDAwgHO5WvOEC4RSZWC2MBh2MegKjTo3RcBYnqamSSWd8Ojptjs4ag/bo8GXz6PnaVwselbqurX2dulrdqV7XhkcFb2matpHmHEfaL4YgsgAbKHjW8eOzVxuUr8mGrGcPJcccDDN+8KZ9oK4OLbF8La5El8whHeMCJjukMzWgNgOeHOSfvmEHuvYW1zz3Q1ENO7WmJLKxqlgjdkt8v7vgN1M1xI3H398PWES8EueIq1DUSZSXwxBbi3HKol1PEeT9vAh1GGDBgpfDewZedUdmWVjcNtyRwmyvgMssYApmqM2/mMZe5PCfeBbHDQfXVxh941wLjsuVijrgZiz4LW2V6isJ5HW2wYM59fiIYH19QETi9kgQicJj+Hi0cva0AfyFu5il0UwhzP7+fLfbn9/TH2+71d/zu3N6huc63e4sr9ud6Sv9RX4SpP7jw+vpz+92Z856unO8vv7E8hIqmJzUhm+ZxN2BDpHR8B/M5G/pDT7VH5qX8pW68p0oieOuOHAkFPJYZB0k01Y2WqdASQngR2yG4sRoXIT310IxuWmWnojNGly+3GMJ5CKorDioQ6GiYgE1XJzdXL5TQ8vEzhEGjHFNsswqmcKBNKKxuN40xreo2JsyWl0EIkPVWkfB8y3z/tVi8Rm1XD6NlsmnzgFBclwXsfuEzGTKLPeHieUpaHcc1/I+hvM3rfogi70vLRDJsy/hwfprA1cchN6ir5IJdWzDW+FFubYRMIcZ7sQ2bHhAduV8CQU8w19N8CMUMvyJg9/hP4s5E8P9qe4kTRMzCBtapYj5eVeGTywupKDjWkzZQSOgbIFg/4homqZBEvrPEE19+Hd+mNg4tuDLKZvYPzgNrkTz9TAivEGxnyJMThE+UgBCPOMUcVI3DRSApOjhEhukRKDQ0sKehtYUSqvFJt1yqRt5rt3fqigOE3gEl7EzC620u9j91mIXa0RGo/BVHGG4EO3PlOQ+7cahHA/GpAZfwpsSI3SPhe9FD8iiop0Ssifs7xst1gRb4+Gfml110zqrSslg8LhLsgJuwCMkSgzAptNu4SK/Swz2Jxk1QW6/c+IjPFiEhl1Kc5LpES6UTUDGtzQSV84GqQAFumJQMHCGV8e2LMNV3oh+auIgJ1Qx3NLhpOAKJInAnfLOAsIaqUZMOuSvXRK0je7H34NwV6URf2WrgtWeOr4XPhmIorYy/tfBoOnok0Lo0AIakK7f9r2feZ1y7c9/1CD6toHbbtUNxKPy1ewr3i1NLStPdbfHoO8Ar72H4n/t0EuHqjCbbD/ymglUh+f52uhR76Hdh075pvgRrpKE6bRrxSizrFg8PXagXLB/6bqyyDmmpHnyxwwvJMO1u62Yb+IxIDfgZxmOCH1gSLIxKfR5BjtVnZo4JvOXvnlneaEDQpEyPU/g13LiueqbidMIwDCYBm6EHFtpByTp0nfv/OXEV2RlNJsF/rRXNlkBCCRzaSvdwF+nBxK7BcndRC3DNNjqtaT2BKLP8pe2fWdha3ZTGlPepWmrtIOqwtKy+c9gGSgz7vn+Iukx9nsGiPqJ5UI7d1awQmUCBmPLv6o2ofePaJktffrrLX2l7yCcTcMj/gshw99n6Fxcd6bYxCm2radP8dQPvFl3iiduzxyHs4UX+cfmeLp0/DvA58TxmypCCdTxboO1/MGZBMxn5rG/Ct5AB7P7tR7bphm0gw8mC6BesITHD/DDnMDjSVpB1dJaagqrKNVWWA3v+MpWR4VU4AD4HvQ+47pr/aj0MgvDYBH1KHtdxnPUoyQuN9zNFWuf9NCp0OinXKnqQcCJ4o7R6HlRGgeJ26pgm89pvlW6t/WeKfVZ8MGGKbQsWJGWvXLZbDldgQpvwZ+JxTxY2PDSgr+42oCpAdtQphoYdezrCw3XOSwC//G5fo5xAqsNgUJmM9OZDU8Y3VpTJjEJ21YdisBdrUUfj9FtIGc5exR091GiEcfeOixjRlLB/oelgvc8qUBr11taHakwBWSawPmnz+H81BqsZ5c4kKWAEM+iWdrrGXVh/pylbYYe80Q/8Otu1jzD4gUys5wV2Ff+3WSqfpm4d5OZWnXiNZ0GibeIg9aCEKsN2qMFYbclg1IUDcqnlrWt02XF9GdrPAiQc6bRomL3zg2+qn9pksi3nVmX1jqkDZNv0i8bJZBK404w66PWXpLwSFGwHBLfltNDR5rIMaj8neUo/QniPL2mUE0IlrM7oJjJrOnFTGfxVOcdE667WNYdQmQpZcOp6+kQBf2t8stxtZLTI40C24itRT9ugOUFH2AhWi6QGig57oeAwaIDUap0FcRRZOoD8J5QLw4if6bLMxBn/tIy+XIye2aidiaArpmtMf9Ui7B8JKfl1L5z3eVkqrBHQVQdlQNJx71zWiwktRI/Svs5MGchvqv6Urg+02HsOreYct7jEOtWCa2tpE1msqTtnC5ZFwQc9xTsnVHQ/6b8h4c/fPHCb55B6H0F+hK9x7/e0nuCougfG25rDELJ7R9wq2wPGR8ryhOcNzRCF3Lo1GHNmOV+MOnvDP6t6IeqauLdYR1J6K1APWC+qtu15wG48coBUndAI3R6lcBet5JLvBNdoDWhB6nfohuLhPiHiUU6LEBvVxbecfRh4k6m8HUyrbDMVOkUlrRtdvgl8DcQuiBbfPM0k4OpA57iuVjWc3tkcIeuQBK6y+AO6Dr46SskLWfp3oFMVaXyAtTyacshRsnKMFSm2VmfBNytOTOaHV/L7+4j28eXj2vw/dTljP+2m5/+k0jZU+3nSf0/fiKoMaejkGd24b6tsFjTQX9KmazWkhGX+f1KCSvA2PExPxM9Zu/rNIHoya/9eK8H2ilcOn57GLEyClf44v1hhE7+q6vJbAyr9XrMruof0Cgsj+trsWGAETVyq0DfbAnrLZaF8CORW7SQHlmJ5Dh14lT1ec4ic+Z2cYfrR9lZOKh0BZQ8fYNmG6w7/Ide/FWhRSe0URLR7sQ5R/93dOoqQ8chdzUKhCvzgNlY1yUFrYQLcj3CJxG1wp0W5MrISuHg8GzGE0sGJj9JiHE2FW6vyrniHTaztU92FNv6wgtiL5rxo9I7cX71QJkMVG9ljeEdqfdErgKnwSO7HHVd2hwRrvCpMhHH3Hnk8XDegHYJf2AFAm+bwEBRTbLfiAfxjZcEnoHF+L/45q+K+Eu9dKEulMVsseiZbLfj2gRWhcDiCnabBWzPugtYwYRjRQ7xq3oX634CGC8b7xw8HQaXHSbhNlv0HnYr+5A8ggslWct5TiUgwU86mzy29SUpZ94PYCr8VbxpXnQpmZp4uSdq+VQVRuSfmn7rWIB4h6GwBMXuMYS7DR2cNtn1HbdA6OpeIEboi/Wt7takYXC0IirX/RXjNPFTnLqXe5XDDa0A+I9vj9HhGYwO7zC8aXCQa/ozdrNNRFpRsW1A+4wYVjTmixdZab18x41nEheuwcplVgAnuEuKgrgtz7O1yrdFk2AFe2hW8BoPr1EtmUQlWiZpfRitWcLqzku0yikWnlf8+Wd2xW39wKcggiD0QsAa/lx4nuNE9NOJ/RSmDn96cRCKt2CS+EARFIYQepHLq4WuO/UxDGHNfs2Cay1+O8TTf9RjaMUWL+8s7BAkO/6EdyEY9vjTX4A964hWXK2V8n225q3Es9CcTqk8aBkLn1dNzDCG0fCqjr7v8+7lfi3C1DQtCjVH8w1xc4csFUbaJPlBgy/5nzfirSjE6yjedhwdBV1wwugLkLqZENoHQnaAVS6Ym8maP2qbNFuHriVlf4saFKhm+PtLdG24f5z4SkVE0qG9RegK5UxZc03JHl8kqByu9xn8saRxzl99ixokOoPoqQcFmnfMEyvO5Wa1ZSj+Lk4GeoUnlVftsokz/eABywe+r1rMonCHwU+fxm8EPmAOcFH10IvzA9hXn81A5nPcoF49DZQX09Yz1vLdH6Amzp6HREXt/FVT+54Yb6Fwn4NUK+5zTDC1TEoDtC+Rqg9zHJyzCqNpTR4qu+KhsRY+YQL4tRbzkBYZ5SuiGij+i5vFEBUy27PGzMYcTraNJ7ivrKk/Bpy7Y+b6oJR1A51bp6C0ENVXbLjARHQTdkdnBqG3UZ0XaAw61khkZ73Nb/OG5ZFSORbAYVhOn4Kp6ZKa4iLEoeU9JUDD8juOaQ80PaR9hosQpxXW4Bv6yV9TEQtm2kIvGv8Dr5QVQugd0nCV0Br5vj6XIMf4CkOUvJGyKabpKXq0BmhKDkEGlOUSUPK1Ra/B7HXwX/naxrdo2KAXQ7yjejMai8XM/l28j4H2lO9fasbfG2Wy+kteZcfnO3jefGM063MnXK0vdATLkubD7CMwYvcgJGj3NDExEuNZnelENKnVvzbZwuS73yJNEMHOmu2D1t6sGl7aIMX1upMZPDqZzRGGt+KaneaKigr3ZVEXusvKLWgqc0oxfJeAzZNEW37rRRFGlAAsXDO6EYptihwTodVHBoApR+/pIOQnlAU1+4kl6xuAxiDrapXjiRIsiGmNgZjohqqyrr4K8e5c3i1oEzPzR+rmR15vZv2YPGxWeZzEP8JsxlRtZv8IahnuHT//Fgz91IB+okDeXdFjm395DCsiXkVHTds8FwD8+fdfoLZE4mwQgygrEryl98e7MNpub/m4h3gRWrKpRnORQmzAj7zzO01Ifa0op4woJ0r9Vpz4kZ/Bmvw9qDe7wfy3SgFF/Rq83UbvB+rHZAX1ZUfUwmfHa/8FjZpHqn9+vPqXSSpqX4tLQ64GAnkTwu0Ac8Q184qXfMgzbXThhxpYVId9KXfGiKuRBpf1YbQLuuSlSWjWKo23u+AprssLvMRK+VAmN+LI3uU3HOXzizMsg76RwWfjN5g8H7Xdz8Yc4/Dz8+bt5+KtcJVs6oPIF4ttVSEp0b01/EHcViOmFvnLpokZebnPKLEL5jAY8PtNknjAlY/B5RWUrS8xAbENXcP/jw7XF2e8bd1tctbGxqZINNzFiQQG4KBHGC9SMB/HqhkH4YuKIgvicL5iFhrU2aV8uDjLyIiDZTtcYf+EQR0kAOFJE9SLOFGQP05AauH9r8oQiu16cPn3//5/sS9oESc1WjrzTStIqQmmIXTKAe7iTQcSyiChXCzdyx8wW+VilZQXZ/DUKnebr3Oli7uwAFL9+7/+N+1CorqP1qPeFMALC1mDSVwc1Q8XT4BVL60QM1zyu8OGxKQXmBg6wojbzQaTaBH4WorA9sTUl29BB7yl1kd8T5c+XVQF/pQLCQz0D9tkHcFkwEv88BkBxR/PsPCZrEi3RWlgACDUXHx59dmY0YIDYq9iekX8iT9RO0pJWo9NSeSDPQU/7zSJPKu/4MkWH4UZ9Pdnwa/WetJY/v6v/2ddov4tsMsv4TqjaaqvwxL083Sa+uflTsq+klIBcIoqP+0hHp5dVqFfutYRmGtelhkSj+B+Jfv5m58vOJ9rVgrSWL4hSOhMKI8SEMzw0sUDpyhLgWp5qXZpyzQHl/DPie9YgJlqkTPeAfwg4J84oC+zNMFbVth3jHJOl6MLunFNMC5Qmm+Ax4JSQ4HFtyEeDAIttwZE4Q/IgIANYeXm3YQYk4Vw0qcj4OmLFdX07SpU2xYrtM3ZUCaoo0I1Z3D5GZ/ZSVxQMjOu9qyThNzhCWahL3Y4g5hVT5tOdpHcXjbrHR7m7P/7nxfldnFZvbYM4zvAMvzmk77dXFb4vLnkOmRAoqXRPDEImGW3G377lbCuMVEtV6jYIlmGmMG/oFDEcL0D9ZJPhgFipo/CteHzh3eqp+ulPEv6vfFBXEj27qrG4cv9+jC4fqdkVpKjft3oBVqCCrx9R01j22RVWInUCDRi3mEoehTJRPHL9WBUZzZYUaYEJSNYld/cgBk2ADYOswR6gEgduqqzhmITI9Im6JeWsYFruUknXyiHue6VMm98B++A+pq7jXgZkUrjdXNjkrjfoq3HXjeKrHLTi14JISRUodNjXLsROZ7BktiuKjUtQq0B1yqwmgyBGuNZfN2RmqkAm8HZIrW4TlkAWi2YEr3VvVamTkX1JdVZzwOvVPS1GzuanrlKreR8b3eutTIds+BIQ6RcH8sdz9jLIak07XQCA3HPEUiIujIUJdWkXfZdQ95DIH459AOqnC/3fAYOgyY/njgGmKxCfqGHdtnYcCSScnl2c8EWDbRO3UH30XKFs8nTx0mtnZAZqFsQ5VAn3yaZGK0walNDoJhGXHaXdONbM3rN2nja2C8WxWVDEkwrid9qO06p9O4IOEhRTj88r3BzW2muJnr29//8b+xicSlbVxcE6NqLy1Odeac7axmJTVftNfBoR9NndPT50Y4+P9pRVvO4milhsrdmDWgzy63TJMY+8CQIrSiYLmibhSm6TIQHYH3DAAal1QPvQ4MA05viEVOkejV7tvw56knYTML1Lc/RP+w5dYtpjT7Pbv60roYwhA0MQM/jxkt919xLCKWqTilknOUWs1qaa/XdJr+nxLLWupMgnXL4iGR033WT0TFR93fAzhscYB9Qjj71Z4GpbzGEoiC2xJWcreGAXVjRPTa8tJzISzbFvYCXe/76yrw+GPJBXqUI4mJ0YP/v/2CgJqE6UX9viOHAFQ304guciXsRAZ4v8Y7WREA1SNaT79820glRO+njpN+pJXhibJ3OviMjSRy9hBdE0nyURMjsN+tFuTm/K/lfqffMsWDAKQ2LtQdziREHn7IBU03a30rd7beXw9u8oEQe/NxlWOW3pbx+Nl+UeEEewrVdYyB2mYyEzTtQ9jeamzXQCdPNL013U2Be7C7pLjBz+pH06IKlXjfIpWtvNPqque6i1mLEu3Ml1VFbV2parqXJA90Q16Mu1T4VPNFK13Ko1zsJtWjYTjEvnmGu0cUwOoUU3kJTYdNffEmWwbhhBk2NqrcGmRU9Fern4ajnusvH9LlDjxv0Te3rVR29HX8nOlLp+zEfnlj9MENQ5N+//fPXxgZkQDJstOsBv435qr6++VpfZ5rKGq7Le7ompblfTs9WllOi1P7Lc4cD0PYl5WFJo86mi+IZ1g9dNK3SvXLnbef6kSIhf3Y//47ygsJFQJvFbKkCbJE3bTi6linaPs9ztPJHWkIiAZ3GSlrmHUI6KelQ2SVxFdEhZytnILUQn4aa8O5QA/X//N/wvYaJ38hQY/aEu/LDBCRlUl3+Bf9t/GrciGKvWNNlvZi4E5FnZPuQdfQ07fqvGiK8yQ0Kn3cKRsucp4miGp/yJF0/irf6rQuKqIWByPTB+9voAzC5N5isCF3qKHLiLKrg3Tf8F7+jW5qVmMg8WWxv4Pvv8S/np2gLD0SyrCzFROdvxM/B4Ypgwj6vKVHatxg/Asti0AWM7qN/rasysjLXd6jvQcuxRNviHScu3pvOi6Mrlicvi5Pah7t63Bn9Ac3bD9lBPObc3l1lqmOa8I65xrm+Rf3waUN5RGd0UYq0iokJghL3Rb6+qV3Z5DZeHfEb9zqz0XPc5614g5yX7zJlMocV5g0NszV3GgBiyCPwroXMOeoVNbqO4HZQQ9YglgP1n0AQSLhEeEBroXLXUlnPinjmE5OPWf6xE5P3Tkz+tInJT0+MHG5+dCIUv0krg0tYVFmkuYY/MAHfp5gRXqxxvLESGQL0nb8XWU/p6hROGTSvAEe9eA/Itb5FPAhy4SU0YvgwoSR8+mx9oPmBd7jcDjUk71o1cfMRqEVw0z4w33DuaRCwX+ckGKvE4CYJ0/oUjfGeJV2cCcyoeDuMGk7Zup9JEVNPVL9QlTqmeAnWDbJV1bXqYfLsqqN2Rkch49qq0FM0vQ8tHe9Xi/YVKeL+16yxYRqF74NWty0Y+lviiVAVIXT1IWuufVUlRU+HsKjqLhvJSJM/blXWl5eSgVBF1aFWxNS3+i3kMhcv37gHiiZF6PKTC/lD6Bmgiag6zYdtUuzekgqbFxLdcXKbE8b1be+rAak011wnO/9EXmlfNWoLQ0fuXm6Xp2B+SH1JXI5Q59DlSZeSbDWsYcE1ZQC4+WrFU1ziFQ4u/DfYPAzOGagcmEgQyLIoMBHDHrVMHqKJStf7JNmUFDXNrzMWPf3uDCoCXlDDA1UD1JM/k9ECeATIRwY3YRIdChgcfNQQCeuSb3osq9vV5f8PMALw6w=='
_QUESTIONS = '{"items": [{"type": "classify", "q": "The robot sometimes makes a random move, only to see what happens. Which component of the learning agent is this?", "options": ["Performance element", "Critic", "Learning element", "Problem generator"], "answer": 3, "explain": "The problem generator suggests moves that bring new experience. The performance element would take the best known move."}, {"type": "predict", "q": "The old guess is 4. The robot gets −1 and the best guess on the next square is 10. With alpha 0.5 and gamma 1, what is the new guess?", "options": ["4", "5", "6.5", "9"], "answer": 2, "explain": "It got −1 + 10 = 9. The surprise is 9 − 4 = 5. Half of it is added: 4 + 2.5 = 6.5."}, {"type": "debug", "q": "This robot practises for hours and never improves. Which line is wrong?", "code": ["for episode in range(500):", "    Q = np.zeros((70, 4))", "    state, _ = env.reset()", "    finished = False", "    while not finished:", "        ...  # choose, step, learn"], "answer": 1, "explain": "The table Q is emptied at the start of every episode, so everything that was learned is lost. Line 2 must stand before the loop."}, {"type": "mcq", "q": "You raise the goal reward from 50 to 200, and the points per episode rise by 150. Did the robot get better?", "options": ["Yes, four times better", "Not necessarily: compare the steps, because the scale of the points changed", "Yes, the points are the measure", "No, more reward always makes it worse"], "answer": 1, "explain": "The same route now simply pays more. To compare two settings, use a measure that the setting does not change, for example the number of steps."}]}'
