"""Helper file for Extension_Vacuum_Agents_90_Minutes.ipynb: the flat, the pictures and the checks.

Keep this file in the same folder as the notebook. You do not need to read it or change it.
It uses only the Python standard library.
"""
import __main__  # the notebook: your run_agent and MemoryAgent live there
import inspect
import io
import random
import tokenize
from dataclasses import dataclass

__all__ = ["MOVES", "OPPOSITE", "ACTIONS", "next_place", "Percept", "Flat", "picture", "watch", "compare", "report",
           "check_1", "check_2", "check_3", "check_4", "check_5", "check_bonus"]

MOVES = {"LEFT": (-1, 0), "RIGHT": (1, 0), "UP": (0, -1), "DOWN": (0, 1)}
OPPOSITE = {"LEFT": "RIGHT", "RIGHT": "LEFT", "UP": "DOWN", "DOWN": "UP"}
ACTIONS = ("SUCK", *MOVES, "STOP")
PLAN = ["...#..",
        ".#....",
        "....#.",
        ".#...."]  # a dot is free floor, # is furniture


def next_place(place, direction):
    """The square you reach from `place` when you move one step in `direction`."""
    return place[0] + MOVES[direction][0], place[1] + MOVES[direction][1]


FLOOR = [(x, y) for y, row in enumerate(PLAN) for x, cell in enumerate(row) if cell == "."]


@dataclass(frozen=True)
class Percept:
    """What the robot senses at one moment."""
    place: tuple   # (column, row) of the robot
    dirty: bool    # is there dust on this square?
    free: tuple    # directions that are not blocked


class Flat:
    """The environment: a small flat with dust."""

    def __init__(self, seed=1, dust=8, new_dust=False, limit=80):
        self._random = random.Random(seed)
        self.dust = set(self._random.sample(FLOOR, dust))
        self.first_dust = set(self.dust)
        self.new_dust = new_dust
        self.limit = limit
        self.place = (0, 0)
        self.cleaned = 0      # squares cleaned
        self.steps = 0        # actions used
        self.sucks = 0        # times the suction was used
        self.finished = False
        self.stopped = False
        self.history = []     # (percept, action) for every step
        self.fallen = []      # (step, square) for dust that fell later

    def percept(self):
        free = tuple(d for d in MOVES if next_place(self.place, d) in FLOOR)
        return Percept(self.place, self.place in self.dust, free)

    def _dust_falls(self):
        if self.new_dust and self.steps % 10 == 0:
            square = self._random.choice(FLOOR)
            if square not in self.dust:
                self.dust.add(square)
                self.fallen.append((self.steps, square))

    def do(self, action):
        if action not in ACTIONS:
            raise ValueError(f"{action!r} is not an action. The actions are {', '.join(ACTIONS)}. "
                             "Did you replace every ... ?")
        if self.finished:
            return
        self.history.append((self.percept(), action))
        self.steps += 1
        if action == "SUCK":
            self.sucks += 1
            if self.place in self.dust:
                self.dust.remove(self.place)
                self.cleaned += 1
        elif action in MOVES and next_place(self.place, action) in FLOOR:
            self.place = next_place(self.place, action)
        self._dust_falls()
        if action == "STOP":
            self.stopped = True
            used = self.steps
            while self.new_dust and self.steps < self.limit:  # the day goes on without the robot
                self.steps += 1
                self._dust_falls()
            self.steps = used
        self.finished = self.stopped or self.steps >= self.limit

    def trace(self, lines=8):
        """Print the first steps as: percept -> action."""
        for i, (p, action) in enumerate(self.history[:lines], 1):
            print(f"{i:>3}.  at {p.place}  {'dirty' if p.dirty else 'clean'}   ->  {action}")
        if len(self.history) > lines:
            print(f"     ... and {len(self.history) - lines} more steps")


# ---------- pictures ----------
def _html(text):
    try:
        from IPython.display import HTML, display
        display(HTML(text))
        return True
    except ImportError:
        return False


_CARD = ("font-family:Segoe UI,system-ui,sans-serif;color:#1c2b4b;background:#f7f9fc;border:1px solid #d5deea;"
         "border-radius:12px;padding:12px 14px;display:inline-block;margin:4px 0")
_count = 0


def picture(world, title="", speed=0.2):
    """Show the flat. If the robot has worked, its run is replayed; click the picture to see it again."""
    global _count
    _count += 1
    s, n = 64, len(world.history)
    run = f"dur='{max(1, n) * speed:.2f}s' begin='0s;flat{_count}.click' fill='freeze'"
    out = [f"<svg id='flat{_count}' width='{6 * s}' height='{4 * s}' viewBox='0 0 {6 * s} {4 * s}' style='border-radius:8px;cursor:pointer'>"]
    for y, row in enumerate(PLAN):
        for x, cell in enumerate(row):
            out.append(f"<rect x='{x * s}' y='{y * s}' width='{s}' height='{s}' fill='{'#e9d3b4' if (x + y) % 2 else '#efdcc1'}'/>")
            if cell == "#":
                out.append(f"<rect x='{x * s + 6}' y='{y * s + 9}' width='{s - 12}' height='{s - 14}' rx='10' fill='#2f4270'/>"
                           f"<rect x='{x * s + 13}' y='{y * s + 22}' width='{s - 26}' height='{s - 33}' rx='6' fill='#5670a8'/>")
    spots = [(0, sq, 0) for sq in world.first_dust] + [(1, sq, step) for step, sq in world.fallen]
    cleaned = {}
    for i, (p, action) in enumerate(world.history):
        if action == "SUCK" and p.dirty:
            cleaned.setdefault(p.place, []).append(i + 1)
    for _, (x, y), born in sorted(spots, key=lambda q: q[2]):
        gone = next((t for t in cleaned.get((x, y), []) if t > born), None)
        rng = random.Random(x * 31 + y * 7 + born)
        dots = "".join(f"<circle cx='{x * s + rng.uniform(12, s - 12):.0f}' cy='{y * s + rng.uniform(12, s - 12):.0f}' "
                       f"r='{rng.uniform(2, 4.4):.1f}' fill='{rng.choice(['#5a4632', '#7b6446', '#3f3a3a'])}'/>" for _ in range(13))
        if n == 0:
            out.append(f"<g>{dots}</g>")
            continue
        marks = [(0.0, 0 if born else 1)] + ([(min(born, n) / n, 1)] if born else []) + ([(gone / n, 0)] if gone else [])
        times = ";".join(f"{t:.4f}" for t, _ in marks)
        values = ";".join(str(v) for _, v in marks)
        shown = 0 if gone else 1
        anim = f"<animate attributeName='opacity' calcMode='discrete' values='{values}' keyTimes='{times}' {run}/>" if len(marks) > 1 else ""
        out.append(f"<g opacity='{shown}'>{dots}{anim}</g>")
    centre = lambda sq: (sq[0] * s + s / 2, sq[1] * s + s / 2)
    way = [centre(p.place) for p, _ in world.history] + [centre(world.place)]
    if n:
        out.append("<polyline fill='none' stroke='#5a49c6' stroke-width='3' stroke-opacity='.35' stroke-linejoin='round' points='"
                   + " ".join(f"{x:.0f},{y:.0f}" for x, y in way) + "'/>")
    ring = "#b9c6d8" if world.stopped else "#58d5c9"
    move = ""
    if n:
        values = ";".join(f"{x:.0f},{y:.0f}" for x, y in way)
        move = f"<animateTransform attributeName='transform' type='translate' values='{values}' {run}/>"
    x, y = way[-1]
    out.append(f"<g transform='translate({x:.0f},{y:.0f})'><ellipse cx='2' cy='5' rx='23' ry='22' fill='#1c2b4b' opacity='.22'/>"
               f"<circle r='21' fill='#3a4c75' stroke='#e6ecf5' stroke-width='3'/><path d='M-15 13 A20 20 0 0 0 15 13' fill='none' stroke='#93a3ba' stroke-width='4' stroke-linecap='round'/>"
               f"<circle cy='-6' r='8' fill='#f2f5fa' stroke='#1c2742' stroke-width='2'/><rect x='-6' y='7' width='12' height='4' rx='2' fill='{ring}'/>{move}</g></svg>")
    total = len(world.first_dust) + len(world.fallen)
    end = "stopped by itself" if world.stopped else "still running when the battery was empty" if n else "not started"
    note = f"cleaned {world.cleaned} of {total} &nbsp;·&nbsp; {world.steps} steps &nbsp;·&nbsp; {end}"
    ok = _html(f"<div style='{_CARD}'><b style='font-size:15px'>{title or 'The flat'}</b><div style='margin:2px 0 8px;font-size:13.5px'>{note}</div>{''.join(out)}</div>")
    if not ok:
        print(title, "|", note.replace("&nbsp;", ""))


def _new(agent):
    return agent() if inspect.isclass(agent) else agent


def _loop(agent, world):
    while not world.finished:
        world.do(agent(world.percept()))
    return world


def watch(agent, seed=1, title="", **options):
    """Run one agent with YOUR loop from Task 1 and replay what it did."""
    world = Flat(seed, **options)
    if not hasattr(__main__, "run_agent"):
        print("Run the cell of Task 1 first, then run this cell again.")
        return None
    try:
        __main__.run_agent(_new(agent), world)
    except Exception as error:
        print(f"The agent could not run yet. {type(error).__name__}: {error}")
        return None
    if world.steps == 0:
        print("Nothing happened. Finish Task 1 first, then run this cell again.")
        return None
    picture(world, title or getattr(agent, "__name__", "agent"))
    return world


def compare(agents, measure, flats=40, **options):
    """Give every agent the same flats and show its average score."""
    if _open("", measure):
        print("Finish Task 4 first (look for TODO), then run this cell again.")
        return
    rows = []
    for name, agent in agents.items():
        if _open("", agent):
            print(f"{name}: this agent still has a TODO. Finish its task, then run this cell again.")
            continue
        try:
            worlds = [_loop(_new(agent), Flat(seed, **options)) for seed in range(flats)]
            rows.append((name, sum(measure(w) for w in worlds) / flats,
                         sum(w.cleaned for w in worlds) / flats, sum(w.steps for w in worlds) / flats,
                         sum(len(w.dust) for w in worlds) / flats))
        except Exception as error:
            print(f"{name}: not ready yet. {type(error).__name__}: {error}")
    if not rows:
        return
    best, widest = max(r[1] for r in rows), max(1, max(abs(r[1]) for r in rows))
    body = "".join(
        f"<tr><td style='padding:5px 12px 5px 0;text-align:left'><b>{name}</b></td>"
        f"<td style='text-align:left;width:270px'><span style='display:inline-block;vertical-align:middle;height:16px;border-radius:4px;"
        f"width:{max(2, 200 * abs(v) / widest):.0f}px;background:{'#cb3347' if v < 0 else '#5a49c6' if v == best else '#a9b9d6'}'></span> <b>{v:.1f}</b></td>"
        f"<td style='padding-left:14px'>{c:.1f}</td><td style='padding-left:14px'>{st:.1f}</td><td style='padding-left:14px'>{left:.1f}</td></tr>"
        for name, v, c, st, left in rows)
    ok = _html(f"<div style='{_CARD}'><table style='border-collapse:collapse;font-size:14px;color:#1c2b4b;background:none'>"
               f"<tr style='color:#5c6c86'><td>agent</td><td style='text-align:left'>average score over {flats} flats</td><td style='padding-left:14px'>cleaned</td>"
               f"<td style='padding-left:14px'>steps</td><td style='padding-left:14px'>dust left</td></tr>{body}</table></div>")
    if not ok:
        for name, v, c, st, left in rows:
            print(f"{name:<12} score {v:6.1f}   cleaned {c:4.1f}   steps {st:5.1f}   dust left {left:4.1f}")


# ---------- checks ----------
_done = {}


def _result(task, problem, praise):
    _done[task] = problem is None
    print(f"PASS     {task}: {praise}" if problem is None else problem if problem.startswith("TODO") else f"NOT YET  {task}: {problem}")


def _open(task, *parts):
    """A message when there are still three dots in the student's code, else None."""
    count = 0
    for part in parts:
        for function in [f for f in vars(part).values() if inspect.isfunction(f)] if inspect.isclass(part) else [part]:
            try:
                source = inspect.cleandoc(inspect.getsource(function))
                count += sum(k.type == tokenize.OP and k.string == "..." for k in tokenize.generate_tokens(io.StringIO(source).readline))
            except Exception:  # no source to read: the test below still finds the mistake
                pass
    if count:
        return f"TODO     {task}: {count} {'line is' if count == 1 else 'lines are'} still open. Replace the three dots ... and run the cell again."
    return None


def _try(test):
    try:
        return test()
    except NameError as error:
        if getattr(error, "name", None) in ACTIONS or any(f"'{a}'" in str(error) for a in ACTIONS):
            return "an action is text, so write it in quotes, for example \"LEFT\""
        return f"your code stopped with {type(error).__name__}: {error}"
    except Exception as error:
        return f"your code stopped with {type(error).__name__}: {error}"


def check_1(run_agent):
    def test():
        seen, world = [], Flat(3)

        def agent(percept):
            seen.append(percept)
            return "SUCK" if getattr(percept, "dirty", False) else "STOP" if len(seen) > 5 else "RIGHT"

        run_agent(agent, world)
        if not seen:
            return "the agent was never asked. Look at line 2: action = agent(percept)"
        if not isinstance(seen[0], Percept):
            return "the agent did not receive a percept. Look at line 1: world.percept() needs its brackets ()"
        if world.steps == 0:
            return "the world never changed. Look at line 3: world.do(action)"
        if len(seen) != world.steps:
            return "sense, decide and act must each happen once per round"
        if seen != [old for old, _ in world.history]:
            return "the agent decided with an old percept. Line 1 must stand inside the loop, so it senses in every round"
        return None
    _result("Task 1", _open("Task 1", run_agent) or _try(test), "your loop senses, decides and acts.")


def check_2(agent):
    def test():
        if agent(Percept((0, 0), True, ("RIGHT",))) != "SUCK":
            return 'on a dirty square the agent must return "SUCK". Look at lines 1 and 2'
        moves = {agent(Percept((1, 2), False, ("LEFT", "UP"))) for _ in range(200)}
        if moves == {"SUCK"}:
            return "it sucks on a clean square too. Line 1 must ask: percept.dirty"
        if not moves <= {"LEFT", "UP"}:
            return f"on a clean square it returned {sorted(map(str, moves))}. Line 3 must choose from percept.free"
        if len(moves) == 1:
            return "it always takes the same direction. Use random.choice(percept.free)"
        return None
    _result("Task 2", _open("Task 2", agent) or _try(test), "two rules, and the agent works.")


def check_3(Agent):
    def test():
        a = Agent()
        a(Percept((0, 0), True, ("RIGHT",)))
        if (0, 0) not in a.visited:
            return "the robot does not remember where it is. Line 1: self.visited.add(percept.place)"
        a = Agent()
        a.visited.add((2, 1))
        if a(Percept((1, 1), False, ("RIGHT", "LEFT"))) != "LEFT":
            return "it went back to a square it knows. Line 2: ... next_place(percept.place, d) not in self.visited"
        a = Agent()
        a.visited.add((1, 0))
        if a(Percept((0, 0), False, ("RIGHT",))) != "STOP":
            return 'everything is visited and there is no way back, so line 3 must return "STOP"'
        for seed in range(20):
            world = _loop(Agent(), Flat(seed))
            if world.dust or not world.stopped:
                return f"in flat {seed} it left {len(world.dust)} dirty squares or did not stop"
        return None
    _result("Task 3", _open("Task 3", Agent) or _try(test), "it cleaned 20 different flats and stopped by itself.")


def check_4(score):
    def test():
        world = Flat(1)
        world.cleaned, world.steps = 5, 20
        got = score(world)
        if got == 50 + 20:
            return "the cost must be taken away, not added. Line 3: points - cost"
        if got != 30:
            return f"5 cleaned squares and 20 steps should give 30, but your function gives {got!r}"
        return None
    _result("Task 4", _open("Task 4", score) or _try(test), "5 cleaned squares in 20 steps score 30.")


def check_5(expected, rational_agent):
    def test():
        got = expected([(0.5, 80), (0.5, 20)])
        if not isinstance(got, (int, float)) or abs(got - 50) > 1e-9:
            return f"half the time 80 and half the time 20 should give 50, but expected() gives {got!r}. Line 1: p * value"
        for best in "xyz":
            options = {k: [(0.9, 90 if k == best else 40), (0.1, 0)] for k in "xyz"}
            if rational_agent(options) != best:
                return "it did not pick the highest expected score. Line 2 compares expected(routes[name]) with expected(routes[best])"
        return None
    _result("Task 5", _open("Task 5", expected, rational_agent) or _try(test), "the agent takes the route with the highest expected score.")


def check_bonus(Agent):
    def test():
        mine = [_loop(Agent(), Flat(s, new_dust=True, limit=160)) for s in range(20)]
        old = [_loop(__main__.MemoryAgent(), Flat(s, new_dust=True, limit=160)) for s in range(20)]
        a, b = (sum(len(w.dust) for w in g) / 20 for g in (mine, old))
        return None if a < b - 1 else f"it leaves {a:.1f} dirty squares on average, the old agent leaves {b:.1f}. It must keep patrolling"
    _result("Bonus", _open("Bonus", Agent) or _try(test), "the new agent also finds dust that falls later.")


def report(name=""):
    print(f"Vacuum agents, report   {name}")
    for task in ["Task 1", "Task 2", "Task 3", "Task 4", "Task 5", "Bonus"]:
        print(f"  {task}: {'PASS' if _done.get(task) else 'not finished'}")
