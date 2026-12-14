"""Helper file for Extension_Restaurant_Agents_Colab.ipynb: the pictures, the checks and the model download.

Keep this file in the same folder as the notebook. You do not need to read it or change it.
"""
import __main__  # the notebook: your serve, choose, env, orders, model and tools live there
import ast
import html
import inspect
import io
import json
import os
import random
import re
import threading
import time
import tokenize
import uuid
import warnings

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"     # this model needs no account
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

import gymnasium as gym
import numpy as np
from IPython.display import HTML, clear_output, display

__all__ = ["load_model", "number_in", "dish_in", "try_waiter", "show_steps", "ask", "visit", "exam", "show_tools",
           "show_floor", "walk", "watch", "show_learning", "finished", "report",
           "check_1", "check_2", "check_3", "check_4", "check_5", "check_6", "check_bonus"]

# ------------------------------------------------------------------ the language model
MODEL_NAME = "LiquidAI/LFM2.5-350M"


def _fetch():
    """Download the model in the background while Part 1 is done."""
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_NAME, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    except Exception:
        pass                                          # load_model() tries again and shows the reason


_loaded = {}
_download = threading.Thread(target=_fetch, daemon=True)
_download.start()


def load_model(name=MODEL_NAME):
    """Load a small Hugging Face model and connect it to LangChain."""
    if name in _loaded:
        return _loaded[name]
    from typing import Any

    import torch
    import transformers
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.utils.function_calling import convert_to_openai_tool
    transformers.logging.set_verbosity_error()

    class LocalChat(BaseChatModel):
        """LangChain chat model that runs on this machine and can ask for tools."""
        net: Any
        tok: Any
        max_new_tokens: int = 120

        @property
        def _llm_type(self):
            return "local-transformers"

        def bind_tools(self, tools, **kwargs):
            return self.bind(tools=[convert_to_openai_tool(t) for t in tools])

        def _generate(self, messages, stop=None, run_manager=None, tools=None, **kwargs):
            chat = []
            for m in messages:
                if isinstance(m, SystemMessage):
                    chat.append({"role": "system", "content": m.content})
                elif isinstance(m, HumanMessage):
                    chat.append({"role": "user", "content": m.content})
                elif isinstance(m, ToolMessage):
                    chat.append({"role": "tool", "name": m.name, "content": m.content, "tool_call_id": m.tool_call_id})
                else:
                    entry = {"role": "assistant", "content": m.content or ""}
                    if m.tool_calls:
                        entry["tool_calls"] = [{"type": "function", "id": c["id"], "function": {"name": c["name"], "arguments": c["args"]}} for c in m.tool_calls]
                    chat.append(entry)
            inputs = self.tok.apply_chat_template(chat, tools=tools or None, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(self.net.device)
            with torch.no_grad():
                out = self.net.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            raw = self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
            calls = []
            for block in re.findall(r"<\|tool_call_start\|>(.*?)(?:<\|tool_call_end\|>|$)", raw, re.S):    # [order_food(dish='momo', quantity=2)]
                try:
                    for node in ast.parse(block.strip(), mode="eval").body.elts:
                        calls.append((node.func.id, {k.arg: ast.literal_eval(k.value) for k in node.keywords}))
                except Exception:
                    pass
            for block in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", raw, re.S):                      # {"name": ..., "arguments": ...}
                try:
                    call = json.loads(block.strip())
                    calls.append((call["name"], call.get("arguments") or {}))
                except Exception:
                    pass
            text = re.sub(r"<\|tool_call_start\|>.*?(<\|tool_call_end\|>|$)|<tool_call>.*?(</tool_call>|$)", "", raw, flags=re.S)
            for special in self.tok.all_special_tokens:
                text = text.replace(special, "")
            tickets = [{"name": n, "args": a if isinstance(a, dict) else {}, "id": "call_" + uuid.uuid4().hex[:8], "type": "tool_call"} for n, a in calls]
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text.strip(), tool_calls=tickets))])

    print("Loading the model. If the download is still running, this takes a minute or two ...")
    _download.join()
    gpu = torch.cuda.is_available()
    tok = transformers.AutoTokenizer.from_pretrained(name)
    net = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if gpu else torch.float32).to("cuda" if gpu else "cpu").eval()
    _loaded[name] = LocalChat(net=net, tok=tok)
    print(f"Ready: {name}, {sum(p.numel() for p in net.parameters()) / 1e6:.0f} million numbers, running on the {'GPU' if gpu else 'CPU'}.")
    return _loaded[name]


# ------------------------------------------------------------------ drawing
INK, SOFT, RULE = "#1c2b4b", "#5c6c86", "#d5deea"
AMBER, INDIGO, TEAL, RED = "#b96c00", "#5a49c6", "#0b858c", "#cb3347"
WAITERS = {"rules": ("Rule waiter", AMBER, "#fdf1dc", "#e9b23c"), "language": ("Language waiter", INDIGO, "#ebe8fb", "#a99ee6"), "learning": ("Learning waiter", TEAL, "#dff1f1", "#58d5c9")}
FACE = "font-family:'Segoe UI',system-ui,-apple-system,Roboto,sans-serif"
CODE = "font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-weight:600"
_ids = iter(range(10 ** 6))
_esc = lambda text: html.escape(str(text)).replace("\n", "<br>")


def _card(inner, title="", width=680):
    head = f"<div style='font-size:17px;font-weight:700;margin:0 0 10px'>{title}</div>" if title else ""
    display(HTML(f"<div style=\"{FACE};box-sizing:border-box;max-width:{width}px;color:{INK};background:#f4f7fb;border:1px solid {RULE};border-radius:14px;padding:16px 18px;margin:6px 0;line-height:1.45;font-size:15px\">{head}{inner}</div>"))


def _bowl(x, y, k=1):
    momo = "".join(f"<ellipse cx='{a}' cy='{b}' rx='8.5' ry='6.5' fill='#fdf3df' stroke='#d9c094' stroke-width='1.2'/>" for a, b in ((-9, -9), (9, -9), (0, -13)))
    return f"<g transform='translate({x} {y}) scale({k})'>{momo}<path d='M-20 -7 C-18 9 18 9 20 -7 Z' fill='#c93a2b'/></g>"


def _waiter(eye="#58d5c9", tray=True):
    """The robot, standing on (0, 0), about 80 units high."""
    arm = ("<path d='M18 -27 Q31 -33 27 -57' stroke='#8b9bb4' stroke-width='4.5' fill='none' stroke-linecap='round'/>"
           "<ellipse cx='18' cy='-58' rx='26' ry='6' fill='#7f8fa8'/><ellipse cx='18' cy='-60' rx='26' ry='6' fill='#dfe6f0'/>" + _bowl(18, -62, .78)) if tray else ""
    return ("<ellipse cx='0' cy='3' rx='25' ry='8' fill='#1c2b4b' opacity='.2'/><ellipse cx='0' cy='0' rx='19' ry='7.5' fill='#27365a'/>"
            "<path d='M-18 -3 C-23 -34 -19 -52 0 -52 C19 -52 23 -34 18 -3 C10 4 -10 4 -18 -3 Z' fill='#f1f5fb' stroke='#8b9bb4' stroke-width='1.4'/>"
            f"<rect x='-14.5' y='-45' width='29' height='19' rx='8' fill='#131c30'/><rect x='-8' y='-41' width='5.5' height='9' rx='2.6' fill='{eye}'/><rect x='4' y='-41' width='5.5' height='9' rx='2.6' fill='{eye}'/>"
            "<path d='M0 -21 L-8 -25 V-17 Z M0 -21 L8 -25 V-17 Z' fill='#c93a2b'/>" + arm)


def _robot_icon(who, size=46):
    return f"<svg width='{size}' height='{size}' viewBox='-30 -60 60 72' style='flex:none;display:block'>{_waiter(WAITERS[who][3], False)}</svg>"


def _guest_icon(n, size=42):
    shirt = ["#2f7f86", "#8a5aa8", "#b5533c", "#3d6fb4", "#5d8a3c", "#b3862b", "#7a5c48", "#a4476a"][n % 8]
    hair = ["#2a1d18", "#3b2a20", "#1d1a22", "#6b4a33"][n % 4]
    skin = ["#d9a077", "#c98b62", "#e0ad86"][n % 3]
    long = f"<path d='M-14 -50 C-20 -38 -20 -24 -17 -18 L17 -18 C20 -24 20 -38 14 -50 Z' fill='{hair}'/>" if n % 2 else ""
    return (f"<svg width='{size}' height='{size}' viewBox='-30 -70 60 72' style='flex:none;display:block'>{long}<path d='M-23 0 C-23 -30 23 -30 23 0 Z' fill='{shirt}'/><path d='M-8 -22 Q0 -13 8 -22 L6 -34 H-6 Z' fill='{skin}'/><circle cx='0' cy='-44' r='14.5' fill='{skin}'/>"
            f"<path d='M-15 -45 A15 15 0 0 1 15 -45 Q6 -53 -15 -45 Z' fill='{hair}'/><circle cx='-5' cy='-43' r='1.8' fill='#2a1d18'/><circle cx='5' cy='-43' r='1.8' fill='#2a1d18'/><path d='M-5 -37 q5 4 10 0' stroke='#2a1d18' stroke-width='1.7' fill='none' stroke-linecap='round'/></svg>")


def _call(name, details):
    return f"{name}({', '.join(f'{k}={v!r}' for k, v in details.items())})"


def _chat(rows, who, title="", note=""):
    """One conversation as bubbles. rows: (kind, text), kind is guest, ticket, tool, reply or none."""
    name, colour, tint, _ = WAITERS[who]
    out, step = [], 0
    number = lambda n: f"<span style='flex:none;display:inline-flex;align-items:center;justify-content:center;width:24px;height:24px;border-radius:50%;background:{INK};color:#fff;font-size:13px;font-weight:700'>{n}</span>"
    for kind, text, *extra in rows:
        step = 1 if kind == "guest" else step + 1
        if kind == "guest":
            out.append(f"<div style='display:flex;align-items:flex-end;gap:8px;margin:12px 0 8px'>{_guest_icon(extra[0] if extra else 0)}<div style='background:#fff;border-radius:14px 14px 14px 3px;padding:9px 14px;max-width:75%;box-shadow:0 2px 6px #1c2b4b1c'>{_esc(text)}</div>{number(step)}</div>")
        elif kind in ("ticket", "tool"):
            back, label, ink = ("#fff1cf", f"{name} writes a ticket" if who == "language" else "the rule that fits", AMBER) if kind == "ticket" else ("#fdecef", "the tool answers", RED)
            style = CODE + ";font-size:14px" if kind == "ticket" else "font-size:14.5px"
            out.append(f"<div style='display:flex;align-items:center;gap:8px;margin:7px 0 7px 50px'>{number(step)}<div style='background:{back};border-radius:6px;padding:7px 13px;max-width:78%'><div style='font-size:12.5px;font-weight:650;color:{ink}'>{label}</div><div style='{style};overflow-wrap:anywhere'>{_esc(text)}</div></div></div>")
        elif kind == "none":
            out.append(f"<div style='display:flex;align-items:center;gap:8px;margin:7px 0 7px 50px'>{number(step)}<div style='border:2px dashed #a9b6c9;border-radius:6px;padding:7px 13px;color:{SOFT};font-size:14.5px'>{_esc(text)}</div></div>")
        else:
            out.append(f"<div style='display:flex;align-items:flex-end;justify-content:flex-end;gap:8px;margin:8px 0 4px'>{number(step)}<div style='background:{tint};border-radius:14px 14px 3px 14px;padding:9px 14px;max-width:72%'>{_esc(text)}</div>{_robot_icon(who)}</div>")
    if note:
        out.append(f"<div style='color:{SOFT};font-size:14px;margin-top:10px'>{note}</div>")
    _card("".join(out), title or f"<span style='color:{colour}'>{name}</span>")


# ------------------------------------------------------------------ parts 1 and 2: serving customers
EXAM = [("Can I see the menu?", "show_menu", {}), ("A table for 4, please.", "find_table", {"people": 4}),
        ("I want to order 2 momo.", "order_food", {"dish": "momo", "quantity": 2}), ("The bill, please.", "get_bill", {}),
        ("I am hungry. What dishes do you have?", "show_menu", {}), ("There are 3 of us. Where can we sit?", "find_table", {"people": 3}),
        ("Please bring me one thukpa.", "order_food", {"dish": "thukpa", "quantity": 1}), ("How much do I have to pay?", "get_bill", {})]
_exam = {}
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def number_in(text):
    """The first number in a sentence. No number means 1."""
    for word in text.lower().replace(",", " ").replace(".", " ").replace("?", " ").split():
        if word.isdigit():
            return int(word)
        if word in WORDS:
            return WORDS[word]
    return 1


def dish_in(text):
    """The first dish of the menu that appears in a sentence."""
    for dish in __main__.MENU:
        if dish in text.lower():
            return dish
    return ""


def try_waiter(waiter, message, guest=0):
    """Serve one customer with the rule waiter and draw what happened."""
    action, details = waiter(message)
    rows = [("guest", message, guest), ("ticket", _call(action.__name__, details)) if action else ("none", "No rule fits this message.")]
    _chat(rows + [("reply", __main__.serve(waiter, message))], "rules")


def _rows(messages, guest=0):
    rows = []
    for m in messages:
        if m.type == "human":
            rows.append(("guest", m.content, guest))
        elif m.type == "ai":
            rows += [("ticket", _call(c["name"], c["args"])) for c in m.tool_calls]
            if not m.tool_calls:
                if rows and rows[-1][0] == "guest":
                    rows.append(("none", "No ticket. It answers without using a tool."))
                rows.append(("reply", m.content or "(no answer)"))
        elif m.type == "tool":
            rows.append(("tool", m.content))
    return rows


def show_steps(result, guest=2):
    """Draw every message that LangChain collected."""
    _chat(_rows(result["messages"], guest), "language")


def ask(waiter, message, guest=2):
    """Ask the LangChain waiter one thing and draw the steps."""
    show_steps(waiter.invoke({"messages": [{"role": "user", "content": message}]}), guest)


def visit(waiter, messages, guest=5):
    """A whole visit: the list of messages grows, so the waiter can remember."""
    history = []
    for n, text in enumerate(messages, 1):
        history = waiter.invoke({"messages": [*history, {"role": "user", "content": text}]})["messages"]
        clear_output(wait=True)
        _chat(_rows(history, guest), "language", note=f"Message {n} of {len(messages)} is served." + (" The next one is on its way ..." if n < len(messages) else f" The conversation now holds {len(history)} messages. The model reads all of them before it writes."))


def _draw_exam(title):
    names = [k for k in ("rules", "language") if k in _exam]
    grid = "display:grid;grid-template-columns:" + ("1fr 1.15fr" if len(names) == 1 else "1.1fr 1fr 1fr") + ";gap:12px;align-items:center"
    head = f"<div style='{grid};padding-bottom:8px;font-weight:700'><span>The customer says</span>" + "".join(
        f"<span style='display:flex;align-items:center;gap:8px;color:{WAITERS[k][1]}'>{_robot_icon(k, 34)}{WAITERS[k][0]}</span>" for k in names) + "</div>"
    body = ""
    for i, (message, tool_name, details) in enumerate(EXAM):
        cells = ""
        for k in names:
            if i >= len(_exam[k]):
                cells += f"<span style='color:{SOFT}'>...</span>"
                continue
            ticket, right = _exam[k][i]
            mark = f"<span style='flex:none;display:inline-flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:50%;background:{TEAL if right else RED};color:#fff;font-weight:700;font-size:14px'>{'✓' if right else '✕'}</span>"
            cells += f"<span style='display:flex;align-items:center;gap:8px;min-width:0'>{mark}<span style='{CODE if ticket else ''};font-size:13px;overflow-wrap:anywhere;color:{INK if ticket else SOFT}'>{_esc(ticket or 'nothing fits')}</span></span>"
        body += f"<div style='{grid};padding:6px 0;border-top:1px solid {RULE}'><span style='display:flex;align-items:center;gap:9px;font-size:14.5px'>{_guest_icon(i, 34)}{_esc(message)}</span>{cells}</div>"
    foot = f"<div style='{grid};padding-top:9px;border-top:2px solid {INK};font-weight:700'><span>Served correctly</span>" + "".join(f"<span>{sum(r for _, r in _exam[k])} of {len(_exam[k])}</span>" for k in names) + "</div>"
    _card(head + body + foot, title, 780 if len(names) > 1 else 680)


def exam(waiter):
    """Eight customers. Right means: the right tool with the right details."""
    kind = "language" if hasattr(waiter, "invoke") else "rules"
    _exam[kind] = []
    orders = __main__.orders
    before = list(orders)
    for message, tool_name, details in EXAM:
        orders[:] = [("momo", 2)]
        if kind == "rules":
            action, given = waiter(message)
            calls = [(action.__name__, given)] if action else []
        else:
            messages = waiter.invoke({"messages": [{"role": "user", "content": message}]})["messages"]
            calls = [(c["name"], c["args"]) for m in messages if m.type == "ai" for c in m.tool_calls]
        same = lambda a, b: str(a).lower().strip() == str(b).lower().strip()
        right = bool(calls) and calls[0][0] == tool_name and all(same(calls[0][1].get(k), v) for k, v in details.items())
        _exam[kind].append((_call(*calls[0]) if calls else "", right))
        if kind == "language":
            clear_output(wait=True)
            _draw_exam("Eight customers come in")
    orders[:] = before
    if kind == "rules":
        _draw_exam("Eight customers come in")


def show_tools(tools):
    """Everything the model is told about the tools."""
    rows = ""
    for t in tools:
        inputs = ", ".join(f"{k}: {v.get('type', '?')}" for k, v in t.args.items())
        rows += (f"<div style='background:#fff;border-left:5px solid {INDIGO};border-radius:8px;padding:9px 14px;margin:8px 0'><div style='{CODE};font-size:14.5px'>{t.name}({_esc(inputs)})</div>"
                 f"<div style='color:{SOFT};font-size:14.5px'>{_esc(t.description)}</div></div>")
    _card(rows, "What the model knows about your tools")


# ------------------------------------------------------------------ part 3: the restaurant floor
PUDDLES = {6, 8, 13, 15, 22}
TABLE = 24
MOVE_NAMES = ["left", "down", "right", "up"]
_STEP = [(-1, 0), (0, 1), (1, 0), (0, -1)]
_SHADES = [(233, 226, 246), (207, 200, 245), (180, 169, 238), (148, 134, 224), (116, 99, 210), (90, 73, 198)]


def _floor(Q=None, states=(0,), s=66, numbers=False, robot=True, seconds=None):
    """The floor from above. Q colours the squares, states is the way of the robot."""
    uid = f"floor{next(_ids)}"
    out = [f"<svg id='{uid}' viewBox='-8 -8 {5 * s + 16} {5 * s + 16}' width='{5 * s + 16}' style='max-width:100%;height:auto;display:block;cursor:pointer'>",
           f"<rect x='-7' y='-7' width='{5 * s + 14}' height='{5 * s + 14}' rx='10' fill='#35486f'/>"]
    learned = Q is not None and bool(np.any(Q != 0))
    minus = lambda value, digits=1: f"{value:.{digits}f}".replace("-", "−")
    for n in range(25):
        x, y = n % 5 * s, n // 5 * s
        cx, cy = x + s / 2, y + s / 2
        fill, ink = ("#ecd8ba" if (n % 5 + n // 5) % 2 else "#f1e0c6"), INK
        known = Q is not None and n not in PUDDLES and n != TABLE and bool(np.any(Q[n] != 0))
        if known and Q[n].max() > 0:
            k = min(1, Q[n].max() / 20) * (len(_SHADES) - 1)
            a, b = _SHADES[int(k)], _SHADES[min(len(_SHADES) - 1, int(k) + 1)]
            fill = "rgb(" + ",".join(str(round(p + (q - p) * (k % 1))) for p, q in zip(a, b)) + ")"
            ink = "#fff" if Q[n].max() > 9 else INK
        elif known:
            fill = "#dccbb2"
        out.append(f"<rect x='{x}' y='{y}' width='{s + .5}' height='{s + .5}' fill='{fill}'/>")
        if n in PUDDLES:
            out.append(f"<ellipse cx='{cx}' cy='{cy}' rx='{s * .37}' ry='{s * .29}' fill='#5fb0e6'/><ellipse cx='{cx - s * .04}' cy='{cy - s * .04}' rx='{s * .21}' ry='{s * .14}' fill='#a5d6f4'/>")
        elif n == TABLE:
            out += [f"<circle cx='{cx + dx * s * .36}' cy='{cy + dy * s * .36}' r='{s * .1}' fill='#3a4f85'/>" for dx, dy in _STEP]
            out.append(f"<circle cx='{cx}' cy='{cy}' r='{s * .29}' fill='#fff' stroke='#c93a2b' stroke-width='{s * .045}'/>")
        elif known:
            dx, dy = _STEP[int(np.argmax(Q[n]))]
            angle = {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): 270}[(dx, dy)]
            lift = s * .13 if s > 50 else 0
            out.append(f"<path d='M-9 -2.6 H2 V-7.5 L11 0 L2 7.5 V2.6 H-9 Z' transform='translate({cx} {cy - lift}) rotate({angle}) scale({s / 52:.2f})' fill='{ink}'/>")
            if s > 50:
                out.append(f"<text x='{cx}' y='{cy + s * .34}' text-anchor='middle' font-size='14' font-weight='700' fill='{ink}' style=\"{FACE}\">{minus(Q[n].max())}</text>")
        if learned and len(states) > 1 and n in states:
            out.append(f"<rect x='{x + 3}' y='{y + 3}' width='{s - 6}' height='{s - 6}' rx='7' fill='none' stroke='#12a39a' stroke-width='4'/>")
        if numbers:
            out.append(f"<text x='{x + 7}' y='{y + 18}' font-size='14' font-weight='700' fill='{SOFT}' style=\"{FACE}\">{n}</text>")
    if robot:
        way = [(n % 5 * s + s * (.5 if n != TABLE else .08), n // 5 * s + s * .8) for n in states]
        x, y = way[-1]
        move = ""
        if len(way) > 1:
            out.append("" if learned else f"<polyline points='{' '.join(f'{a:.0f},{b - s * .28:.0f}' for a, b in way)}' fill='none' stroke='{TEAL}' stroke-width='4' stroke-opacity='.55' stroke-linejoin='round' stroke-linecap='round'/>")
            values = ";".join(f"{a:.1f} {b:.1f}" for a, b in way)
            move = f"<animateTransform attributeName='transform' type='translate' values='{values}' dur='{seconds or max(1.2, (len(way) - 1) * .38):.1f}s' begin='0s;{uid}.click' fill='freeze'/>"
        out.append(f"<g transform='translate({x:.1f} {y:.1f})'><g transform='scale({s / 92:.2f})'>{_waiter()}</g>{move}</g>")
    return "".join(out) + "</svg>"


def show_floor(numbers=True):
    """The empty restaurant. The numbers are the states."""
    side = (f"<div style='flex:1;min-width:210px;font-size:15px'><p style='margin:0 0 8px'><b>Square 0</b> is the kitchen. The robot starts here.</p><p style='margin:0 0 8px'><b>Square 24</b> is the table with the guest.</p>"
            f"<p style='margin:0 0 8px'><b>Blue</b> is a puddle. The robot slips and the try is over.</p><p style='margin:0;color:{SOFT}'>The robot does not see this picture. It only knows the number of its square.</p></div>")
    _card(f"<div style='display:flex;flex-wrap:wrap;gap:18px;align-items:center'>{_floor(numbers=numbers)}{side}</div>", "The restaurant floor")


def walk(Q, curiosity=0.0):
    """One try with your choose(). Returns the squares, the points and how it ended."""
    env = __main__.env
    state, _ = env.reset()
    states, points, over = [state], 0, False
    while not over:
        state, reward, ended, cut, _ = env.step(int(__main__.choose(Q, state, curiosity)))
        states.append(state)
        points, over = points + reward, ended or cut
    return states, points, "table" if state == TABLE else "puddle" if state in PUDDLES else "lost"


def watch(Q, curiosity=0.0, title="One try"):
    """Play one try and draw it. Click the picture to see it again."""
    states, points, end = walk(Q, curiosity)
    moves = len(states) - 1
    colour, text = {"table": (TEAL, f"Delivered after {moves} moves."), "puddle": (RED, f"Slipped in a puddle after {moves} moves."), "lost": (SOFT, f"Still walking after {moves} moves, so the try was stopped.")}[end]
    shown = states if len(states) < 60 else states[:60]
    side = (f"<div style='flex:1;min-width:190px'><div style='font-size:18px;font-weight:700;color:{colour}'>{text}</div><div style='font-size:40px;font-weight:800;line-height:1.25'>{f'{points:+.0f}'.replace('-', '−')} points</div>"
            f"<div style='color:{SOFT};font-size:14.5px'>" + ("The number on a square is the best guess the robot has there: how many points will follow." if np.any(Q != 0) else "It has no guesses yet, so all squares look the same to it.") + "<br>Click the picture to see the try again.</div></div>")
    _card(f"<div style='display:flex;flex-wrap:wrap;gap:18px;align-items:center'>{_floor(Q, shown)}{side}</div>", title, 720)


def show_learning(history, delivered):
    """Four photos of the guesses, and the deliveries over time."""
    tries = len(history)
    films = "".join(f"<div><div style='font-weight:700;font-size:14.5px;margin-bottom:5px'>after {n} {'try' if n == 1 else 'tries'}</div>{_floor(history[n - 1], s=29, robot=False)}</div>" for n in dict.fromkeys([min(1, tries), min(25, tries), min(35, tries), tries]))
    block = max(1, tries // 30)
    sums = [sum(delivered[i:i + block]) / len(delivered[i:i + block]) for i in range(0, tries, block)]
    w = 620 / len(sums)
    bars = "".join(f"<rect x='{40 + i * w + 1:.1f}' y='{118 - v * 96:.1f}' width='{w - 2:.1f}' height='{max(1.5, v * 96):.1f}' rx='2.5' fill='{TEAL}'><title>tries {i * block + 1} to {min(tries, (i + 1) * block)}: {v:.0%} delivered</title></rect>" for i, v in enumerate(sums))
    text = lambda x, y, words, anchor="end": f"<text x='{x}' y='{y}' text-anchor='{anchor}' font-size='12.5' fill='{SOFT}' style=\"{FACE}\">{words}</text>"
    chart = (f"<svg viewBox='0 0 664 142' style='width:100%;height:auto;display:block'><path d='M40 22 H660 M40 70 H660' stroke='{RULE}'/><path d='M40 118.5 H660' stroke='{SOFT}'/>{bars}"
             + text(34, 27, "all") + text(34, 74, "half") + text(34, 122, "none") + text(40, 137, "try 1", "start") + text(660, 137, f"try {tries}") + "</svg>")
    _card(f"<div style='display:flex;flex-wrap:wrap;gap:16px;justify-content:space-between'>{films}</div><div style='font-weight:700;margin:16px 0 4px'>How many tries ended at the table?</div>{chart}", "What the robot learned", 740)


# ------------------------------------------------------------------ checks
TASKS = {1: "The rules", 2: "The loop", 3: "The LangChain agent", 4: "Your own tool", 5: "Choose a move", 6: "Learn from a surprise"}
_done = {}


def _blanks(function):
    """How many ... are still in the code?"""
    try:
        source = inspect.getsource(function)
        return sum(t.type == tokenize.OP and t.string == "..." for t in tokenize.generate_tokens(io.StringIO(inspect.cleandoc(source)).readline))
    except Exception:
        return 0


OPEN = "Replace the three dots"


def _result(task, problem, praise):
    _done[task] = problem is None
    colour, word = (TEAL, "Done") if problem is None else (AMBER, "TODO") if problem.startswith(OPEN) else (RED, "Not yet")
    name = f"Task {task}" if isinstance(task, int) else task
    display(HTML(f"<div style=\"{FACE};max-width:680px;box-sizing:border-box;border-left:6px solid {colour};background:#f4f7fb;color:{INK};border-radius:8px;padding:10px 16px;margin:6px 0;font-size:15.5px\"><b style='color:{colour}'>{word}</b> &nbsp;<b>{name}</b>: {problem or praise}</div>"))


def _check(task, function, test, praise, more=0):
    """Count the open TODO lines (`more`: lines that are not dots in the function), then run the test."""
    blanks = _blanks(function)
    if blanks:
        blanks += more
        problem = f"{OPEN} <code>...</code> and run the cell again. {blanks} TODO {'line is' if blanks == 1 else 'lines are'} still open."
    else:
        try:
            problem = test()
        except Exception as error:
            problem = f"your code stopped with <code>{type(error).__name__}: {_esc(error)}</code>"
    _result(task, problem, praise)
    return problem is None


def finished(*tasks):
    """True when these tasks have passed. The next cell needs them."""
    missing = [t for t in tasks if not _done.get(t)]
    if missing:
        words = [f"<b>Task {t}</b>" for t in missing]
        _card("Finish " + (", ".join(words[:-1]) + " and " if words[1:] else "") + words[-1] + " first (look for <b>TODO</b>). Then run this cell again.")
    return not missing


def check_1(rule_waiter):
    def test():
        for line, message, name, details in (("lines 1 and 2", "Is there a table for 4?", "find_table", {"people": 4}), ("lines 3 and 4", "I want to order 3 tea", "order_food", {"dish": "tea", "quantity": 3}),
                                             ("the first rule", "Show me the MENU", "show_menu", {}), ("the last rule", "The bill, please", "get_bill", {})):
            got = rule_waiter(message)
            if not (isinstance(got, tuple) and len(got) == 2):
                return f"“{message}” gives <code>{_esc(got)}</code> as its result. A rule must return two things: the tool, a comma, and the details"
            if isinstance(got[0], str):
                return "write the name of the tool without brackets after it. The waiter chooses the tool, it does not run it yet"
            if got[0] is None or got[0].__name__ != name:
                return f"“{message}” should choose <code>{name}</code>, but your waiter chose <code>{getattr(got[0], '__name__', got[0])}</code>. Look at {line}"
            if got[1] != details:
                return f"“{message}” should have the details <code>{details}</code>, but you return <code>{_esc(got[1])}</code>. Look at {line}"
        strange = rule_waiter("Hello!")
        return None if strange[0] is None else f"“Hello!” should choose no tool, but it chose <code>{strange[0].__name__}</code>. Look at your two conditions"
    _check(1, rule_waiter, test, "your waiter knows four rules.")


def check_2(serve):
    def test():
        seen = []

        def pot(**details):
            seen.append(details)
            return "soup is ready"
        try:
            got = serve(lambda message: (pot, {"dish": "soup"}) if message == "soup" else (None, {}), "soup")
        except TypeError as error:
            if "unpack" in str(error):
                return "the waiter was not asked. Look at line 1: <code>waiter(message)</code>"
            if "positional" in str(error):
                return "the tool did not get its details. Write two stars: <code>action(**details)</code>"
            raise
        if not seen:
            return "the tool was never run. Look at line 2: <code>action(**details)</code>"
        if seen != [{"dish": "soup"}]:
            return "the tool did not get its details. Write two stars: <code>action(**details)</code>"
        return None if got == "soup is ready" else "the customer gets no answer. Line 2 must <code>return</code> what the tool says"
    _check(2, serve, test, "sense, decide, act. The customer gets an answer.")


def check_3(hire_waiter):
    """Check the agent and hand it back."""
    made, real = {}, __main__.create_agent

    def spy(*args, **kwargs):
        made.update(kwargs)
        return real(*args, **kwargs)

    def test():
        __main__.create_agent = spy
        try:
            made["agent"] = hire_waiter()
        finally:
            __main__.create_agent = real
        if made.get("model") is not __main__.model:
            return "line 1 needs the variable <code>model</code>"
        if made.get("tools") is not __main__.tools:
            return "line 2 needs the list <code>tools</code>"
        if not isinstance(made.get("system_prompt"), str) or len(made["system_prompt"]) < 20:
            return "line 3 needs the text <code>JOB</code>"
        return None if hasattr(made["agent"], "invoke") else "the function must <code>return</code> the agent"
    return made["agent"] if _check(3, hire_waiter, test, "you built a LangChain agent: a brain, its hands and a job.") else None


def check_4(today_special, tools):
    def test():
        text = (today_special.__doc__ or "").strip()
        if not text.strip("."):
            return "Replace the three dots in line 1. Tell the model what the tool does and when to use it."
        if len(text.split()) < 6:
            return f"“{_esc(text)}” is very short. Write two short sentences: what it does, and when to use it"
        answer = today_special()
        if not isinstance(answer, str) or len(answer.split()) < 3:
            return "line 2 must return a sentence for the customer, inside quotes"
        if "today_special" not in [getattr(t, "name", "") for t in tools]:
            return "the tool is not in the list yet. Line 3: <code>tools.append(tool(today_special))</code>"
        return None
    more = (not (today_special.__doc__ or "").strip().strip(".")) + ("today_special" not in [getattr(t, "name", "") for t in tools])
    _check(4, today_special, test, "the model can now use a tool that you invented.", more)


def check_5(choose):
    def test():
        Q = np.random.default_rng(3).normal(size=(25, 4))
        free = [choose(Q, 7, 1.0) for _ in range(200)]
        if any(not isinstance(a, (int, np.integer)) or a not in range(4) for a in free):
            return "with full curiosity it must return 0, 1, 2 or 3. Line 1: <code>random.randrange(4)</code>"
        if len(set(free)) < 4:
            return "with full curiosity all four moves must appear. Line 1: <code>random.randrange(4)</code>"
        for state in range(25):
            got = choose(Q, state, 0.0)
            if not isinstance(got, (int, np.integer)):
                return "line 2 returns the highest guess, but we need <b>which move</b> has it. Use <code>np.argmax(Q[state])</code>"
            if got != int(np.argmax(Q[state])):
                return "without curiosity it must take the move with the highest guess. Line 2: <code>np.argmax(Q[state])</code>"
        return None
    _check(5, choose, test, "mostly the best known move, sometimes a new one.")


def check_6(learn):
    def test():
        Q = np.zeros((25, 4))
        Q[11, 2], Q[12, 1] = 4, 10
        learn(Q, 11, 2, -1, 12)
        got = Q[11, 2]
        if got == 4:
            return "the guess did not change. Line 2 must store the new guess in <code>Q[state, action]</code>"
        if abs(got - 2) < 1e-9:
            return "the guess moved the wrong way, or the old guess is missing. Line 1: <code>got - guess</code>. Line 2: <code>guess + 0.5 * surprise</code>"
        if abs(got - 8) < 1e-9:
            return "it believes the whole surprise. Take only half of it: <code>0.5 * surprise</code>"
        return None if abs(got - 6) < 1e-9 else f"guess 4, and it got 8. The new guess should be 6, but yours is {got:.2f}"
    _check(6, learn, test, "guess 4, it got 8, so the new guess is 6.")


def check_bonus(deliver_food):
    def test():
        text = (deliver_food.__doc__ or "").strip()
        if not text.strip("."):
            return "Replace the three dots in line 1. Tell the model what the tool does and when to use it."
        answer = deliver_food()
        if not isinstance(answer, str):
            return "the tool must return a sentence"
        return None if "8" in answer else f"the robot needs 8 moves, but your tool says “{_esc(answer)}”. Count the moves: <code>len(states) - 1</code>"
    return _check("Bonus", deliver_food, test, "the language waiter can now send the learning waiter.", not (deliver_food.__doc__ or "").strip().strip("."))


def report(name=""):
    rows = "".join(f"<div style='display:flex;justify-content:space-between;padding:6px 0;border-top:1px solid {RULE}'><span>{f'Task {t}: ' + TASKS[t] if t in TASKS else 'Bonus: Two agents together'}</span><b style='color:{TEAL if _done.get(t) else SOFT}'>{'done' if _done.get(t) else 'open'}</b></div>" for t in [*TASKS, "Bonus"])
    _card(rows, f"Restaurant agents, report: {_esc(name)}", 520)
