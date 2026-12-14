# Extension: Three vacuum agents in 90 minutes

[Open the notebook](../extensions/Extension_Vacuum_Agents_90_Minutes.ipynb) · 90 minutes · extra practice

**In short:** a robot vacuum stands in a small flat and has no mind. You write one in five tasks of two or three lines: the loop, a reflex agent, an agent with memory, a measure, and a choice under uncertainty.

**Good for you if** you want more Python practice, or if Labs 1 to 3 went too fast.

## Before you start

- **Software:** Python 3.9 or newer with Jupyter, VS Code or Colab. No extra libraries. See [Setup](00_Setup_and_Working_Method.md).
- **A second file:** [`vacuum_tools.py`](../extensions/vacuum_tools.py) must be in the **same folder** as the notebook. In Colab, open the folder symbol on the left and upload it there. Upload it again after every new session.
- The first cell must print `Ready. The flat, the pictures and the checks are loaded.`

## What you do

| Minute | Task | What it asks | How to approach it |
|---|---|---|---|
| 0–10 | Start | Meet the flat and the percept | Compare the picture with the three lines of the percept. What do you see that the robot does not? |
| 10–25 | **Task 1** The loop | 3 lines: sense, decide, act | The same idea as in Lab 1. The agent is a function: percept in, action out |
| 25–40 | **Task 2** Reflex agent | 3 lines | Say the rule first: "if the square is dirty, then ..., otherwise ...". Actions are text and need quotes |
| 40–58 | **Task 3** Memory | 3 lines | Write lines 1 and 3 first. Line 2 is the hard one. Read it aloud: "keep `d`, if the next place is **not** in my memory" |
| 58–72 | **Task 4** Measure | 3 lines, then compare the agents | Calculate on paper first: 5 cleaned squares in 20 steps. Predict the winner before you run the comparison |
| 72–85 | **Task 5** Uncertain results | 2 lines: expected score, and the comparison | Repeat the calculation for route A by hand. Line 1 is one term of this sum |
| 85–90 | Finish | Match your code with the words of the chapter, 3 questions | Copy the name of the variable or function for each word |
| extra | **Bonus** New dust | 1 line | The memory no longer fits the world. What must the robot forget, and what must it keep? |

The check prints **PASS**, **NOT YET** or **TODO**.

## If you are stuck

| What happens | Do this |
|---|---|
| `Put the file vacuum_tools.py into the same folder` | Copy or upload the file, then run the first cell again |
| `Run the cell of Task 1 first` | The later cells use your loop. Finish Task 1, or run its cell again |
| The memory agent stops too early or never stops | Check line 2: `not in`, and the *next* place, not the current one |

## Hand in

- [ ] All five tasks show **PASS**
- [ ] The word table and the three questions are answered
- [ ] The report cell shows your name
