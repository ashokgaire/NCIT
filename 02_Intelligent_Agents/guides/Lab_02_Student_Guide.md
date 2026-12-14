# Lab 2: Rationality, performance measures and PEAS

[Open the notebook](../Lab_02_Rationality_and_PEAS.ipynb) · 45 minutes · 15 marks

**In short:** before anybody can say that a robot is good, somebody must say what *good* means. You describe the delivery job with PEAS, write a performance measure in two lines, and watch the robot choose another route when the weights change.

**Key question:** Is the fastest agent necessarily the most rational agent?

## Before you start

- **Two files:** the notebook and `ch2_lab2_tools.py`, in the same folder. In Colab, upload both.
- **On your own computer:** install the packages once with `python -m pip install -r ch2_lab2_requirements.txt`.
- **Software:** Jupyter, VS Code or Colab. No extra libraries. See [Setup](00_Setup_and_Working_Method.md).
- **Read in your notes:** PEAS, rationality, expected value, the seven properties of a task environment.
- **Python you need:** read a value from a dictionary, for example `weights["time"]`, and multiply.

## What you do

### Part 1: PEAS (3–13 min)

| Task | What it asks | How to approach it |
|---|---|---|
| **Task 1** PEAS card | At least three short texts for each of the four letters | Go through the scenario sentence by sentence and sort every fact: is it a *result*, a *thing in the world*, a *tool to act* or a *tool to notice*? |

For **Performance**, describe the result in the world ("parcel at the right door"), not the behaviour ("drives fast"). One fact can lead to two entries: a low battery is a question of performance, and the robot also needs a sensor for it.

### Part 2: The performance measure (13–30 min)

| Task | What it asks | How to approach it |
|---|---|---|
| **TODO 1** Three missions | Predict route A, B or C, then check in Simulation 2 | For each mission ask: what is the worst thing that can happen? Read the limits carefully, for example *within 20 minutes* |
| **TODO 2** A bad trip | Why can a rational choice go badly? | Press **Send the robot** until a trip fails. Separate two questions: what did the robot know *before*, and what happened *after*? |
| **Task 2** Your measure | 2 lines: the weighted total, and the comparison | Calculate the example on paper first: time 10, safety 3, weights 1 and 2 give 16. For line 2, remember that `route` is only the *name*. Where are its scores? |
| **TODO 3** Find weights | One set of weights for each route to win | Start with all weights at 1 and change **one** number. Look at the score table: in which criterion is this route stronger than the others? |
| **TODO 4** Your proposal | One set of weights for normal parcels | Choose, give a reason, and name a person who would disagree |

### Part 3: The environment (30–41 min)

| Task | What it asks | How to approach it |
|---|---|---|
| **TODO 5** Simulation 3 | Chess, then one environment of your choice, then a twist | For *Fog of war*, ask: did the world change, or only the information about it? |
| **TODO 6** Your robot | One word and one reason for seven properties | Use the scenario of Part 1 as evidence: pedestrians, weather, battery. For two properties both words are possible, so write a good reason |

### Finish (41–45 min)

| Task | How to approach it |
|---|---|
| **TODO 7** Key question | Use numbers from **your own** experiment with the weights |
| **TODO 8** A trap | Think like a lazy robot that is paid for trips per hour. What would you do? Then change the measure so that this no longer pays |
| Checkpoint and **TODO 9** | Four questions without looking back, then your reflection |

## If you are stuck

| What happens | Ask yourself |
|---|---|
| The total is 13 and not 16 | Did your weight go into the calculation? |
| The check names line 2, but line 2 looks right | Check the sign in line 1. The sample numbers can hide that mistake |
| `TypeError: string indices ...` | Did you pass the name of the route, or its scores? |
| The PEAS check says *Think again* | Can this thing *notice* something, *change* something, or is it simply *there*? |

## Hand in

| Part | Marks |
|---|---:|
| PEAS of the delivery robot (Task 1) | 4 |
| Predictions and reasons for the missions (TODO 1 and 2) | 2 |
| The measure and three experiments (Task 2, TODO 3 and 4) | 4 |
| Classification with reasons (TODO 5 and 6) | 3 |
| Key question and the trap (TODO 7 and 8) | 2 |

**Finished early?** Set all weights to 1 and raise only one of them to 2. For which criteria does another route win?

**Next:** [Lab 3](Lab_03_Student_Guide.md)
