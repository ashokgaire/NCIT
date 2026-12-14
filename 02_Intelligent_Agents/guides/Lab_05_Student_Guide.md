# Lab 5: Evaluate an agent and solve a challenge

[Open the notebook](../Lab_05_Agent_Evaluation_and_Challenge.ipynb) · 45 minutes · 15 marks · groups of three or four

**In short:** five robots work, but each one fails at its job. Your group takes **one**, finds out why it fails, repairs it with one or two lines, proves it with numbers, and says honestly where it still fails.

**Key question:** Your robot passes all tests. What do you test next?

## Before you start

- **Two files:** the notebook and `ch2_lab5_tools.py`, in the same folder. In Colab, upload both.
- **On your own computer:** install the packages once with `python -m pip install -r ch2_lab5_requirements.txt`.
- **Software:** Jupyter, VS Code or Colab. No extra libraries. See [Setup](00_Setup_and_Working_Method.md).
- **Finish first:** Labs 1 to 3. For challenge 5 also Lab 4.
- **One notebook for each group.** Decide who uploads and downloads it.
- **Share the work:**

| Role | Job |
|---|---|
| Driver | types and runs the cells |
| Tester | writes one line for every version: what changed, which result |
| Analyst | asks *why*, looks at the rows with NEW |
| Speaker | fills in the poster and presents |

In a group of three, the tester is also the analyst.

## Choose your challenge

| | Challenge | Level | What you repair | How to approach it | Look again at |
|---|---|---|---|---|---|
| 1 | Unknown maze | easy | the list of architectures | Ask what each robot keeps between two percepts. Compare arrivals **and** steps | Lab 3, experiment E |
| 2 | Speed against safety | medium | the measure, then the value of `danger` | First choose the customer. Then decide what a step and a fall cost this customer. Only then test three or more values of `danger` | Lab 2, Task 2 |
| 3 | The robot that loops | medium | the points of a square | The robot takes the **lowest** number. What should a visit do to this number? Try several weights | Lab 3, Task 2 |
| 4 | Incomplete information | harder | what happens after a bump | Which square did the robot want to reach, and where is it stored? Who must be told about it? | Lab 1, hidden obstacle |
| 5 | Improve through learning | medium | `alpha` and `curiosity` | Change one setting at a time. Use your results from the experiments in Lab 4 | Lab 4, Part 3 |

## What you do

| Minute | Task | How to approach it |
|---|---|---|
| 5–12 | **TODO 1** Observe and decide | Run the cell of your challenge **unchanged** and watch the failed trip. Write the performance measure **before** you change code. "It works" is no measure. "At least 18 of 20 mazes" is one |
| 12–27 | **TODO 2** Repair | Change one thing, test, write one line in the table. Version 0 is the robot without any change. A version that made it worse also belongs in the table |
| 27–33 | **TODO 3** Limits | Read the rows with **NEW**. The robot is the same, so what changed in the world? Finish this sentence: "Our robot believes that ..., and this is no longer true" |
| 27–33 | If you have time | Use `our_campus` to build a campus on which your robot fails. `G` goal, `S` start, `#` wall, `?` glass, `~` water |
| 33–43 | Poster and **TODO 4** | Two minutes: the failed trip, the repaired robot, two numbers, one limitation. Practise it once with a clock |
| 33–43 | **TODO 5** Listen | Note the architecture of the other groups and one thing you would do in another way |
| 43–45 | Checkpoint and **TODO 6** | Look back at all five labs, not only at this one |

**A group with an honest weakness gets more marks than a group without any.**

## If you are stuck

| What happens | Do this |
|---|---|
| The result does not change | Did you run the cell again after the change? Is the new code at the right indentation? |
| Nobody knows why it fails | Click the picture of the failed trip and say aloud, step by step, what the robot perceives |
| Two changes at the same time | Go back to the last version and make only one of them |
| The poster stays empty | All six texts need quotes, also the names |

## Hand in

One notebook for each group, with all names on the poster.

| Part | Marks |
|---|---:|
| Problem and choice of the architecture, with a reason (TODO 1) | 3 |
| Performance measure, written before the test (TODO 1) | 2 |
| Repair: versions, tests, result (TODO 2) | 4 |
| New conditions and limitation (TODO 3) | 3 |
| Poster and presentation (TODO 4 and 5) | 3 |

Hand in the notebooks of all five labs together. The reflections count for another 10 marks.
