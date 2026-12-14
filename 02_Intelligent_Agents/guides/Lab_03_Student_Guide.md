# Lab 3: Compare five agent architectures

[Open the notebook](../Lab_03_Five_Agent_Architectures.ipynb) · 75 minutes · 25 marks

**In short:** five robots with five different minds drive on the same campus and are judged by the same points. You predict who fails, run six experiments, and write the one line of code that makes each robot different.

**Key question:** *When* is each architecture the best? "Which one is the best?" is the wrong question.

## Before you start

- **Two files:** the notebook and `ch2_lab3_tools.py`, in the same folder. In Colab, upload both.
- **On your own computer:** install the packages once with `python -m pip install -r ch2_lab3_requirements.txt`.
- **Software:** Jupyter, VS Code or Colab. No extra libraries. See [Setup](00_Setup_and_Working_Method.md).
- **Finish first:** Lab 1, because the reflex rule comes back here.
- **Read in your notes:** the five types of agents.
- **Python you need:** first element of a list, a dictionary, a class with `self`, `lambda` with `max` (as in Lab 2).
- **Learn the points:** +50 goal, +15 coin, −1 step, −5 bump, −4 hazard, and −20 more for a fall on slippery ground.

| Robot | Ask this about its decision |
|---|---|
| **R** Simple reflex | What is in the percept now? |
| **M** Model-based | Where was I already? |
| **G** Goal-based | Which plan leads to the goal? |
| **U** Utility-based | What does each plan earn, and what does it cost? |
| **L** Learning | What paid off before? |

## What you do

### Part 1: Predict (0–10 min)

| Task | How to approach it |
|---|---|
| **TODO 1** Five predictions | Use the table above. Write a *because* in every row. The marks are for reasons, and only if you write them before the runs |

### Part 2: Six experiments (10–45 min)

**TODO 2.** Plan about six minutes for each experiment. Observe the campus, click your prediction, follow the steps, then write your own sentence.

| Experiment | What you change | Look at |
|---|---|---|
| **A** The U-shaped trap | nothing | the percept of the robot that does not get out |
| **B** A coin away from the route | nothing | the ways of G and U |
| **C** Every step costs more | action cost 1 → 3 | the number of coins of U |
| **D** A dangerous shortcut | slip probability 20% | the **average of 20 trials**, not one run |
| **E** Only the next squares | no map, only local sensors | who was good in A and is worse now |
| **F** Practice | 100 practice runs | the score of L before and after |

In the column *Why*, write what the robot **knew**. Example of the form: "G did not know ..., so it planned ..., and then ...".

**TODO 3.** Press **Save this run** after every run, and **Copy for my notebook** after every two experiments. Your saved runs disappear if you run `simulator(4)` again or reload the page.

### Part 3: Five lines of code (45–62 min)

| Task | The line must | How to approach it |
|---|---|---|
| **Task 1** Reflex | go to the first coin next to it | `percept.coins` is a list, and the robot needs one element |
| **Task 2** Memory | make known squares expensive | A low number is good here. So a visit must *add* something |
| **Task 3** Goal | do only the first step of the plan | Ask why not the whole plan: what may the next percept show? |
| **Task 4** Utility | compare plans by earnings and cost | Use **both** `plan.value` and `plan.cost`. The check can say Done when the cost is missing, so test with `race_all(robots, "coins", cost=3)` and compare with experiment C |
| **Task 5** Learning | take the direction with the highest guess | The same pattern as `best_route` in Lab 2 |
| **TODO 4** and **5** Your race | find a campus where M beats G | Think back to the experiments: what did G need to be good? Take that away. Change one setting at a time and explain the numbers |

### Part 4: Look inside one decision (62–70 min)

| Task | How to approach it |
|---|---|
| **TODO 6** Inspector | In **Free play**, press **Step** until two agents on the same square choose differently. That is the best moment to compare |
| **TODO 7** One challenge | Read the problem, then name the weakness of the agent that must lose. Build the smallest campus that shows this weakness. Press *Run all five* before *Check my campus* |

### Finish (70–75 min)

| Task | How to approach it |
|---|---|
| **TODO 8** Five sentences | Each one names a **condition**, such as "the map is missing" or "mistakes are expensive" |
| **TODO 9** "U is always the best" | Answer with one of your own rows of numbers |
| Checkpoint and **TODO 10** | Take your most wrong prediction. It teaches you most |

**Short of time?** Do A, B, E and F in class, and C and D at home.

## If you are stuck

| What happens | Ask yourself |
|---|---|
| The check wants only the first direction | Did you return the whole list? |
| `TypeError` with `list` in it | The campus wants one direction. Did you return the whole plan? |
| The robot collects fewer points than U in Simulation 4 | Which of the two do you subtract from the other? |
| The race says that a TODO is open | Run the cell of this robot again, then the race |

## Hand in

| Part | Marks |
|---|---:|
| Predictions with reasons (TODO 1) | 3 |
| Six experiments, results and explanations (TODO 2 and 3) | 9 |
| Five lines and the race (Tasks 1 to 5, TODO 4 and 5) | 6 |
| Two decisions, step by step (TODO 6) | 3 |
| Challenge and conclusion (TODO 7 to 9) | 4 |

**Finished early?** Find settings in which the simple reflex robot gets as many points as M, G and U.

**Next:** [Lab 4](Lab_04_Student_Guide.md)
