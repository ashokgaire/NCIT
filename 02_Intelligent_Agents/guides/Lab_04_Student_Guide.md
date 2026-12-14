# Lab 4: Build and train a learning agent

[Open the notebook](../Lab_04_Train_a_Learning_Agent.ipynb) · 75 minutes · 25 marks · Google Colab

**In short:** the robot gets no rules, no memory and no map. It tries moves, gets points, and improves its guesses. You write this learning in six lines (Q-learning), change its settings, and prove with a graph and a test that it has learned.

**Key question:** What happens when a robot stops exploring?

## Before you start

- **Two files:** the notebook and `ch2_lab4_tools.py`, in the same folder. In Colab, upload both.
- **On your own computer:** install the packages once with `python -m pip install -r ch2_lab4_requirements.txt`.
- **Software:** Google Colab is the easiest way. You need internet and a Google account.
- **Libraries:** `gymnasium`, `matplotlib`, `numpy`. The first code cell installs them.
- **Without Colab:** install them at home, because the class network may be slow:

  ```bash
  python -m pip install -r ch2_lab4_requirements.txt
  ```

- **Two start cells:** first the installation, then the setup. The setup must print `Ready.` More in [Setup](00_Setup_and_Working_Method.md).
- **Read in your notes:** the four components of a learning agent.
- **Python you need:** call your own function with several arguments, and read `Q[state, action]` from a table.

**Words you will meet**

| Word | Meaning |
|---|---|
| state | the number of the square on which the robot stands |
| `Q[state, action]` | a guess: how many points will follow if I do this action here? |
| `alpha` | learning rate: how much of a surprise the robot believes |
| curiosity | exploration rate: how often it tries a random move |
| 0.95 (gamma) | discount: points that come later count a little less |
| episode | one practice run, from the start to the goal or to 100 steps |

## What you do

### Part 1: The learning agent (5–17 min)

| Task | How to approach it |
|---|---|
| **TODO 1** Four components | Watch one episode at the speed *Slow*. Each time a component lights up, ask: does it choose, judge, correct, or suggest something new? Fill in the second column now, and the third after Part 2 |

### Part 2: Build it (17–37 min)

| Task | What it asks | How to approach it |
|---|---|---|
| The world | Run three moves | Compare each reward with the points: −1 for a step, −5 more for a bump |
| **Task 1** `choose` | 2 lines: a random move, or the best known move | For line 2 you need the **position** of the highest number, not the number itself, and only in the row of **this** square |
| **Task 2** `learn` | 2 lines: the surprise, and the new guess | Do the example on paper first (guess 4, new guess 6.25). If the result was better than expected, the surprise must be positive. The old guess is corrected, not thrown away |
| **Task 3** `train` | 2 lines: call your two functions | Copy the order of the names from the first line of each function. `learn` changes `Q` itself, so you do not need to store a result |

### Part 3: Experiment (37–57 min)

| Task | What it asks | How to approach it |
|---|---|---|
| **TODO 2** At least three settings | Prediction, result, reason | Write the prediction, then change the name **and** the values in `experiment(...)`. Think in extremes: what does a robot do that never tries anything new? And one that nearly always does? |
| **TODO 3** Goal 50 or 200 | Did the robot get better? | Points are a scale that *you* changed. Look for a column that does not depend on this scale |

### Part 4: Evaluate (57–69 min)

| Task | What it asks | How to approach it |
|---|---|---|
| **Task 4** Graphs | 2 lines: points and steps | The notebook gives you `smooth(...)`. The curves stay a little rough, because the robot is still curious |
| **TODO 4** Before and after | Three or four sentences | Use one number from the graphs and one from the test. Describe the behaviour, not only the score |
| **TODO 5** and **6** The door | Predict, run, explain | Ask for each robot: *how* could it ever notice the door? Nobody tells it. Predict before you run |

### Finish (69–75 min)

| Task | How to approach it |
|---|---|
| **TODO 7** Another learning agent | It must not use rewards. Ask who or what tells it that it was wrong: that is the critic |
| **TODO 8** Third column of TODO 1 | Copy the exact line of your code for each component |
| Checkpoint and **TODO 9** | Four questions without looking back, then your reflection |

## If you are stuck

| What happens | Ask yourself |
|---|---|
| The check of Task 1 names line 2 | Do you search the whole table, or only the row of this square? Do you return an action or points? |
| The new guess is 1.75 | In which order do you subtract? |
| The new guess is 2.25 | Where is the old guess? |
| `'int' object is not subscriptable` | Are the arguments of `choose` in the right order? |
| `UnknownCampus` or `np` is not defined | Run the installation cell and the setup cell again, then your own functions |

## Hand in

| Part | Marks |
|---|---:|
| Four components, in the simulation and in the code (TODO 1 and 8) | 4 |
| Working learning agent (Tasks 1 to 3) | 8 |
| Three experiments (TODO 2 and 3) | 6 |
| Graphs, test and explanation (Task 4, TODO 4) | 4 |
| The door and the other learning agent (TODO 5 to 7) | 3 |

**Finished early?** What is the smallest number of practice runs after which 10 of 10 robots arrive?

**Next:** [Lab 5](Lab_05_Student_Guide.md). Form your group of three or four now.
