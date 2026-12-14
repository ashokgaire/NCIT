# Lab 1: Explore and build an intelligent agent

[Open the notebook](../Lab_01_Explore_and_Build_an_Agent.ipynb) · 45 minutes · 10 marks

**In short:** a delivery robot knows the address of its goal but not the way. You write the loop *sense, decide, act* and one simple rule. Then you build a campus on which your robot fails, and you explain why.

**Key question:** Can an agent be intelligent if it cannot observe the entire environment?

## Before you start

- **Two files:** the notebook and `ch2_lab1_tools.py`, in the same folder. In Colab, upload both.
- **On your own computer:** install the packages once with `python -m pip install -r ch2_lab1_requirements.txt`.
- **Software:** Jupyter, VS Code or Colab. No extra libraries. See [Setup](00_Setup_and_Working_Method.md).
- **At home:** run the setup cell once. It must print `Ready.` This saves five minutes in class.
- **Read in your notes:** agent, environment, percept, sensor, action, actuator.
- **Python you need:** call a function, `if`, `in`, `return`.

## What you do

### Part 1: Watch an agent (5–19 min)

| Task | What it asks | How to approach it |
|---|---|---|
| **TODO 1** Observation table | Five questions about the robot in Simulation 1 | Press **Step** ten times and read the percept panel each time. For the fourth row, compare what *you* see with what stands in the percept |
| **TODO 2** Four situations | A prediction, a result and a reason for each | Fill in **all four** predictions first. Then set up one situation at a time. Write numbers, such as the number of actions, in *What happened* |

### Part 2: Build the loop (19–32 min)

| Task | What it asks | How to approach it |
|---|---|---|
| Look at the percept | Run the cell and read `place`, `goal`, `free`, `bump` | Find the robot in the picture and check each value. Places are (column, row), counted from the **top left** |
| **Task 1** The loop | 3 lines: sense, decide, act | Line 1 *asks* the campus, line 2 *asks* the robot, line 3 *tells* the campus. The result of each line is needed in the next one |
| **Task 2** The reflex robot | 2 lines: is this direction open? Then go | Say the rule aloud: "take the first direction on the wish list that is open." Line 1 is about **one** direction, not about all of them |
| Watch it | Your robot drives | Compare `trip.trace(6)` with the picture, step by step |

### Part 3: Change the campus (32–39 min)

| Task | What it asks | How to approach it |
|---|---|---|
| **TODO 3** Defeat your robot | Walls that stop it, although a way exists | Draw on paper first. Where must the robot walk *away* from the goal to get out? Keep every row 10 signs long. Then remove walls one by one |
| **TODO 4** Explain | What did it perceive, and why did it repeat the action? | Connect three things: the percept, the rule, the action. What is the same each time? |

### Finish (39–45 min)

| Task | How to approach it |
|---|---|
| **TODO 5** Your diagram | Five short texts about **your delivery robot**, not about the vacuum robot of Part 1 |
| **TODO 6** Explanation | Three or four sentences that follow the arrows once around |
| **TODO 7** Key question | First yes or no, then a reason, then an example from everyday life |
| Checkpoint and **TODO 8** | Try the four questions without looking back, then two honest sentences |

## If you are stuck

| What happens | Ask yourself |
|---|---|
| The robot did not get a percept | Did you write the brackets `( )`? Without them the function is named but not called |
| `... is not an action` | Did you only name the robot, or did you also give it the percept? |
| The robot does not go east | Is `direction` in quotes? In quotes it is a word, without quotes it is the variable |
| The robot drives into a wall | Did you ask about *this* direction, or only whether the list has something in it? |

## Hand in

| Part | Marks |
|---|---:|
| Observation table (TODO 1) | 2 |
| Predictions, results and reasons (TODO 2) | 3 |
| Loop and reflex robot (Tasks 1 and 2) | 2 |
| A campus that defeats the robot, with the reason (TODO 3 and 4) | 1 |
| Diagram, explanation, key question (TODO 5 to 7) | 2 |

**Finished early?** Build a campus on which the robot arrives but takes a longer way than necessary. How many extra steps can you get?

**Next:** [Lab 2](Lab_02_Student_Guide.md)
