# Tutorial 1: Intelligent agent design

[Open the notebook](../Tutorial_01_Intelligent_Agent_Design.ipynb) · about 30 minutes · homework before Lab 1

**In short:** a vacuum robot cleans two rooms, A and B. The notebook contains two finished agents. You run them, compare their traces, and explain their limits. You do not have to write code.

## Before you start

- **Software:** Jupyter, VS Code or Colab. No extra libraries. See [Setup](00_Setup_and_Working_Method.md).
- **Read in your notes:** PEAS, the properties of an environment, simple reflex agent, model-based agent.
- **Have ready:** paper and a pen for the drawing.

## What you do

Run all cells from top to bottom first. The last code cell must print `Checks passed`.

| Task | What it asks | How to approach it |
|---|---|---|
| Read the traces | Two lists of steps, one for each agent | Read each row as *percept → action*. Find the first row in which both agents perceive the same thing but act differently |
| **TODO 1** Classify the world | One word and one reason for six properties | Use only **this** model. Look at `perceive()`: what does it return, and what not? Look at `step()`: is there any chance in it? |
| **TODO 2** Find the limits | One limit for each agent, and what changes if dirt comes back | Ask of each agent: how does it know that the work is finished? Then ask if this knowledge can become wrong |
| **TODO 3** Include energy | A new performance measure | Write it as a formula with numbers, for example points for a clean room minus points for an action. Then go through the trace and find actions that are now a waste |
| **TODO 4** Draw the loop | Agent and environment with four labels | Two boxes and two arrows. Put *percept* and *action* on the arrows, *sensor* and *actuator* where the arrows touch the agent |
| **TODO 5** Rationality argument | Is the model-based agent rational for this measure? | Name the measure, say what the agent knew, say what else it could have done, then give your conclusion |

## Watch out

- The trace of the reflex agent ends after 6 steps because `max_steps=6` stops it. This is not the agent's own decision.
- *Rational* does not mean *knows everything*. Judge the agent by what it perceived.

## Hand in

- [ ] PEAS table and classification with reasons
- [ ] Both policies with traces and the test result
- [ ] Limits, new measure, drawing
- [ ] Rationality argument in a few sentences

**Next:** [Lab 1](Lab_01_Student_Guide.md)
