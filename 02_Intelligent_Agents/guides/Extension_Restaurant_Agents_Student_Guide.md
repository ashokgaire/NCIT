# Extension: One restaurant, three waiters

[Open the notebook](../extensions/Extension_Restaurant_Agents_Colab.ipynb) · 90 minutes · Google Colab · best after Lab 4

**In short:** you build three agents for a restaurant in Kathmandu. One follows your rules, one uses a small language model with tools, and one learns from points. Then you compare when each of them fails.

## Before you start

- **Use Google Colab.** A normal (CPU) runtime is enough. The notebook downloads a language model of about 700 MB, so it needs good internet. Nothing is stored on your own computer.
- **A second file:** [`restaurant_tools.py`](../extensions/restaurant_tools.py) must be in the **same folder** as the notebook. In Colab, open the folder symbol on the left and upload it there. Upload it again after every new session.
- **Libraries:** `langchain`, `gymnasium`, `transformers`, `torch`. Setup cell 1 installs them. You need no account for the model and no key.
- **Order:** run setup cell 1, then setup cell 2. Red text about *dependency conflicts* is not a problem. The model downloads in the background while you work on Part 1.
- **Read in your notes:** simple reflex agent, learning agent.

## What you do

### Part 1: The rule waiter (8–25 min)

| Task | What it asks | How to approach it |
|---|---|---|
| **Task 1** Rules | 4 lines: for each word, choose a tool and its details | Use the finished rule for *menu* as your example. Write the tool **without** brackets, because the waiter only names it. The names in the dictionary must match the names in the `def` line of the tool |
| **Task 2** `serve` | 2 lines: ask the waiter, then run the tool | First decide, then act. `**details` unpacks the dictionary |
| The test | Eight customers | Predict how many are served. Then read the sentences that failed: which word was missing? |

### Part 2: The language waiter (25–55 min)

| Task | What it asks | How to approach it |
|---|---|---|
| The model alone | Ask it for food | Check two things: is the answer true, and did the kitchen get an order? |
| **Task 3** Build the agent | 3 names: brain, hands, job | All three exist already. Write them without quotes |
| A difficult customer | Ask for pizza | Compare what the **tool** says with what the **waiter** says |
| **Task 4** Invent a tool | 3 lines: docstring, answer, add it to the list | The model reads only the name, the inputs and the docstring. Say what the tool does **and when** to use it |

The test of the language waiter takes one to three minutes. Your results can differ from your neighbour's, because a language model does not always write the same text.

### Part 3: The learning waiter (55–83 min)

| Task | What it asks | How to approach it |
|---|---|---|
| **Task 5** `choose` | 2 lines | The same idea as in Lab 4, Task 1 |
| **Task 6** `learn` | 2 lines | Use the numbers of the picture: guess 4, got 8, new guess 6 |
| Read the training | Where does the colour start, where does it grow? | Begin at the table and go back, one square at a time |
| Repair the points | The robot does something strange when a step costs 6 | Add up the points of **both** plans before you change a number |

### Finish (83–90 min)

Answer the three questions in one or two sentences each. For the discount, ask what happens if the model ignores your instruction.

**Bonus:** one agent becomes a tool of the other.

## If you are stuck

| What happens | Do this |
|---|---|
| `Put the file restaurant_tools.py into the same folder` | Upload or copy the file, then run setup cell 2 again |
| The model does not load | Check the internet connection and run the cell with `load_model()` again |
| The order rule works, but the tool stops with a `TypeError` | Compare your dictionary names with the inputs of `order_food` |
| The waiter ignores your new tool | Make the docstring clearer, then run the cell that hires the waiter again |
| Colab lost the connection | Upload `restaurant_tools.py` again, run both setup cells and then your own cells again, from the top |

## Hand in

- [ ] Tasks 1 to 6 show **Done**, and the report cell has your name
- [ ] Your predictions are written down
- [ ] The three questions are answered
