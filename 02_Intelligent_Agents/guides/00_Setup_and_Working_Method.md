# Setup and working method

Do the setup once, at home. Then every lab starts with a working computer.

## 1. Choose where to work

| | Google Colab | Your own computer |
|---|---|---|
| You need | a Google account and internet | Python 3.10 or newer, and about 3 GB of free memory |
| Best for | Lab 4 and the restaurant extension | Labs 1, 2, 3, 5, also without internet |
| Installation | nothing | once, see below |

If you are not sure, take Colab.

### Option A: Google Colab

1. Open [colab.research.google.com](https://colab.research.google.com).
2. Choose **File → Upload notebook** and select the `.ipynb` file of the lab.
3. Click the folder symbol on the left and upload the tools file of the lab, for example `ch2_lab1_tools.py` for Lab 1. Upload it again after every new session.
4. Run the first cell with **Shift + Enter**. Colab connects to a computer by itself. A normal (CPU) runtime is enough.

Colab forgets uploaded extra files and all variables when the session ends. Download your notebook at the end of every class: **File → Download → Download .ipynb**.

### Option B: your own computer

Open a terminal in the folder that contains the lab notebooks. Leave the `..._tools.py` files in this folder, because the notebooks import them. Create a virtual environment, so that the course libraries stay separate from the rest of your computer.

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ch2_lab1_requirements.txt -r ch2_lab4_requirements.txt
jupyter notebook
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r ch2_lab1_requirements.txt -r ch2_lab4_requirements.txt
jupyter notebook
```

This covers Tutorial 1, Labs 1 to 5 and the vacuum extension. Every notebook has its own file, such as `ch2_lab4_requirements.txt`, so you can also install one lab at a time. The restaurant extension belongs in Colab. The next time you need only the *activate* line and `jupyter notebook`.

**VS Code** works too. Install the extensions *Python* and *Jupyter*, open the notebook, click **Select Kernel** at the top right and choose the `.venv` you created.

### Is it ready?

Open Lab 1 and run the cell **Setup**. You are ready when it prints:

```text
Ready. The campus, the simulation and the checks are loaded.
```

## 2. How a notebook works

| You see | What you do |
|---|---|
| `# TODO line 1: ...` | Replace the three dots `...` **below** this line with your code |
| `# given` | Leave the line as it is |
| **TODO, write** | Double-click the text cell, type your answer, press Shift + Enter |
| **Done** (or **PASS**) | Correct, go on |
| **Not yet** | Read which line it names, change it, run the cell again |
| **TODO** | There are still three dots in the cell |

Run the cells **from top to bottom**. If you read the word `Ellipsis`, three dots are still open somewhere.

## 3. How to approach every task

1. **Observe.** What does the robot perceive at this moment?
2. **Predict.** Write what will happen and why, *before* you run the cell.
3. **Experiment.** Change **one** thing. Write down the numbers.
4. **Explain.** What did the robot *know* when it decided?

For a code line, say it in words first ("if this direction is open, go there"). Then look at the column *Pieces you need* and put the pieces together.

**Stuck for three minutes?** Open the **Hint**. Still stuck? Open the **Solution**, read the reason, close it, and type the line yourself. You must be able to explain every line.

### What brings marks

| Weak answer | Strong answer |
|---|---|
| "It worked better." | Gives numbers: steps, points, trips |
| "The robot got stuck." | Says what the robot perceived and why its rule chose the same action again |
| "It is not perfect." | Names one condition in which the robot fails |

A wrong prediction with a good reason is a good answer. Do not correct your predictions after the run.

## 4. If something goes wrong

| Problem | Solution |
|---|---|
| `NameError: name 'simulator' is not defined` (or `Campus`, `check_1`, ...) | The setup cell did not run, or the kernel restarted. Run the setup cell, then your own code cells again |
| `Put the file ch2_lab1_tools.py into the same folder` | Copy or upload the tools file of this lab, then run the setup cell again |
| The simulation does not appear | Run the setup cell, then the cell `simulator(...)` again. In VS Code, mark the notebook as trusted |
| A cell runs for ever | Press **Interrupt** (the square) at once. Correct the line, run the setup cell again |
| `ModuleNotFoundError` | The library is missing in *this* kernel. Run `%pip install name` in a cell, then restart the kernel |
| Ubuntu or Debian: `ensurepip is not available` | `sudo apt install python3-venv`, then create the environment again |
| PowerShell does not allow `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| The computer gets slow | Close other programs, or use Colab |

## 5. Before you hand in

- [ ] Choose **Restart and run all** once. All your own cells still work, and all outputs are visible.
- [ ] Every table and every **TODO, write** has an answer.
- [ ] The checkpoint result is written down. It disappears when you run everything again, so write it into the text cell first. The same is true for the saved runs of Simulation 4.
- [ ] You wrote down who or what helped you, also an AI tool.
- [ ] You saved the file after the last run.

For your laboratory notebook, write about one page for each lab while you still remember it: *What did I expect? What happened? What changed my mind?*
