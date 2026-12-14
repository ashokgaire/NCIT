# Extension: A simple agent for notebook files

[Open the notebook](../extensions/Extension_Notebook_File_Agent.ipynb) · work at your own speed

**In short:** a small rule-based agent creates, inspects and annotates Jupyter notebook files in one folder. You add two actions, `list` and `rename`, and keep the agent safe: it must never overwrite a file.

**Good for you if** you like useful tools more than robots.

## Before you start

- **Software:** Jupyter, VS Code or Colab. See [Setup](00_Setup_and_Working_Method.md).
- **A second file:** [`notebook_file_agent_tools.py`](../extensions/notebook_file_agent_tools.py) holds the tests and must be in the **same folder** as the notebook. In Colab, open the folder symbol on the left and upload it there.
- **Library:** `nbformat`. It usually comes with Jupyter. If it is missing:

  ```bash
  python -m pip install -r notebook_file_agent_requirements.txt
  ```

- **Python you need:** classes, `return`, dictionaries. `class StudyAgent(NotebookFileAgent)` means that the new agent can do everything the old one can.
- The agent creates a folder `notebook_agent_workspace` next to your notebook. It works only in this folder.

## What you do

Run sections 1 to 4 first and read the class. Find three places: where it **observes**, where it **chooses** an action (`run`), and where it **refuses** something.

| Task | What it asks | How to approach it |
|---|---|---|
| **TODO 1** `list` | 1 line: count the notebooks | `observe()` already returns a list. You need only its length |
| **TODO 2** `rename` | 2 lines: ask for the new path, then rename | Let `_path_for` do the safety check, as the instruction says. Do not write your own |
| Test | The next cell prints `PASS` three times | It works in a temporary folder, so you cannot damage your files |
| **TODO 3** Change the starter cell | Put an example from your studies into new notebooks | Change it in section 1, run section 1 again, then create a notebook with a **new** name |
| **TODO 4** Draw the loop | Task request → action choice → notebook change → result | Write the name of the method next to each arrow |
| **TODO 5** Limits | One limitation and one improvement | Try a request that the agent does not know and look at what happens |

## If you are stuck

| What happens | Do this |
|---|---|
| `FileExistsError` when you run section 2 again | This is correct: the agent refuses to overwrite. Use a new name, or delete the old file yourself |
| `Put the file notebook_file_agent_tools.py into the same folder` | Copy or upload the file, then run the first cell again |
| `ModuleNotFoundError: nbformat` | Install it in the kernel that you use: `%pip install nbformat` |
| The test still reports the old behaviour | Run the cell of `StudyAgent` again, then the test |

## Hand in

- [ ] The completed notebook with three times `PASS`
- [ ] A screenshot or a list of the created notebook file
- [ ] A short explanation of the actions and the safety checks
