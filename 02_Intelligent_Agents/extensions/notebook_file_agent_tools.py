"""Helper file for Extension_Notebook_File_Agent.ipynb: the tests of the two agents.

Keep this file in the same folder as the notebook. You do not need to change it.
All tests work in a temporary folder that is deleted at the end, so your own files are safe.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat as nbf

__all__ = ["check_boundaries", "check_study_agent"]


def check_boundaries(agent_class):
    """The agent writes valid notebooks, never overwrites a file and rejects a path as a name."""
    with TemporaryDirectory() as temporary_folder:
        workspace = Path(temporary_folder) / "workspace"
        test_agent = agent_class(workspace)
        test_agent.create_notebook("demo", "Demo", "Test safe notebook creation.")

        created_notebook = nbf.read(workspace / "demo.ipynb", as_version=4)
        nbf.validate(created_notebook)
        assert len(created_notebook.cells) == 3

        try:
            test_agent.create_notebook("demo", "Second copy", "This must not overwrite.")
        except FileExistsError:
            print("Overwrite check passed.")
        else:
            raise AssertionError("The agent should refuse to overwrite a notebook.")

        try:
            test_agent.run({"action": "inspect", "name": "../outside"})
        except ValueError:
            print("Path check passed.")
        else:
            raise AssertionError("The agent should reject path-like notebook names.")

        test_agent.add_note("demo", "A note was added safely.")
        assert test_agent.inspect_notebook("demo")["cells"] == 4
        print("Notebook validation and add-note checks passed.")


def check_study_agent(agent_class):
    """The new actions: list and rename."""
    with TemporaryDirectory() as temporary_folder:
        study_agent = agent_class(Path(temporary_folder) / "workspace")
        study_agent.create_notebook("one", "One", "Test the new actions.")
        study_agent.create_notebook("two", "Two", "Test the new actions.")

        count = study_agent.run({"action": "list"})["notebooks"]
        print("PASS  line 1: the agent sees 2 notebooks." if count == 2 else f"TODO  line 1: it should report 2, but it reports {count}.")

        try:
            study_agent.run({"action": "rename", "name": "one", "new_name": "first"})
            renamed = study_agent.observe() == ["first.ipynb", "two.ipynb"]
        except Exception as error:
            renamed = False
            print("The rename stopped with", type(error).__name__)
        print("PASS  lines 2 and 3: the notebook has a new name." if renamed else "TODO  lines 2 and 3: the notebook was not renamed yet.")

        try:
            study_agent.run({"action": "rename", "name": "first", "new_name": "two"})
            refused = False
        except FileExistsError:
            refused = study_agent.observe() == ["first.ipynb", "two.ipynb"]
        except Exception:
            refused = False
        print("PASS  line 2: it refuses to replace an existing notebook." if refused else "TODO  line 2: it must refuse a name that is already taken.")
