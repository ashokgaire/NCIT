# CMP 342 labs

Artificial Intelligence and Neural Network · BE Software Engineering, NCIT

This folder contains everything you need for the labs. You can copy it to any computer. Keep the files of a chapter together: a notebook of a robot lab needs its tools file, for example `ch2_lab1_tools.py`, in the same folder.

**Before your first lab:** read [Setup and working method](02_Intelligent_Agents/guides/00_Setup_and_Working_Method.md).

| Chapter | Notebooks | Extra libraries |
|---|---|---|
| 1 Introduction to AI | [Tutorial 1: AI and society](01_Introduction_to_AI/Tutorial_01_AI_and_Society.ipynb) | none |
| 2 Intelligent agents | [Student guides and all notebooks](02_Intelligent_Agents/guides/README.md): Tutorial 1, Labs 1 to 5, three extensions | Lab 4: `gymnasium`, `matplotlib`, `numpy`. The extensions are listed in their guides |
| 3 Problem solving and search | [Lab 1: BFS and DFS](03_Problem_Solving_and_Search/Lab_01_Search_the_Campus_with_BFS_and_DFS.ipynb) · [Lab 2: A*](03_Problem_Solving_and_Search/Lab_02_Find_the_Cheapest_Way_with_A_Star.ipynb) · [Extension: small graph](03_Problem_Solving_and_Search/extensions/Extension_Search_on_a_Small_Graph.ipynb) | none |
| 4 Knowledge and reasoning | [Tutorial 1](04_Knowledge_Representation_and_Reasoning/Tutorial_01_Knowledge_and_Reasoning.ipynb) | none |
| 5 Expert systems | [Lab 1: Rule-based expert system](05_Expert_Systems/Lab_01_Rule_Based_Expert_System.ipynb) | none |
| 6 Neural networks | [Lab 1: Neural network for software engineering](06_Artificial_Neural_Networks/Lab_01_Neural_Network_for_Software_Engineering.ipynb) | `numpy`, `scikit-learn`, `torch` |
| 7 Deep learning | [Lab 1: CNN](07_Deep_Learning/Lab_01_CNN_Image_Classification.ipynb) · [Lab 2: RNN](07_Deep_Learning/Lab_02_RNN_Sequence_Prediction.ipynb) | `numpy`, `torch`; Lab 1 also `scikit-learn` |

## Install the packages of a lab

Every notebook has its own requirements file in the same folder. Its name starts like the tools file, for example `ch2_lab4_requirements.txt`. In Google Colab you do not need it.

Open a terminal in the folder of the notebook, activate your environment and run, for example:

```bash
python -m pip install -r ch2_lab4_requirements.txt
```

The files in `extensions/` are `vacuum_requirements.txt`, `restaurant_requirements.txt`, `notebook_file_agent_requirements.txt` and `small_graph_requirements.txt`. To prepare Chapters 6 and 7 together, you can also use [`requirements-labs.txt`](requirements-labs.txt) in this folder.
# NCIT
# NCIT
