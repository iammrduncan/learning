# Jupyter

> **Topic:** Jupyter  
> **Web page:** https://hackersintheloop.org/learn/topics/jupyter/  
> **Quick study notes:** [notes.md](notes.md)  
> **Runnable code & quickstart:** [README.md](README.md)  
> **Printable PDF:** [jupyter.pdf](jupyter.pdf)  
> **Watch full lesson:** https://www.youtube.com/watch?v=j65noN55Gok  
> **Discord community:** https://discord.gg/3Qs2uejUf9

How do you install JupyterLab cleanly, drive its cells, modes, Markdown, and shortcuts fluently, build and chart a real experiment-log analyzer end to end, and keep your notebooks reproducible, clean in Git, and ready for remote GPUs and PyTorch?

If you write a regular Python script and run it from a terminal, Python runs every line from top to bottom and then wipes memory clean when it finishes. Every time you want to tweak a chart color or check one column of data, you have to load the dataset and run the whole script again.

Jupyter changes that loop. Picture a scientist's lab notebook opened in your web browser, where live Python code, plain-English notes, math formulas, and instant charts sit together on one interactive page. You run one small step at a time, inspect the result right underneath, adjust a number, and see the updated chart in a second without reloading your data.

AI and data teams rely on Jupyter for four everyday tasks:

- **Exploring and cleaning data:** load a file once, inspect messy rows step by step, and verify cleanup rules before feeding numbers to a model.
- **Visualizing experiments:** plot accuracy curves, loss curves, and metric comparisons right below the code that computed them.
- **Prototyping AI models:** build and test neural network layers interactively in frameworks like PyTorch before turning them into long training scripts.
- **Sharing reproducible lab notes:** pair working code with plain explanations so teammates can read your reasoning and rerun your checks.

Across this guide, we will set up JupyterLab calmly from a terminal, start from a completely blank notebook to run our first cells, learn modes, shortcuts, and inline help, and build a complete **Training Run Analyzer** project line by line: loading eight overnight model training runs, catching a broken run with a missing accuracy score, calculating pass rates with NumPy, and plotting a real Matplotlib accuracy chart directly inside the page. Once the project runs, we will open the hood to see how Jupyter works, catch hidden-state bugs with one daily habit, keep Git diffs small, extract helper modules with safe package installs, connect to remote graphics processing units (GPUs), and decide when to use reactive notebooks or plain Python scripts.

Three everyday words anchor everything ahead:

| Everyday part | Plain-language meaning |
|---|---|
| **cell** | One editable block inside a notebook that holds either code to run or formatted notes to read. |
| **notebook file** | A structured text file ending in .ipynb that stores your cells, settings, and saved outputs on disk. |
| **JupyterLab** | The browser workspace where you organize files, edit notebooks, run code cells, and view charts. |

## What you will be able to do

1. Explain what Jupyter is, create an isolated project virtual environment, install JupyterLab, register a project kernel, launch a blank notebook, and know to use `%pip` for future notebook installs.
2. Start from a blank notebook to run Code cells with shared live memory, compare `print()` output with automatic last-line display, write and edit Markdown notes, switch smoothly between green Edit Mode and blue Command Mode, use five daily shortcut groups, and pull up live Tab autocomplete and inline help.
3. Build and iterate on a multi-cell experiment-analyzer notebook from blank using plain readable Python loops: inspecting comma-separated values (CSV) data, catching and dropping a missing row, computing summary metrics with NumPy, and plotting an inline Matplotlib chart with `plt.show()`.
4. Trace how the browser page, Jupyter server, and live Python kernel work together, spot hidden state and out-of-order execution counts right on our sample project, and verify notebooks with **Restart Kernel and Run All Cells**.
5. Inspect saved `.ipynb` JavaScript Object Notation (JSON) files and Base64 chart bloat, configure clean Git diffs (`nbstripout`, `jupytext`, `nbdime`), move stable functions into local `.py` helper modules with `%autoreload 2`, and handle `!pip` versus `%pip` and `sys.modules` caching cleanly.
6. Run notebooks safely on remote GPUs via Secure Shell (SSH) tunnels, VS Code Remote-SSH, or Google Colab, and choose cleanly among Jupyter, reactive `marimo` notebooks, and `.py` scripts as you prepare for Beginner PyTorch.

## Installing JupyterLab cleanly and launching your first notebook

Installing JupyterLab directly into your computer's global Python works for a week, until two different AI projects need conflicting versions of NumPy or PyTorch. The clean habit takes thirty seconds at the start of every project: create a **virtual environment**, an isolated project folder with its own Python copy and packages so projects do not clash.

Open a terminal inside your project folder and run these five calm steps one by one:

```bash
# 1. Create an isolated project environment inside .venv
python3 -m venv .venv

# 2. Activate it so your prompt shows (.venv)
source .venv/bin/activate        # macOS/Linux (.venv\Scripts\activate on Windows)

# 3. Install JupyterLab plus NumPy for math and Matplotlib for charts
pip install jupyterlab numpy matplotlib

# 4. Register this environment's Python so JupyterLab sees it by name
python -m ipykernel install --user --name ai-lab --display-name "Python (ai-lab)"

# 5. Launch JupyterLab in your web browser
jupyter lab
```

Let's see why Step 4 matters before we click anything. Behind every open notebook sits a **kernel**, the live background program that runs your code cells and holds every variable in working memory. Running `python -m ipykernel install` writes a **kernelspec**, a small kernel.json file telling Jupyter which exact Python program to launch for a notebook.

When `jupyter lab` opens your web browser at `http://localhost:8888/lab`, you land on the **Launcher** tab. Under the Notebook row, click the tile labeled **Python (ai-lab)**. JupyterLab opens a brand-new, completely blank notebook named `Untitled.ipynb`, wired straight to your `.venv` Python and its installed libraries.

One reassuring note before you start typing: if you ever realize halfway through a notebook that you need another package, you do not have to close JupyterLab. Inside a code cell, type `%pip install <package>` using a **line magic** (an IPython shortcut starting with % that talks directly to the active kernel, such as %pip) inside Jupyter's interactive Python shell, called IPython. We will explore how `%pip` and Python's module cache work under the hood once we move into team workflows.

Because this offline sandbox has no internet access for `pip install` or a live browser window, the network install and browser launch above are documented workflows. Our companion script `tutorial_setup_and_interface.py` ran real local `venv` creation and `ipykernel install` offline against our installed `.venv` (`jupyterlab 4.6.7`, `ipykernel 7.4.0`, `numpy 2.5.5`, `matplotlib 3.11.2`):

```python
# tutorial_setup_and_interface.py (excerpt)
    venv_dir = tmp_root / "ai_lab_venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(venv_dir)
    py_path = venv_dir / "bin" / "python"
    print(f"created venv         : <PROJECT_VENV> (pyvenv.cfg={(venv_dir / 'pyvenv.cfg').exists()}, bin/python={py_path.exists()})")

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "ipykernel",
            "install",
            "--prefix",
            str(venv_dir),
            "--name",
            "ai-lab",
            "--display-name",
            "Python (ai-lab)",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
```

Running Part 1 of `tutorial_setup_and_interface.py` writes a real `kernel.json` pinning `argv[0]` directly to the project Python interpreter:

```text
$ /root/github/book/.venv/bin/python -B tutorial_setup_and_interface.py
=== PART 1: VIRTUAL ENVIRONMENT & KERNELSPEC SETUP ===
installed jupyterlab : 4.6.7
installed ipykernel  : 7.4.0
installed nbformat   : 5.11.1
installed nbclient   : 0.11.0
installed numpy      : 2.5.5
installed matplotlib : 3.11.2
created venv         : <PROJECT_VENV> (pyvenv.cfg=True, bin/python=True)
kernelspec install   : Installed kernelspec ai-lab in <PROJECT_VENV>/share/jupyter/kernels/ai-lab
generated kernel.json:
{
  "argv": [
    "<ACTIVE_VENV>/bin/python",
    "-Xfrozen_modules=off",
    "-m",
    "ipykernel_launcher",
    "-f",
    "{connection_file}"
  ],
  "display_name": "Python (ai-lab)",
  "language": "python",
  "kernel_protocol_version": "5.5"
}
```

**Check.** After creating `.venv` and installing JupyterLab, why do we run `python -m ipykernel install --user --name ai-lab --display-name "Python (ai-lab)"` before launching? That command writes a `kernel.json` kernelspec pointing straight to your `.venv` Python binary, so clicking **Python (ai-lab)** on the Launcher opens a notebook wired to your isolated project libraries instead of your computer's global Python.

## Your very first cells from a blank notebook

You clicked **Python (ai-lab)** and now you are staring at a completely blank `Untitled.ipynb` page with one empty rectangular box waiting for you. Let's pause and picture what that box really is: a **cell** is an independent editable box connected to one shared live Python session running behind the page. You can run one box at a time without restarting the whole page, and every variable you create stays alive for the boxes below.

### Step 1: Run your very first calculation (`2 + 2`)

Click inside that empty box, type `2 + 2`, and press `Shift + Enter`. Look right underneath the cell: two things happen immediately.

1. Next to the cell, the empty brackets `[ ]` turn into `In [1]`, showing this was the first code cell Python ran.
2. Directly below the box, Jupyter prints `4` as **inline output**: printed text, tables, or charts shown directly beneath the code cell that created them. And Jupyter automatically opens a fresh blank box below so you are ready for your next step.

### Step 2: Feel shared live memory across cells (`print` vs. last-line display)

Now let's store a small list of three model test scores in Cell 2 and print a quick confirmation:

```python
scores = [78, 88, 91]
print("Loaded", len(scores), "scores")
```

Press `Shift + Enter`. Cell 2 gets badge `In [2]` and prints `Loaded 3 scores` directly below it (`stream` output). Now your `scores` list is sitting alive inside the Python kernel's working memory.

Move into the blank Cell 3 underneath. Notice we do **not** redefine `scores` here. We simply compute its average using the `scores` variable Cell 2 created, and put `round(average, 1)` on the very last line without calling `print()`:

```python
average = sum(scores) / len(scores)
round(average, 1)
```

Press `Shift + Enter`. Cell 3 gets badge `In [3]` and displays `85.7` right underneath (`execute_result`). That reveals two everyday Jupyter behaviors:

- **Shared live memory:** Cell 3 reads `scores` straight from the live kernel memory created by Cell 2.
- **`print()` versus automatic last-line display:** Calling `print(...)` prints text at any line in a cell (`stream`), while placing any expression on the final line automatically displays its value (`execute_result`) so you can inspect variables quickly without typing `print()` every time.

### Step 3: Turn a cell into formatted notes with Markdown

Code cells run Python, while a **Markdown cell** is a notebook cell that turns plain-text headings, lists, and formulas into formatted readable notes. In a new blank cell at the bottom, switch the toolbar dropdown from **Code** to **Markdown** (in the next section, we will do this with one keystroke), then type plain text using `#` for a heading, `-` for bullets, and dollar signs for a simple formula:

```markdown
# My Experiment Log
- Track three test scores
- Formula: $\text{average} = \frac{78 + 88 + 91}{3}$
```

Press `Shift + Enter`. Watch the raw `#`, `-`, and formula text transform immediately into a crisp bold heading, neat bullet points, and a clean stacked fraction right on the page. Want to change a word later? Just double-click the rendered note, and the raw Markdown text opens right back up for editing.

Part 2 of `tutorial_setup_and_interface.py` executes this exact 4-cell starter notebook on live `ipykernel 7.4.0` (plus the live autocomplete and inline-help checks we use next):

```python
# tutorial_setup_and_interface.py (excerpt)
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_code_cell(
            "2 + 2",
            id="first-math-01",
        ),
        nbformat.v4.new_code_cell(
            "scores = [78, 88, 91]\n"
            'print("Loaded", len(scores), "scores")',
            id="first-scores-02",
        ),
        nbformat.v4.new_code_cell(
            "average = sum(scores) / len(scores)\n"
            "round(average, 1)",
            id="first-avg-03",
        ),
        nbformat.v4.new_markdown_cell(
            "# My Experiment Log\n"
            "- Track three test scores\n"
            "- Formula: $\\text{average} = \\frac{78 + 88 + 91}{3}$",
            id="first-md-04",
        ),
    ]
```

Here is the exact captured output from live `ipykernel 7.4.0`:

```text
$ /root/github/book/.venv/bin/python -B tutorial_setup_and_interface.py
=== PART 2: FIRST CELLS FROM BLANK, MARKDOWN, AUTOCOMPLETE & INLINE HELP ===
Cell 1 [code, In[1]] : execute_result -> 4
Cell 2 [code, In[2]] : stream -> Loaded 3 scores
Cell 3 [code, In[3]] : execute_result -> 85.7
Cell 4 [markdown]     : renders formatted notes ('# My Experiment Log')
Tab autocomplete     : 'scores.ap' -> ['append']
Inline help (round?) : Signature: round(number, ndigits=None) | Round a number to a given precision in decimal digits.
```

**Check.** Why did Cell 3 display `85.7` even though it never defined `scores` and never called `print()`? Cell 2 stored `scores` inside the notebook's shared live kernel memory so Cell 3 could read it directly, and Jupyter automatically displays the value of the last expression in a code cell without needing `print()`.

## Driving JupyterLab: modes, shortcuts, and getting unstuck

Now that you have four working cells on screen, let's look around the JupyterLab 4 window (JupyterLab 4 and Jupyter Notebook 7 share the exact same backend server, differing only in layout). Three areas handle almost everything you do:

1. **Left File Browser:** lists your project folder, CSV datasets, `.py` files, and `.ipynb` notebooks. Double-click any file to open it in a tab.
2. **Main Notebook Area:** holds your stack of cells plus a top toolbar for Save, Add Cell (`+`), Cut, Copy, Run (`▶`), Stop (`■`), and Restart (`↻`).
3. **Top-Right Kernel Status:** displays your active kernel (`Python (ai-lab)`) next to a tiny circle. A hollow circle (`○`) means Python is idle and ready; a solid filled circle (`●`) means a code cell is running right now.

### Why pressing `A` sometimes types `"a"` into your code: Edit Mode versus Command Mode

Almost every newcomer hits the same moment during their first five minutes: you want to insert a new cell above your current one, so you press the letter `A`, and instead the letter `a` appears right inside your Python code!

Look at the colored border around your selected cell to see why. JupyterLab switches between two keyboard modes:

- **Edit Mode:** The green-bordered cell mode where keystrokes type directly inside the selected cell. Click inside a cell or press `Enter` to enter Edit Mode.
- **Command Mode:** The blue-bordered cell mode where single keystrokes insert, delete, or switch whole cells. Press `Esc` (or click the left margin beside a cell) to switch into Command Mode.

If pressing `A` typed `"a"` into your code, your border was green. Press `Esc` once so the border turns blue, then press `A`, and a brand-new blank cell pops in cleanly above.

### Five daily shortcuts to practice calmly

You do not need to memorize dozens of keystrokes. Five small shortcut habits handle nearly every daily edit:

| Shortcut | Mode | What it does |
|---|---|---|
| `Esc` / `Enter` | Switch | Flip between blue **Command Mode** (`Esc`) and green **Edit Mode** (`Enter`). |
| `A` / `B` | Command (blue) | Insert a new blank cell **A**bove (`A`) or **B**elow (`B`) the selected cell. |
| `M` / `Y` | Command (blue) | Switch the selected cell to **M**arkdown notes (`M`) or Python code (`Y`). |
| `D`, `D` | Command (blue) | Press `D` twice quickly to delete the selected cell (`Z` undoes a cell delete). |
| `Shift + Enter` vs. `Ctrl + Enter` | Either | `Shift + Enter` runs the cell and moves down; `Ctrl + Enter` runs it and stays right there. |

### Getting unstuck without leaving JupyterLab: `Tab` autocomplete and `?` inline help

What if you are typing inside green Edit Mode and forget the exact name of a list method, or forget what arguments a function takes? Ask your live kernel directly:

- **`Tab` autocomplete:** Type `scores.ap` and press `Tab`. JupyterLab sends a live query to the active kernel holding your actual `scores` list in memory and suggests `['append']` (verified live above in `tutorial_setup_and_interface.py`).
- **`?` or `Shift + Tab` inline help:** Type `round?` and run the cell, or put your cursor on `round` and press `Shift + Tab`. Jupyter pops up the exact signature (`round(number, ndigits=None)`) and plain-English docstring (`Round a number to a given precision in decimal digits.`) right on screen.

**Check.** You want to delete an extra blank cell, so you press `D` twice, and the letters `dd` appear inside the cell instead. What happened, and how do you fix it? The cell was in green Edit Mode, where keys type text. Delete the `dd`, press `Esc` to switch to blue Command Mode, and then press `D` twice quickly.

## Real project: building the Training Run Analyzer from blank

Now let's put everything together on a realistic AI workflow, building every single cell from scratch with plain, readable Python.

Imagine you trained a small neural network eight times overnight across four learning rates (`0.001`, `0.005`, `0.01`, `0.05`) and two batch sizes (`16`, `32`), logging every run into `training_runs.csv`. Our goal is clear: **find the winning setup, check how many runs hit our 85% target, and catch any broken run before plotting the results.**

### Step 1: Meet the raw training log and load it live (Cells 1 and 2)

Before writing a single line of Python, double-click `training_runs.csv` right inside JupyterLab's Left File Browser. JupyterLab opens a clean table preview showing all eight rows:

```text
run_id,lr,batch_size,val_acc,train_loss,epochs
run_01,0.001,16,0.78,0.61,10
run_02,0.001,32,0.81,0.54,10
run_03,0.005,16,0.88,0.34,10
run_04,0.005,32,0.91,0.28,10
run_05,0.01,16,0.86,0.39,10
run_06,0.01,32,0.89,0.31,10
run_07,0.05,16,,2.40,10
run_08,0.05,32,0.52,1.45,10
```

Look closely at row seven (`run_07`, learning rate `0.05`): its validation accuracy slot between the commas is completely blank! Let's build a notebook that catches problems like that automatically.

Open the Launcher, click **Python (ai-lab)**, and rename the blank file to `training_analyzer.ipynb`. Press `Esc` then `M` to make **Cell 1** a Markdown cell, press `Enter`, and write our goal at the top:

```markdown
# Training Run Analyzer
Load eight overnight training runs, drop any broken run,
find the winning setup, and plot accuracy by learning rate.
```

Press `Shift + Enter` to render the heading and move into blank **Cell 2**. Now let's write Cell 2 step by step using Python's built-in `csv` module and two plain `for` loops: the first loop reads every row from `training_runs.csv` into `raw_rows`, and the second loop checks whether any row has an empty `val_acc` string (`''`):

```python
import csv

raw_rows = []
with open('training_runs.csv', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        raw_rows.append(row)

missing = []
for row in raw_rows:
    if row['val_acc'] == '':
        missing.append(row['run_id'])

print(f'Loaded {len(raw_rows)} runs | missing val_acc: {missing}')
```

Press `Shift + Enter` and inspect the inline output right underneath Cell 2:

```text
Loaded 8 runs | missing val_acc: ['run_07']
```

We loaded all eight runs into `raw_rows` and caught `run_07`'s blank score before any math ran.

### Step 2: Clean broken rows, find the winner, and score pass rates (Cells 3 and 4)

Because CSV files store every column as text, converting `row['val_acc']` with `float('')` on `run_07` would crash Python with a `ValueError`. So in blank **Cell 3**, let's import NumPy, loop through `raw_rows`, skip any row whose `val_acc` is blank (`if row['val_acc'] != ''`), convert the numeric fields cleanly into `clean`, and run a simple `for` loop to collect `scores` and track the highest-scoring `best` run:

```python
import numpy as np

clean = []
for row in raw_rows:
    if row['val_acc'] != '':
        clean.append({
            'run_id': row['run_id'],
            'lr': float(row['lr']),
            'batch_size': int(row['batch_size']),
            'val_acc': float(row['val_acc']),
        })

scores = []
best = clean[0]
for row in clean:
    scores.append(row['val_acc'])
    if row['val_acc'] > best['val_acc']:
        best = row

avg_acc = np.mean(scores)
print(f'Valid runs: {len(clean)} | mean val_acc: {avg_acc:.3f}')
print(f"Best run: {best['run_id']} (lr={best['lr']}, bs={best['batch_size']}, acc={best['val_acc']:.2f})")
```

Press `Shift + Enter` and pause to read the inline output right below Cell 3:

```text
Valid runs: 7 | mean val_acc: 0.807
Best run: run_04 (lr=0.005, bs=32, acc=0.91)
```

Seven valid runs survived cleanup, averaging `0.807` (`80.7%`) validation accuracy, and **`run_04`** won with `0.91` (`91%`) accuracy using learning rate `0.005` and batch size `32`.

Now move to blank **Cell 4** to answer our second question: how many of those seven valid runs hit our `0.85` (`85%`) benchmark? Putting `target_acc = 0.85` and the pass-counting loop in its own cell means you can adjust `target_acc` later and re-run only Cell 4 without ever re-reading `training_runs.csv` or re-cleaning `raw_rows`:

```python
target_acc = 0.85

passing = []
for row in clean:
    if row['val_acc'] >= target_acc:
        passing.append(row['run_id'])

pass_rate = 100.0 * len(passing) / len(clean)
print(f'Target >= {target_acc:.2f}: {len(passing)}/{len(clean)} pass ({pass_rate:.1f}%) -> {passing}')
```

Press `Shift + Enter`:

```text
Target >= 0.85: 4/7 pass (57.1%) -> ['run_03', 'run_04', 'run_05', 'run_06']
```

Four of the seven valid runs passed (`57.1%`).

### Step 3: Plot your results inline and iterate fast (Cell 5)

Numbers in print statements are useful, yet a chart shows the shape of an experiment in one glance. Let's build **Cell 5** piece by piece with Matplotlib:

1. Import `matplotlib.pyplot as plt`.
2. Split `clean` into two simple pairs of lists (`lr_16`, `acc_16` for batch size `16`, and `lr_32`, `acc_32` for batch size `32`) using one plain `for` loop.
3. Plot both curves (`ax.plot`), add a horizontal dashed line at `target_acc` (`ax.axhline`), switch the x-axis to a logarithmic scale (`ax.set_xscale('log')`) so tiny learning rates like `0.001`, `0.005`, `0.01`, and `0.05` spread evenly instead of bunching on the left, add labels and a legend, and call `plt.show()`.

```python
import matplotlib.pyplot as plt

lr_16, acc_16 = [], []
lr_32, acc_32 = [], []
for row in clean:
    if row['batch_size'] == 16:
        lr_16.append(row['lr'])
        acc_16.append(row['val_acc'])
    else:
        lr_32.append(row['lr'])
        acc_32.append(row['val_acc'])

fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=100)
ax.plot(lr_16, acc_16, marker='o', label='batch 16')
ax.plot(lr_32, acc_32, marker='s', label='batch 32')
ax.axhline(target_acc, linestyle='--', color='gray', label=f'target {target_acc:.2f}')
ax.set_xscale('log')
ax.set_xlabel('Learning rate (log scale)')
ax.set_ylabel('Validation accuracy')
ax.set_title('Training runs by learning rate')
ax.legend()
print(f'Plotted target line at {target_acc:.2f}')
plt.show()
```

Press `Shift + Enter`. The Matplotlib chart renders straight underneath Cell 5 as inline output! Reading right off the graph tells the whole story instantly: both batch sizes climb to a sweet spot around `0.005` (with `run_04` peaking at `0.91` for batch size `32`), stay above the dashed `0.85` target line at `0.01`, and fall off a steep cliff at `0.05`.

Now try Jupyter's signature fast iteration loop: edit the chart title string in Cell 5 and press `Ctrl + Enter` (staying right on Cell 5). Because `raw_rows` and `clean` stay warm in kernel memory, the updated PNG chart redraws in a split second without re-reading the CSV.

Our companion script `experiment_analyzer_project.py` runs these exact five cells verbatim on live `ipykernel 7.4.0`, `numpy 2.5.5`, and `matplotlib 3.11.2`:

```text
$ /root/github/book/.venv/bin/python -B experiment_analyzer_project.py
=== PART 1: SAMPLE PROJECT EXECUTION (LIVE IPYKERNEL + NUMPY + MATPLOTLIB) ===
Cell 2 [In[1]]: Loaded 8 runs | missing val_acc: ['run_07']
Cell 3 [In[2]]: Valid runs: 7 | mean val_acc: 0.807
Cell 3 [In[2]]: Best run: run_04 (lr=0.005, bs=32, acc=0.91)
Cell 4 [In[3]]: Target >= 0.85: 4/7 pass (57.1%) -> ['run_03', 'run_04', 'run_05', 'run_06']
Cell 5 [In[4]]: Plotted target line at 0.85
Cell 5 inline output : display_data image/png (27,283 B PNG -> 36,380 B Base64 text)
```

**Check.** In our Training Run Analyzer, why did we switch the horizontal learning-rate axis to a log scale (`ax.set_xscale('log')`) and keep Cell 5 separate from Cell 2? Learning rates span `0.001` to `0.05` (a fifty-times jump), so a log scale spaces small values evenly rather than squashing them against the left edge; and keeping Cell 5 separate lets you edit the plot and press `Ctrl + Enter` to redraw immediately while `clean` stays loaded in kernel memory.

## Under the hood: architecture and taming hidden state

Now that you have built and run our five-cell Training Run Analyzer, let's lift the hood to see why `raw_rows`, `clean`, and `target_acc` stayed alive between cells, and how that exact superpower creates Jupyter's biggest daily pitfall.

Unlike a word processor that bundles window, document, and memory into one program, Jupyter splits your work across three separate programs:

| Program | What it owns | What happens if you close it or restart it |
|---|---|---|
| **Browser page** (JupyterLab 4) | Draws cells, buttons, and inline charts inside your tab. | Closing the browser tab hides the screen, **leaving the kernel running** in the background until you shut it down. |
| **Jupyter server** (`jupyter_server`) | Middleman web program translating browser clicks into file saves and kernel messages. | Keeps `.ipynb` files synced on disk and routes messages safely with a login token. |
| **Live kernel** (`ipykernel 7.4.0`) | Runs Python code cells and holds every variable (`raw_rows`, `clean`, `target_acc`) in working memory. | **Restart Kernel** wipes every variable in memory clean; **Save** writes only text and outputs to `.ipynb`, never live variables. |

A **Jupyter server** is the middleman web program that links your browser page to files on disk and running kernels. Every time you press `Shift + Enter`, your browser sends the cell's code to the Jupyter server, which forwards it to the kernel on a code-execution lane, streams print text and charts back as they happen, and updates the number next to the cell. If a training loop gets stuck, clicking the Stop button (`■`, or **Kernel -> Interrupt Kernel**) sends an interrupt signal down a separate high-priority Control lane so it bypasses queued cells with zero waiting (`wire_protocol_trace.py` models all five dedicated ZeroMQ message lanes and shows `0` queued jobs on Control behind `3` queued Shell cells for readers curious about the wire protocol).

### Catching hidden state right on our Training Run Analyzer

That persistent kernel memory is why redrawing Cell 5 felt instant. It is also why Jupyter displays an **execution count** (`In [1]`, `In [2]`, `In [3]`, `In [4]`): the number next to a code cell showing the exact order in which the kernel ran it.

Watch what happens when you edit our analyzer live. Suppose `0.85` feels too easy and you raise the bar to `0.88`. You edit Cell 4, renaming `target_acc = 0.85` to `min_acc = 0.88` throughout Cell 4, and press `Shift + Enter` on Cell 4 (`In [5]`) and Cell 5 (`In [6]`) without noticing that Cell 5 still references `target_acc`.

Look at the surprise: Cell 4 prints `3/7 pass (42.9%)`, and Cell 5 runs with **zero errors**, yet its dashed target line stays stuck at `0.85`! Because the old variable `target_acc = 0.85` is still sitting inside kernel memory, Cell 5 silently plotted the old cutoff.

That mismatch is **hidden state**: leftover values living inside kernel memory that no longer match the code visible on the page. Part 2 of `experiment_analyzer_project.py` reproduces this exact edit on live `ipykernel 7.4.0`, then verifies the notebook with **Restart and Run All**: wiping kernel memory clean and running every cell from top to bottom to prove the notebook works.

```text
$ /root/github/book/.venv/bin/python -B experiment_analyzer_project.py
=== PART 2: HIDDEN STATE ON OUR LIVE PROJECT & RESTART AND RUN ALL ===
Edited Cell 4 (min_acc=0.88), ran C4[5] : Target >= 0.88: 3/7 pass (42.9%) -> ['run_03', 'run_04', 'run_06']
Reran Cell 5 unchanged, C5[6]           : Plotted target line at 0.85 (stale target_acc=0.85 in RAM!)
Restart & Run All (unfixed)              : CRASH -> NameError: name 'target_acc' is not defined
Restart & Run All (fixed, In[1, 2, 3, 4])  : Target >= 0.88: 3/7 pass (42.9%) -> ['run_03', 'run_04', 'run_06'] | Plotted target line at 0.88
```

On a wiped kernel, **Kernel -> Restart Kernel and Run All Cells** immediately caught `NameError: name 'target_acc' is not defined` at Cell 5. Once we updated Cell 5 from `target_acc` to `min_acc`, a clean Restart and Run All produced monotonic badges `In[1, 2, 3, 4]`, `3/7 pass (42.9%)`, and a matching `0.88` dashed target line on the chart.

Out-of-order re-runs can be even sneakier because they do not always crash. In our cross-check script `live_jupyter_verify.py` (and stdlib `hidden_state_trap.py`), running a bottom scratch cell (`scale = 0.5`) and scrolling back up to re-run Cells 2 and 3 leaves out-of-order badges `C1[1] C2[5] C3[6] C4[4]` and prints `mean_val = 10.0`, while Restart and Run All finishes with zero red errors and prints `mean_val = 40.0` (`4.0x` larger). Similarly, pressing `Shift + Enter` three times on a self-mutating 10% discount cell (`hidden_state_trap.py`) quietly compounds the discount to `27.1%` (`437.40` instead of `540.00`).

Real public codebases hit this constantly. In a 2019 Mining Software Repositories (MSR) study by Joao Felipe Pimentel, Leonardo Murta, Vanessa Braganholo, and Juliana Freire auditing over 1.4 million public GitHub notebooks (`863,878` executed), `36.36%` had cells run out of order, only `24.11%` ran top to bottom without crashing, and just `4.03%` reproduced the exact saved outputs inside the file. (Those numbers come from a 2019 public GitHub snapshot; no identical million-notebook 2026 replication exists.)

**The one daily habit that prevents this:** before trusting a chart, committing to Git, or sharing a notebook, check that the `In [n]` numbers count smoothly from `1` downward, and click **Kernel -> Restart Kernel and Run All Cells**.

**Check.** You close your JupyterLab browser tab while a 10-minute data cell is running, and later you rename `target_acc` to `min_acc` in Cell 4 without restarting. Did closing the tab stop your cell, and why did Cell 5 still plot `0.85` without crashing? Closing the browser tab leaves the separate kernel process running in the background until you shut it down, and renaming `target_acc` leaves the old variable alive as hidden state in kernel memory until **Restart Kernel and Run All Cells** wipes memory clean and exposes `NameError`.

## Sharing notebooks: Git diffs, helper modules, and notebook packages

Once your Training Run Analyzer passes Restart and Run All, press Save (`Ctrl + S` or `Cmd + S`) and inspect what JupyterLab actually wrote to disk.

A saved `.ipynb` file (`nbformat 4.5`) is not a plain Python script. It is a single JSON text file storing every cell's unique Jupyter Enhancement Proposal 62 (JEP-62) ID, source lines, `execution_count`, and every displayed output. To keep charts inside that single text file, Jupyter encodes every PNG plot as **Base64 output**, a chart or image converted into plain text characters so it can sit inside a saved notebook file. Because Base64 turns every three binary bytes into four plain characters, binary image bytes grow by one third (`+33.3%`, verified in `ipynb_anatomy.py` where a `22,443 B` PNG becomes `29,924 B` of text).

On our live Training Run Analyzer, the `27,283 B` Matplotlib chart becomes `36,380 B` of Base64 text inside a `40,772 B` `.ipynb` file. Now change a single line (`target_acc = 0.85` to `0.88`) and re-run. Because the dashed target line on the chart moved, every Base64 image line changes, turning a one-line code edit into a **`73,067 B`** Git diff wall.

Teams avoid that noise by pairing notebooks with plain Python files or using **output stripping**: clearing saved results and run numbers from a notebook before Git commits so diffs stay small. Part 3 of `experiment_analyzer_project.py` ran real `nbstripout 0.9.2` and `jupytext 1.19.7` directly on our executed Training Run Analyzer:

```text
$ /root/github/book/.venv/bin/python -B experiment_analyzer_project.py
=== PART 3: SAVED .IPYNB JSON, NBSTRIPOUT & JUPYTEXT ON OUR PROJECT ===
Saved sizes (project) : raw=40,772 B | nbstripout=3,571 B (-91.2%) | jupytext .py=2,420 B (-94.1%)
1-line edit Git diff  : raw=73,067 B (8 lines) | nbstripout=122 B (2 lines) | jupytext .py=85 B (2 lines)
```

Look at that drop on the exact same one-line edit: `73,067 B` raw collapses to **`122 B`** (`2` lines, `599x` smaller) with `nbstripout`, and **`85 B`** (`2` lines, `860x` smaller) with `jupytext` percent-format `.py` files (with exact source round-trip parity confirmed in `live_jupyter_verify.py`).

Three documented tools cover every team preference:

| Tool | Setup command | What it does | Best fit |
|---|---|---|---|
| **`nbstripout`** | `nbstripout --install` | Git clean filter that strips outputs and run counts on commit while keeping outputs visible locally. | Teams committing `.ipynb` files who want automatic small diffs. |
| **`jupytext`** | `jupytext --set-formats ipynb,py:percent nb.ipynb` | Syncs `.ipynb` with a plain `.py` file using `# %%` cell markers so Git tracks pure code. | Teams reviewing pull requests and editing in integrated development environments (IDEs) alongside JupyterLab. |
| **`nbdime`** | `nbdime config-git --enable` | Replaces raw text diffs with a notebook-aware visual diff (`nbdiff-web`) and 3-way JSON merge. | Teams that intentionally commit rendered plots and need readable visual diffs. |

### Moving reusable code into local `.py` helper modules and `%autoreload 2`

As your notebook grows past ten or fifteen cells, move stable helper functions (such as our pass-counting logic) into a plain Python file beside your notebook, like `metrics_helper.py`, and import it from a short driver cell. That makes the helper reusable across notebooks and easy to unit-test.

There is one subtle catch when you edit a `.py` file while a notebook is already open: Python caches imported modules inside `sys.modules` in kernel memory, so running `import metrics_helper` a second time keeps calling the old code from memory. IPython solves this with **autoreload**, an IPython extension that reloads edited local .py files automatically before running a cell. Put two lines at the top of your notebook:

```python
%load_ext autoreload
%autoreload 2
```

Part 4 of `experiment_analyzer_project.py` verified this live on `ipykernel 7.4.0`:

```text
$ /root/github/book/.venv/bin/python -B experiment_analyzer_project.py
=== PART 4: HELPER .PY MODULE & %AUTORELOAD 2 IN LIVE IPYKERNEL ===
Initial import metrics_helper : 2/3 pass
After disk edit (sys.modules) : 2/3 pass (cached old code!)
After %autoreload 2 + edit    : 2/3 pass (66.7%, cutoff=0.85)
```

Keep IPython's documented `%autoreload` limits in mind: it works cleanly for ordinary functions, yet existing class instances created before a reload, compiled C extensions, or deleted functions can still misbehave until you click **Kernel -> Restart Kernel**.

### Adding and upgrading packages inside notebooks: `%pip` versus `!pip` and `sys.modules`

That exact same `sys.modules` caching rule applies when you install or upgrade third-party libraries from inside an open notebook. Many online guides tell you to type `!pip install some_package`. The exclamation mark hands that line to your operating system's shell, which searches your shell `PATH` rather than asking your active kernel where Python lives. If your shell `PATH` lists a global Python first, `!pip` installs the package into the wrong folder, prints success, and your very next `import` crashes with `ModuleNotFoundError`.

Using the `%pip install` line magic instead invokes the active kernel's own `sys.executable -m pip`, so the library always lands inside your project `.venv`. Our standard-library script `kernel_env_check.py` isolates both the `!pip` versus `%pip` mismatch and what happens when you upgrade a library Python already imported:

```text
$ python3 -B kernel_env_check.py
=== PART 2: !pip (SHELL PATH) VS %pip (KERNEL sys.executable) ===
!pip resolved via PATH       : <SANDBOX>/system_env/bin/pip
  wrote package to           : <SANDBOX>/system_env/site-packages/demo_pkg.py
  kernel import demo_pkg     : FAILED -> ModuleNotFoundError: No module named 'demo_pkg'
%pip targets sys.executable  : <SANDBOX>/project_venv/bin/python -m pip
  wrote package to           : <SANDBOX>/project_venv/site-packages/demo_pkg.py
  kernel import demo_pkg     : OK -> VERSION=1.0.0 (from disk(site-packages))

=== PART 3: UPGRADE IN PLACE & STALE sys.modules CACHE ===
Disk upgraded to 2.0.0, same kernel import : VERSION=1.0.0 (from cache(sys.modules))
After Restart Kernel, fresh import         : VERSION=2.0.0 (from disk(site-packages))
```

Notice Part 3: even with `%pip`, if you upgrade an already-imported library from `1.0.0` to `2.0.0`, Python keeps `1.0.0` cached in `sys.modules` until you click **Kernel -> Restart Kernel**.

**Check.** You ran `nbstripout --install` in a Git repository and committed your Training Run Analyzer, and later you edited `metrics_helper.py` on disk without `%autoreload 2`. Do your inline charts disappear from your local tab, and does re-running `import metrics_helper` pick up your edit? No on both counts: `nbstripout` runs only as a Git commit filter so your local charts stay visible, and Python reuses the cached `sys.modules` entry until you turn on `%autoreload 2` or restart the kernel.

## Running notebooks on remote GPUs and cloud tools (SSH, VS Code, Colab)

Everything you just practiced transfers straight to big GPUs because Jupyter already separates the browser interface from the Python kernel. Your laptop can display the JupyterLab page while the server and Python kernel run on a remote Linux GPU machine or a hosted cloud computer. (Because this local sandbox has no remote SSH host, GPU, or cloud VM, the remote commands below are documented workflows rather than local runs.)

### 1. Remote Linux GPU over an SSH tunnel

Start JupyterLab on the remote GPU server in no-browser mode so it listens only on the server's private loopback address (`localhost:8888`), never exposed to the public internet:

```bash
# On the remote GPU machine:
jupyter lab --no-browser --port=8888
```

Then open a second terminal on your laptop and create an **SSH tunnel**: an encrypted network pipe that lets your local browser talk safely to a remote Jupyter server.

```bash
# On your local laptop:
ssh -N -L 8888:localhost:8888 user@gpu-host
```

Copy the tokenized `http://localhost:8888/lab?token=...` URL printed by the remote server into your laptop browser. Every cell executes on the remote GPU over an encrypted connection with zero public ports exposed. Avoid launching `--ip=0.0.0.0` on a public machine without strict authentication, because anyone who reaches an open Jupyter server can execute arbitrary code on that host (multi-user teams deploy **JupyterHub** for managed access).

### 2. VS Code Remote-SSH

If you prefer editing notebooks and `.py` helpers side by side in VS Code, the documented **Remote-SSH** extension automates that exact split. Your local VS Code window connects over SSH (port 22), starts VS Code Server and the Jupyter extension on the remote host, keeps files and kernel memory on the remote GPU machine, and forwards the UI automatically without manual terminal tunnels.

### 3. Google Colab and its ephemeral runtime rule

Google Colab gives you a browser notebook backed by a hosted cloud virtual machine (VM) with optional GPUs and zero local setup. Keep one architectural boundary front and center: Colab stores your `.ipynb` file persistently in Google Drive, while the cloud computer running your cells is an **ephemeral runtime**, a temporary cloud computer whose memory and local disk wipe clean once your session disconnects.

Colab's official documentation notes that idle timeouts and maximum session lengths vary dynamically by tier and capacity. If you write a dataset or trained model checkpoint only into the VM's local `/content/` folder, it vanishes permanently when the runtime recycles. Mount Google Drive (or sync to cloud object storage) before saving anything you want to keep tomorrow.

| Workflow | Where the UI runs | Where files live | Where kernel RAM & GPU run | Key safety habit |
|---|---|---|---|---|
| **SSH tunnel** | Local browser | Remote server disk (persistent) | Remote GPU server | Keep `--no-browser` on `localhost`; avoid open `--ip=0.0.0.0`. |
| **VS Code Remote-SSH** | Local VS Code | Remote server disk (persistent) | Remote GPU server | Pick the remote `.venv` kernel in the top-right kernel picker. |
| **Google Colab** | Local browser | `.ipynb` in Drive; `/content/` on VM | Hosted temporary cloud VM | Save checkpoints to mounted Drive, never only `/content/`. |

**Check.** Your Google Colab session times out while you step away from your desk. When you reconnect an hour later, which survives: your `.ipynb` notebook cells, the Python variables in kernel memory, or a checkpoint saved in `/content/model.pt`? Only your `.ipynb` notebook saved in Google Drive survives. Both kernel RAM and the VM's local `/content/` folder belong to the ephemeral runtime and wipe clean on disconnect.

## Modern reactive notebooks (`marimo`) and graduating to Python scripts

What if a notebook automatically tracked which cells depend on which variables so hidden state could never sneak past you? That is the idea behind a **reactive notebook**, a notebook that maps variable links between cells and updates or flags dependent cells automatically.

**`marimo`** (verified live here at `marimo 0.26.1`) parses your cells with Python's Abstract Syntax Tree (`ast`) module to build a dependency graph, runs cells in topological dependency order rather than visual top-to-bottom order, and saves every notebook strictly as a clean pure `.py` file (Git-friendly and directly runnable via `python notebook.py`).

In our live `.venv` run (`live_jupyter_verify.py` Part 4, backed by `reactive_dag_check.py`), changing `tax_rate` from `0.08` to `0.15` leaves imperative Jupyter with two stale downstream cells (`$216.00`, `$14.00` off), whereas `marimo` automatically re-runs only the dependent cells (`$230.00`, skipping unrelated cells). For heavy AI training cells where auto-running on every edit would waste GPU time, `marimo` provides **Lazy Mode**, which marks downstream cells stale instead of launching them automatically. Its `marimo check` linter also catches duplicate global variable definitions before runtime (`exit=1`).

Reactive notebooks have one honest boundary worth knowing: because reading your code's syntax tracks variable assignments rather than in-place list edits, it cannot detect **in-place object mutations** across cells. Both `reactive_dag_check.py` and live `marimo 0.26.1` confirm this documented caveat:

```text
$ IPYTHONDIR=/tmp/ipython JUPYTER_CONFIG_DIR=/tmp/jup /root/github/book/.venv/bin/python -B live_jupyter_verify.py
=== PART 4: LIVE MARIMO 0.26 REACTIVE .PY VERIFICATION ===
Scrambled .py size             : 465 B (3 cells, summary placed first)
marimo check (valid .py)       : exit=0
load_app().run() result        : final_total=230.00 | total=$230.00 (tax=15%)
marimo check (duplicate def)   : exit=1 | critical[multiple-definitions]: Variable 'tax_rate' is defined in multiple cells
Live mutation caveat (M3)      : defs=[] refs=['scores'] -> scores=[10, 20, 90] | avg=15.0 (true mean=40.0)
```

Calling `scores.append(90)` in Cell 3 modifies the list in place without reassigning `scores` (`defs=[]`), so the downstream cell stays at `avg=15.0` even though the true average of `[10, 20, 90]` is `40.0`. The clean rule in `marimo` is to mutate an object only inside the cell that creates it.

### Choosing the right tool: JupyterLab vs. `marimo` vs. `.py` scripts

| Tool | Best for | Tradeoff to watch |
|---|---|---|
| **JupyterLab (`.ipynb`)** | Interactive exploration, inline plotting, prototyping PyTorch models, multi-language kernels (Python, R, Julia, C++), universal cloud/Colab support. | Persistent RAM allows hidden state (use **Restart and Run All**); requires `nbstripout`/`jupytext` for clean Git diffs. |
| **`marimo` (`.py`)** | Reactive Python notebooks, interactive data apps, dashboards, automatic stale-cell tracking, clean `.py` Git diffs out of the box. | Python-first (with `mo.sql()`), forbids duplicate global names, and static graphs miss in-place mutations across cells. |
| **Plain `.py` modules & scripts** | Reusable libraries, unit tests, continuous integration (CI), scheduled jobs, long multi-hour production training runs. | Less immediate for visual trial-and-error; pair with a thin Jupyter notebook during exploration. |

**Check.** You are training a 40-minute model inside a reactive `marimo` notebook and edit an upstream hyperparameter. How do you stop `marimo` from immediately re-running the 40-minute training cell on every keystroke, and what kind of Python edit can still slip past its dependency graph? Enable **Lazy Mode** so downstream cells are flagged stale instead of auto-running; and keep in-place mutations like `scores.append(90)` inside the cell that created the object, because static syntax analysis does not trigger downstream cells on in-place edits.

## Put it together

JupyterLab turns Python into an interactive lab workbench where live code, Markdown notes, and inline charts work together on one page. Start every project cleanly from a terminal inside an isolated virtual environment registered with `ipykernel`, open a blank notebook from the Launcher, practice cells, shared memory, Markdown, green Edit Mode (`Enter`), blue Command Mode (`Esc`), five daily shortcut groups, `Tab` autocomplete, and `?` inline help, and build analyses step by step with readable Python loops as we did with our Training Run Analyzer. Because the browser page, Jupyter server, and live Python kernel run as three separate programs, four habits keep your notebooks trustworthy on any laptop or remote GPU: click **Restart Kernel and Run All Cells** before trusting or sharing results, clean Git diffs with `nbstripout` or `jupytext`, extract reusable helpers into `.py` files with `%autoreload 2` while installing notebook packages with `%pip`, and keep Colab checkpoints on persistent Drive storage rather than ephemeral `/content/` disks.

Every local walkthrough, sample-project run, and technical check in this guide comes from eight runnable Python scripts saved under `topics/jupyter/scripts/` (documented with SHA-256 digests and exact commands in `scripts/README.md`), including our live `.venv` scripts `tutorial_setup_and_interface.py`, `experiment_analyzer_project.py`, and `live_jupyter_verify.py`, plus five zero-dependency standard-library scripts (`kernel_env_check.py`, `hidden_state_trap.py`, `ipynb_anatomy.py`, `wire_protocol_trace.py`, `reactive_dag_check.py`) that anyone can run directly.

With JupyterLab installed, your virtual environment wired up, and calm cell-by-cell habits in hand, you are ready for the next step: opening a fresh notebook in **Beginner PyTorch** to create tensors, inspect gradients, and train your first real neural network interactively.

## Further reading

- Project Jupyter, *JupyterLab 4 User Interface and Notebooks*: https://jupyterlab.readthedocs.io/en/stable/user/interface.html
- Python Standard Library, *`venv` Virtual Environments*: https://docs.python.org/3/library/venv.html
- IPykernel Documentation, *Installing Kernelspecs*: https://ipykernel.readthedocs.io/en/stable/kernels.html
- IPython Documentation, *Built-in `%pip` Magic and `%autoreload`*: https://ipython.readthedocs.io/en/stable/interactive/magics.html
- Project Jupyter, *Notebook Format 4.5 (JEP 62)* and *Jupyter Server Architecture*: https://nbformat.readthedocs.io/en/latest/format_description.html and https://jupyter-server.readthedocs.io/en/latest/
- Joao Felipe Pimentel, Leonardo Murta, Vanessa Braganholo, and Juliana Freire, *A Large-Scale Study About Quality and Reproducibility of Jupyter Notebooks* (MSR 2019): https://doi.org/10.1109/MSR.2019.00077
- Git Hygiene Tooling: `nbstripout` (https://github.com/kynan/nbstripout), `Jupytext` (https://github.com/mwouts/jupytext), and `nbdime` (https://nbdime.readthedocs.io/)
- `marimo` Documentation, *Reactivity and Lazy Runtime Mode*: https://docs.marimo.io/guides/reactivity/
- VS Code Remote-SSH (https://code.visualstudio.com/docs/remote/ssh) and Google Colab FAQ (https://research.google.com/colaboratory/faq.html)

## Revision history

| Revision | Date | Change | Reason |
|---|---|---|---|
| 3.0.0 | 2026-12-05 | Rebuilt `chapter.md` to **Mentor-Paced Build-From-Blank Workshop Craft (`teaching-voice.md` `0.8.1`)**: kept setup (`M1`) calm before moving deep `!pip`/`sys.modules` debugging into team/modules (`M8`); split blank-notebook first cells (`2 + 2`, `scores = [78, 88, 91]`, `round(average, 1)`, `# My Experiment Log`) from modes/shortcuts/help; expanded the 5-cell Training Run Analyzer into three build-from-blank steps using plain beginner-readable `for` loops, `if` checks, and direct `plt.show()` (`experiment_analyzer_project.py` `615a7c6c...`, `tutorial_setup_and_interface.py` `4d008d1a...`). | Owner watch test of `rev 2.0.0` asked for unhurried build-from-blank teaching with readable beginner Python rather than compressed summaries. |
| 2.0.0 | 2026-12-05 | Rebuilt `chapter.md` from scratch under Teaching Voice `0.8.0` (Hands-On Craft Tutorial-First 70/30 arc). Replaced v1's troubleshooting/wire-protocol opener with a complete hands-on tutorial covering what Jupyter is, 4 real AI uses, clean `venv`/`jupyterlab`/`ipykernel` setup (`%pip` woven in), JupyterLab 4 cells/modes/Markdown/shortcuts/Tab/`?`, a live 5-cell Training Run Analyzer (`numpy` + inline `matplotlib`), architecture + live hidden state right on the sample project, `.ipynb` Base64 Git diffs + `%autoreload 2` helpers, remote GPUs, and reactive `marimo` bridging into Beginner PyTorch. | Owner review diagnosed `v1` (`1.0.0`) as a troubleshooting catalog that skipped basic hands-on Jupyter instruction. |
| 1.0.0 | 2026-12-05 | Initial `T-jupyter` chapter under Teaching Voice `0.7.0` (`iteration-02` `ready_for_reader`, superseded by `2.0.0`). | Initial standalone topic authoring pass. |
