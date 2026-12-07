# Jupyter

- **Canonical URL:** https://hackersintheloop.org/learn/topics/jupyter/
- **Collections:** how-ai-works, training-and-data
- **YouTube Playlist:** https://www.youtube.com/playlist?list=PLbgTCU16_eWg
- **Full Reading Guide:** [reading.md](reading.md)
- **Printable PDF:** [jupyter.pdf](jupyter.pdf)
- **Runnable Code:** [README.md](README.md)
- **Full Lesson Video:** https://www.youtube.com/watch?v=j65noN55Gok
- **Discord Community:** https://discord.gg/3Qs2uejUf9

## Core Question

How do you install JupyterLab cleanly, drive its cells, modes, Markdown, and shortcuts fluently, build and chart a real experiment-log analyzer end to end, and keep your notebooks reproducible, clean in Git, and ready for remote GPUs and PyTorch?

## Direct Answer

JupyterLab turns Python into an interactive lab notebook where live code cells, formatted Markdown notes, and inline charts share one browser page. Starting cleanly takes four calm habits: build inside an isolated virtual environment registered with ipykernel, start from a blank notebook to master cells, shared memory, Markdown, green Edit Mode versus blue Command Mode, daily shortcuts, Tab autocomplete, and ? inline help, build multi-cell projects like our 5-cell Training Run Analyzer step by step using readable Python loops verified with Restart Kernel and Run All Cells, and share clean team workflows using nbstripout, jupytext, %autoreload 2 helper .py modules, %pip, encrypted remote GPU SSH tunnels, or reactive marimo notebooks before graduating to tested Python scripts and Beginner PyTorch.

## Key Takeaways

- Clean setup starts in a real terminal: create a virtual environment with python3 -m venv .venv, activate it, install jupyterlab numpy matplotlib, register a project kernelspec with python -m ipykernel install so kernel.json pins your project Python, launch jupyter lab, and click Python (ai-lab) on the Launcher.
- Starting from a blank Untitled.ipynb notebook shows how code cells share one live Python session (2 + 2 -> 4, scores = [78, 88, 91] -> average 85.7 with print vs. automatic last-line display), how Markdown cells render formatted notes and formulas, and how green Edit Mode (Enter), blue Command Mode (Esc: A, B, M, Y, DD), Tab autocomplete, and ? / Shift+Tab inline help make daily work smooth.
- Building our beginner-readable 5-cell Training Run Analyzer on live ipykernel 7.4.0, numpy 2.5.5, and matplotlib 3.11.2 uses clear for loops and if checks to load 8 CSV runs, catch missing run_07, compute mean 0.807 and winner run_04 (0.91), score a 4/7 pass rate at 0.85, and plot an inline 27,283 B PNG accuracy curve with plt.show().
- Under the hood, Jupyter splits into three separate programs (Browser, Jupyter Server, and live Kernel), so closing a tab keeps the kernel running and clicking Stop bypasses queued cells over a Control lane; renaming target_acc to min_acc = 0.88 leaves hidden state in kernel RAM until Restart Kernel and Run All Cells exposes NameError and proves clean top-to-bottom 3/7 execution.
- Saved .ipynb files pack charts inside JSON as Base64 text (40,772 B raw and a 73,067 B Git diff for a 1-line edit on our project), so teams use nbstripout (122 B diff, 599x smaller), jupytext (85 B diff, 860x smaller), or nbdime, move stable helpers into .py modules with %autoreload 2, and use %pip (plus Kernel Restart after upgrades) so packages land in the active kernel.
- The same notebook workflow scales to remote GPUs via loopback jupyter lab --no-browser behind an encrypted SSH tunnel, VS Code Remote-SSH, or Google Colab (saving checkpoints to Drive instead of ephemeral /content/ disks), while reactive marimo notebooks track variable links in clean .py files (with Lazy Mode and an in-place mutation caveat) before production code graduates to tested .py scripts and Beginner PyTorch.

## Chapters

- `00:00` **What Jupyter is and what we will build**: Jupyter turns Python into an interactive browser lab notebook combining live code, notes, and charts, which we will use to build a real training-run analyzer.
- `01:44` **Installing JupyterLab cleanly and launching a notebook**: Setting up an isolated project virtual environment, registering its Python kernel, and clicking your project tile on the Launcher lands you in a clean blank notebook.
- `03:39` **Your very first cells from a blank notebook**: Starting from a blank notebook shows how code cells share live Python memory, display last-line values automatically, and pair cleanly with formatted Markdown notes.
- `06:05` **Driving JupyterLab: modes, shortcuts, and getting unstuck**: Watching the green Edit border versus the blue Command border, practicing five daily shortcuts calmly, and using Tab and inline help make JupyterLab effortless to drive.
- `08:53` **Real project (Step 1): meet our training log and load it live**: Inspecting our raw eight-run CSV table inside JupyterLab and building a readable loop cell from blank lets us load every run and catch missing run seven immediately.
- `10:48` **Real project (Step 2): clean broken rows and find the winner**: Splitting cleanup, NumPy summary stats, and pass-rate scoring across plain loop cells drops empty rows safely and lets us tweak our target bar without reloading data.
- `12:42` **Real project (Step 3): plot your results inline and iterate**: Building a Matplotlib accuracy chart piece by piece with a log learning-rate axis and dashed target line reveals the winning peak and redraws instantly with Control-Enter.
- `14:29` **Under the hood: architecture and taming hidden state**: Jupyter splits your browser, web server, and live Python kernel into three programs, so Restart and Run All is the daily check that catches hidden memory bugs.
- `17:40` **Sharing notebooks: Git diffs, helper modules, and packages**: Teams tame Base64 chart diffs with nbstripout or jupytext, move reusable loops into autoreloaded helper files, and install notebook libraries cleanly with percent pip.
- `20:49` **Running notebooks on remote GPUs and cloud tools**: The same browser workflow drives remote GPUs over private SSH tunnels, VS Code Remote-SSH, or Google Colab once you separate Drive files from temporary cloud disks.
- `22:59` **Reactive notebooks and graduating to Python scripts**: Reactive tools like marimo keep dependent cells synced as clean Python files, giving you a clear map from exploration in Jupyter straight into Beginner PyTorch.

## Lesson Notes

### Intro: What Jupyter is and what we will build (1:45)

Jupyter turns Python into an interactive browser lab notebook combining live code, notes, and charts, which we will use to build a real training-run analyzer.

> Jupyter puts live Python code, plain-English notes, and instant charts on one browser page so you can explore data and prototype AI models step by step.

### Lesson 1: Installing JupyterLab cleanly and launching a notebook (1:56)

Setting up an isolated project virtual environment, registering its Python kernel, and clicking your project tile on the Launcher lands you in a clean blank notebook.

> Five calm terminal commands build a clean Python folder, register your project kernel, and open your first blank notebook in the browser.

### Lesson 2: Your very first cells from a blank notebook (2:26)

Starting from a blank notebook shows how code cells share live Python memory, display last-line values automatically, and pair cleanly with formatted Markdown notes.

> Click into one blank notebook box, run two plus two, share a list across cells, and turn plain text into crisp formatted notes.

### Lesson 3: Driving JupyterLab: modes, shortcuts, and getting unstuck (2:49)

Watching the green Edit border versus the blue Command border, practicing five daily shortcuts calmly, and using Tab and inline help make JupyterLab effortless to drive.

> Check one border color, green for typing and blue for whole-cell keys, and five calm shortcuts plus live help make daily work smooth.

### Lesson 4: Real project (Step 1): meet our training log and load it live (1:55)

Inspecting our raw eight-run CSV table inside JupyterLab and building a readable loop cell from blank lets us load every run and catch missing run seven immediately.

> Open our eight-run training log right in JupyterLab, write two simple loops from a blank cell, and spot a broken run before doing any math.

### Lesson 5: Real project (Step 2): clean broken rows and find the winner (1:55)

Splitting cleanup, NumPy summary stats, and pass-rate scoring across plain loop cells drops empty rows safely and lets us tweak our target bar without reloading data.

> Build two clear loop cells from blank to clean seven valid runs, crown run four at ninety-one percent, and keep your pass-rate cutoff instant to tweak.

### Lesson 6: Real project (Step 3): plot your results inline and iterate (1:47)

Building a Matplotlib accuracy chart piece by piece with a log learning-rate axis and dashed target line reveals the winning peak and redraws instantly with Control-Enter.

> Build a Matplotlib accuracy chart piece by piece inside cell five, spot the peak and cliff instantly, and redraw in a split second with Control-Enter.

### Lesson 7: Under the hood: architecture and taming hidden state (3:11)

Jupyter splits your browser, web server, and live Python kernel into three programs, so Restart and Run All is the daily check that catches hidden memory bugs.

> Closing a Jupyter tab leaves the background Python kernel running, and renaming one cutoff variable leaves our chart plotting stale memory until Restart and Run All catches it.

### Lesson 8: Sharing notebooks: Git diffs, helper modules, and packages (3:10)

Teams tame Base64 chart diffs with nbstripout or jupytext, move reusable loops into autoreloaded helper files, and install notebook libraries cleanly with percent pip.

> One Matplotlib chart turned a one-line edit into a seventy-three-kilobyte Git diff, until nbstripout cut it nearly six hundred times smaller to one hundred twenty-two bytes.

### Lesson 9: Running notebooks on remote GPUs and cloud tools (2:10)

The same browser workflow drives remote GPUs over private SSH tunnels, VS Code Remote-SSH, or Google Colab once you separate Drive files from temporary cloud disks.

> Keep your browser on your laptop while an encrypted SSH tunnel or VS Code Remote-SSH runs your Jupyter kernel safely on a remote GPU server.

### Lesson 10: Reactive notebooks and graduating to Python scripts (2:37)

Reactive tools like marimo keep dependent cells synced as clean Python files, giving you a clear map from exploration in Jupyter straight into Beginner PyTorch.

> Reactive marimo notebooks sync dependent cells automatically as clean Python files, yet static graphs still miss in-place edits, showing exactly when to use Jupyter, marimo, or Python scripts.

## Key Terms

- **cell**: One editable block inside a notebook that holds either code to run or formatted notes to read.
- **notebook file**: A structured text file ending in .ipynb that stores your cells, settings, and saved outputs on disk.
- **jupyterlab**: The browser workspace where you organize files, edit notebooks, run code cells, and view charts.
- **virtual environment**: An isolated project folder with its own Python copy and packages so projects do not clash.
- **kernel**: The live background program that runs your code cells and holds every variable in working memory.
- **kernelspec**: A small kernel.json file telling Jupyter which exact Python program to launch for a notebook.
- **line magic**: An IPython shortcut starting with % that talks directly to the active kernel, such as %pip.
- **markdown cell**: A notebook cell that turns plain-text headings, lists, and formulas into formatted readable notes.
- **command mode**: The blue-bordered cell mode where single keystrokes insert, delete, or switch whole cells.
- **edit mode**: The green-bordered cell mode where keystrokes type directly inside the selected cell.
- **inline output**: Printed text, tables, or charts shown directly beneath the code cell that created them.
- **jupyter server**: The middleman web program that links your browser page to files on disk and running kernels.
- **execution count**: The number next to a code cell showing the exact order in which the kernel ran it.
- **hidden state**: Leftover values living inside kernel memory that no longer match the code visible on the page.
- **restart and run all**: Wiping kernel memory clean and running every cell from top to bottom to prove the notebook works.
- **base64 output**: A chart or image converted into plain text characters so it can sit inside a saved notebook file.
- **output stripping**: Clearing saved results and run numbers from a notebook before Git commits so diffs stay small.
- **autoreload**: An IPython extension that reloads edited local .py files automatically before running a cell.
- **ssh tunnel**: An encrypted network pipe that lets your local browser talk safely to a remote Jupyter server.
- **ephemeral runtime**: A temporary cloud computer whose memory and local disk wipe clean once your session disconnects.
- **reactive notebook**: A notebook that maps variable links between cells and updates or flags dependent cells automatically.
