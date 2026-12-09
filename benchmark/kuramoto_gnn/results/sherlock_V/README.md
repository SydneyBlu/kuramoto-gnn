# Job V: release check of the blog post

Two interactive steps on a Sherlock `dev` node (CPU, 4 threads, Python 3.14.2,
PyTorch 2.10.0), on 2026-12-09.

* `step1/` (job 55288535): the PR tree at `8145167d1` with the blog post at
  `6e394490c`.
  * `snippet_test.log`: [`../../snippet_test.py`](../../snippet_test.py) on
    the post. Every excerpt line is found in the source of its `KuramotoConv`
    method, the parameters of the excerpted `def` lines match, and both
    runnable blocks give the shapes that the post states (`SNIPPETS PASSED`).
  * `blog_example.log`: the post's example command,
    `examples/contrib/kuramoto_gnn.py --dataset Cora`. It reaches 82.0% test
    accuracy after 200 epochs.
  * `install_example.log`: the first attempt at the installation block. It
    failed because the script had removed the Sherlock modules' packages from
    the environment, so PyTorch was missing (`No module named 'torch'`), and
    pip tried to build NumPy from source. This is a fault of the check, not
    of the installation instructions, which assume an installed PyTorch.
  * `status.txt` also lists a failed `figure1` step: this librsvg version has
    no `-b` (background) option. `step2/` renders the figure without it.
* `step2/` (job 55289040): the installation block of the post as written.
  * `install_clone.log`, `install_commit.txt`: a fresh clone of the
    `kuramoto-gnn` branch of the public repository, which is at `8145167d1`.
  * `preinstalled.log`: what the environment provides beforehand, as for a
    reader who installed PyTorch first. That is PyTorch, NumPy and SciPy from
    the modules, in a new virtual environment.
  * `install_pyg.log`, `install_scipy.log`, `install_torchdiffeq.log`: the
    three `pip install` lines. All succeed.
  * `install_example.log`: the example from the clone. It downloads Cora and
    reaches 82.6% test accuracy after 200 epochs.
  * `install_where.log`: `KuramotoConv` is imported from the clone.
  * `figure1.log`: Figure 1's SVG rendered to `blog/medium/figure1.png` on the
    `blog` branch. librsvg 2.36 does not draw SVG markers, so the arrowhead
    was drawn onto the PNG afterwards, from the SVG's geometry.

User-specific paths are replaced by `$HOME`, `$SCRATCH` and `$L_SCRATCH_JOB`.
