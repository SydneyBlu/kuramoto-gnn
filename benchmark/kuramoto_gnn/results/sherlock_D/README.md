# Job D: added file

One file in this folder was added on 2026-12-10, after the job ran. It was
converted, not written by the job:

* `results/synchronization_grid025/phases_grid025.npz` (sha256
  3a568bbca34d7265cc1839644c44fc02fe9b1e3d81f346e952aef6869ba6a06a).
  `blog_figures/pt_numpy.py` converted it from the job's `trajectories.pt`:
  1,432,590 bytes, sha256
  d2a5ff522b1ff603c04351a253f1ae6e38a3f48a83cc9945d836b4e7f926d3b8, written
  2026-12-02 by `synchronization.py --grid_step 0.25` and not tracked, since
  the repository ignores `*.pt`. The conversion keeps the two plotted phase
  channels, their channel indices, the class labels and the time grid,
  without changing any value. Load it with
  `numpy.load(path, allow_pickle=False)`.

The blog's Figure 8 is drawn from it by `blog_figures/fig_phases_gif.py`
(see `blog_figures/README.md`). Every other file here is the job's own output,
with user-specific paths replaced by `$HOME` and `$SCRATCH`.
