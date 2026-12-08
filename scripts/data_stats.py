"""Quick stats on a random sample of LPBF sequence files.
Usage: python data_stats.py data/ [n_files]
"""
import sys, glob, random, os
import numpy as np, h5py

COLS = ["step_idx","total_frame","step_frame","total_time_s","step_time_s","export_dt_s",
        "step_pct","spot_mm","power_W","speed_mm_s","vec_x0","vec_y0","vec_z0",
        "vec_x1","vec_y1","vec_z1","pt_x","pt_y","pt_z","hatch_deg",
        "T_K","austenite","martensite","P_HJ","HV"]

root = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
files = glob.glob(os.path.join(root, "**", "*.h5"), recursive=True)
print(f"total files: {len(files)}")
cats = {}
for f in files:
    c = f.split(os.sep)[-3].replace("V14_Testing__", "").replace("__compressed_h5_len4sub2", "")
    cats[c] = cats.get(c, 0) + 1
print("\nfiles per test category:")
for c, k in sorted(cats.items()): print(f"  {c:28s} {k}")

random.seed(0); sample = random.sample(files, min(n, len(files)))
arrs = [h5py.File(f, "r")["data"][()] for f in sample]
lens = [a.shape[0] for a in arrs]
print(f"\nsampled {len(sample)} files; seq length min/median/max: {min(lens)}/{int(np.median(lens))}/{max(lens)}")
X = np.concatenate(arrs)
print(f"\n{'col':>3} {'name':14s} {'min':>12s} {'mean':>12s} {'max':>12s} {'n_unique':>9s}")
for i, name in enumerate(COLS):
    c = X[:, i]
    print(f"{i:>3} {name:14s} {c.min():12.4g} {c.mean():12.4g} {c.max():12.4g} {len(np.unique(c[:200000])):9d}")

dt = np.diff(arrs[0][:, 3]); print(f"\ntime step (file 0): median {np.median(dt):.3g} s, total span {arrs[0][-1,3]-arrs[0][0,3]:.3g} s")
peak = np.array([a[:, 20].max() for a in arrs]); end = np.array([a[-1, 20] for a in arrs]); hv = np.array([a[-1, 24] for a in arrs])
print(f"per-sequence peak T (K): min {peak.min():.0f} median {np.median(peak):.0f} max {peak.max():.0f}")
print(f"per-sequence final T (K): min {end.min():.0f} median {np.median(end):.0f} max {end.max():.0f}")
print(f"per-sequence final HV: min {hv.min():.0f} median {np.median(hv):.0f} max {hv.max():.0f}")
print(f"fraction of steps with laser on (power>0): {(X[:,8]>0).mean():.3f}")
