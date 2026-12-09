"""Look at ONE evaluation point's record to see how the print is represented.
Usage: python inspect_point.py <sequence_XXXX.h5> [out.png]
Prints a text summary (scan vectors, layers, time steps, time gaps) and saves a
multi-panel plot over total time (col 3). Red dashed lines mark large time gaps.
"""
import sys
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from laser import segments, choose_frac, spot_xyz

path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "point.png"
a = h5py.File(path, "r")["data"][()]
t = a[:, 3]; on = a[:, 8] > 0
pt = a[0, 16:19]

# ---- text summary ----
print(f"file: {path}\nshape: {a.shape}")
print(f"point xyz (mm): {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f}   (constant: {np.allclose(a[:, 16:19], pt)})")
print(f"time span: {t[0]:.4f} .. {t[-1]:.4f} s  ({t[-1] - t[0]:.4f} s)")
dt = np.diff(t)
print(f"dt: min {dt.min():.3g}  median {np.median(dt):.3g}  max {dt.max():.3g} s   (non-increasing steps: {(dt <= 0).sum()})")
print(f"export_dt (col 5) unique values: {np.unique(a[:, 5])[:10]}")
print(f"laser on in {on.mean():.1%} of rows")
seg = segments(a)
print(f"distinct scan vectors: {len(np.unique(seg[on]))} (laser on), {seg[-1] + 1} incl. off rows")
zl = np.unique(np.round(a[on, 12], 6))
print(f"distinct layers (unique vector z): {len(zl)}   z {zl.min() if len(zl) else np.nan:.3f} .. {zl.max() if len(zl) else np.nan:.3f} mm")
if len(zl) > 1: print(f"  layer spacing (median): {np.median(np.diff(zl)) * 1000:.1f} um")
print(f"distinct hatch angles: {np.unique(a[on, 19])[:20]}")
print(f"step_idx (col 0) distinct: {len(np.unique(a[:, 0]))}   range {a[:, 0].min():.0f}..{a[:, 0].max():.0f}")
big = np.flatnonzero(dt > 10 * np.median(dt))
print(f"time gaps > 10x median dt: {len(big)}")
for i in big[:25]:
    print(f"  row {i:6d}: t {t[i]:.4f} -> {t[i + 1]:.4f}  (gap {dt[i]:.4g} s)  "
          f"layer z {a[i, 12]:.3f} -> {a[i + 1, 12]:.3f}  power {a[i, 8]:.0f} -> {a[i + 1, 8]:.0f}")
if len(big) > 25: print(f"  ... {len(big) - 25} more")

# ---- plots ----
_, frac = choose_frac(a)
dist = np.linalg.norm(spot_xyz(a, frac) - pt, axis=1)

fig, ax = plt.subplots(5, 1, figsize=(11, 13), sharex=True)
def shade(x):
    x.fill_between(t, 0, 1, where=on, transform=x.get_xaxis_transform(), color="orange", alpha=0.15, lw=0)
    for i in big: x.axvline(t[i], color="r", ls="--", lw=0.6, alpha=0.6)

ax[0].plot(t, a[:, 20], "k", lw=0.7); ax[0].set_ylabel("T (K)")
ax[0].set_title(f"point ({pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f}) mm   orange = laser on")
d = np.where(on, dist, np.nan)
ax[1].plot(t, d, "b", lw=0.7); ax[1].set_ylabel("laser spot to\npoint (mm)"); ax[1].set_yscale("log")
ax[2].plot(t, a[:, 12], "g", lw=0.9, label="scan vector z (current layer)")
ax[2].axhline(pt[2], color="k", ls=":", label="point z"); ax[2].set_ylabel("z (mm)"); ax[2].legend(fontsize=8)
ax[3].plot(t, a[:, 19], "m.", ms=1); ax[3].set_ylabel("hatch (deg)")
ax[4].plot(t, a[:, 21], label="austenite"); ax[4].plot(t, a[:, 22], label="martensite")
ax[4].set_ylabel("phase fraction"); ax[4].legend(fontsize=8, loc="upper left")
hv = ax[4].twinx(); hv.plot(t, a[:, 24], "k", lw=0.8); hv.set_ylabel("HV")
ax[4].set_xlabel("total time (s)")
for x in ax: shade(x)
fig.tight_layout(); fig.savefig(out, dpi=120)
print("saved", out)
