"""Animate one build: every evaluation point as a 3D dot colored by temperature,
plus the laser's current scan vector, over the build's total time.
Usage: python build_gif.py <sim_folder> [out.gif] [n_frames]
Points are aligned on column 3 (total time); a point is hidden while it has no data
at that moment (e.g. before its layer exists).
"""
import sys, glob, os
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

folder = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "build.gif"
nf = int(sys.argv[3]) if len(sys.argv) > 3 else 150

files = sorted(glob.glob(os.path.join(folder, "sequence_*.h5")))
arrs = [h5py.File(f, "r")["data"][()] for f in files]
print(f"{len(arrs)} points")
xyz = np.array([a[0, 16:19] for a in arrs])
t0 = min(a[0, 3] for a in arrs); t1 = max(a[-1, 3] for a in arrs)
times = np.linspace(t0, t1, nf)

T = np.full((nf, len(arrs)), np.nan)
for j, a in enumerate(arrs):
    t = a[:, 3]; m = (times >= t[0]) & (times <= t[-1])
    T[m, j] = np.interp(times[m], t, a[:, 20])
ref = max(arrs, key=lambda a: a[-1, 3] - a[0, 3])   # longest record, for laser state
idx = np.clip(np.searchsorted(ref[:, 3], times), 0, len(ref) - 1)

vmin, vmax = np.nanmin(T), np.nanpercentile(T, 99.5)
fig = plt.figure(figsize=(7, 6)); ax = fig.add_subplot(projection="3d")
sc = ax.scatter(*xyz.T, c=np.zeros(len(xyz)), cmap="inferno", vmin=vmin, vmax=vmax, s=8)
laser, = ax.plot([], [], [], "c-", lw=3)
fig.colorbar(sc, ax=ax, shrink=0.6, label="T (K)")
ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
title = ax.set_title("")

def upd(k):
    v = T[k]; ok = ~np.isnan(v)
    sc._offsets3d = tuple(xyz[ok].T); sc.set_array(v[ok])
    r = ref[idx[k]]
    if r[8] > 0: laser.set_data_3d([r[10], r[13]], [r[11], r[14]], [r[12], r[15]])
    else: laser.set_data_3d([], [], [])
    title.set_text(f"t = {times[k]:.3f} s   P = {r[8]:.0f} W   hatch {r[19]:.0f}°")
    return sc, laser, title

FuncAnimation(fig, upd, frames=nf, interval=80).save(out, writer=PillowWriter(fps=12))
print("saved", out)
