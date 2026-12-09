"""Animate one build: every evaluation point as a 3D dot colored by temperature,
plus the laser's current scan vector and the laser spot on it, over the build's total time.
Usage: python build_gif.py <sim_folder> [out.gif] [n_frames] [--full]
--full: zoom out to the whole part (extents from the laser scan vectors), draw its
outline as a wireframe box, and show a fading trail of the last 20 scan vectors.
Points are aligned on column 3 (total time); a point is hidden while it has no data
at that moment (e.g. before its layer exists).
"""
import sys, glob, os
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from laser import choose_frac, spot_xyz

full = "--full" in sys.argv
args = [a for a in sys.argv[1:] if a != "--full"]
folder = args[0]
out = args[1] if len(args) > 1 else "build.gif"
nf = int(args[2]) if len(args) > 2 else 150
TRAIL = 20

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
_, frac = choose_frac(ref)   # prints which column gives progress along the track
spot = spot_xyz(ref, frac)

vmin, vmax = np.nanmin(T), np.nanpercentile(T, 99.5)
fig = plt.figure(figsize=(7, 6)); ax = fig.add_subplot(projection="3d")
sc = ax.scatter(*xyz.T, c=np.zeros(len(xyz)), cmap="inferno", vmin=vmin, vmax=vmax, s=8)
laser, = ax.plot([], [], [], "c-", lw=3)
dot, = ax.plot([], [], [], "o", color="lime", ms=9, mec="k", zorder=10)
fig.colorbar(sc, ax=ax, shrink=0.6, label="T (K)")
ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
title = ax.set_title("")

trail = []
if full:
    # part extents = range swept by the laser (power > 0) across all point files
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for a in arrs:
        v = a[a[:, 8] > 0][:, 10:16]
        if len(v):
            lo = np.minimum(lo, np.minimum(v[:, :3].min(0), v[:, 3:].min(0)))
            hi = np.maximum(hi, np.maximum(v[:, :3].max(0), v[:, 3:].max(0)))
    lo = np.minimum(lo, xyz.min(0)); hi = np.maximum(hi, xyz.max(0))   # keep every point inside
    lo[2] = min(lo[2], 0.0)   # assume the part starts on the build plate at z = 0
    print(f"part extents (mm): x {lo[0]:.2f}..{hi[0]:.2f}  y {lo[1]:.2f}..{hi[1]:.2f}  z {lo[2]:.2f}..{hi[2]:.2f}")
    for xs, ys, zs in [  # 12 edges of the bounding box
        *[([lo[0], hi[0]], [y, y], [z, z]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        *[([x, x], [lo[1], hi[1]], [z, z]) for x in (lo[0], hi[0]) for z in (lo[2], hi[2])],
        *[([x, x], [y, y], [lo[2], hi[2]]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]]:
        ax.plot(xs, ys, zs, color="0.6", lw=0.8)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 1e-6))
    # rows of ref where a new scan vector starts (laser on and vector changed)
    on = ref[:, 8] > 0
    changed = np.r_[True, np.any(np.diff(ref[:, 10:16], axis=0) != 0, axis=1)]
    vstart = np.flatnonzero(on & changed)
    trail = [ax.plot([], [], [], "c-", lw=1, alpha=0.05 + 0.6 * (i + 1) / TRAIL)[0] for i in range(TRAIL)]

def upd(k):
    v = T[k]; ok = ~np.isnan(v)
    sc._offsets3d = tuple(xyz[ok].T); sc.set_array(v[ok])
    r = ref[idx[k]]
    if r[8] > 0: laser.set_data_3d([r[10], r[13]], [r[11], r[14]], [r[12], r[15]])
    else: laser.set_data_3d([], [], [])
    p = spot[idx[k]]
    if r[8] > 0: dot.set_data_3d([p[0]], [p[1]], [p[2]])
    else: dot.set_data_3d([], [], [])
    if trail:  # oldest -> faintest; the newest trail line sits under the current one
        past = vstart[vstart <= idx[k]][-TRAIL:]
        for i, ln in enumerate(trail):
            j = i - (TRAIL - len(past))
            if j >= 0:
                q = ref[past[j]]; ln.set_data_3d([q[10], q[13]], [q[11], q[14]], [q[12], q[15]])
            else: ln.set_data_3d([], [], [])
    title.set_text(f"t = {times[k]:.3f} s   P = {r[8]:.0f} W   hatch {r[19]:.0f}°")
    return sc, laser, dot, title, *trail

FuncAnimation(fig, upd, frames=nf, interval=80).save(out, writer=PillowWriter(fps=12))
print("saved", out)
