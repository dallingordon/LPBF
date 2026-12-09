"""Shared helpers for the laser state stored in each LPBF sequence file.
Columns: 3 total_time_s, 4 step_time_s, 6 step_pct, 8 power_W, 9 speed_mm_s,
10-12 vector start xyz, 13-15 vector end xyz (mm).
"""
import numpy as np


def segments(a):
    """Integer id per row: increments each time the scan vector (cols 10-15) changes."""
    changed = np.r_[True, np.any(np.diff(a[:, 10:16], axis=0) != 0, axis=1)]
    return np.cumsum(changed) - 1


def frac_candidates(a):
    """Two guesses at how far along the current scan vector the spot is (0..1):
    'pct'  = column 6 (step percentage), scaled to 0..1
    'time' = step_time (col 4) * speed (col 9) / vector length."""
    pct = a[:, 6].astype(float)
    if np.nanmax(np.abs(pct)) > 1.5:
        pct = pct / 100.0
    L = np.linalg.norm(a[:, 13:16] - a[:, 10:13], axis=1)
    tm = np.where(L > 0, a[:, 4] * a[:, 9] / np.where(L > 0, L, 1), np.nan)
    return {"pct": pct, "time": tm}


def score(frac, a):
    """Fraction of laser-on rows where the guess is in [0,1] and does not decrease
    within the same scan vector. 1.0 = perfectly consistent."""
    on = a[:, 8] > 0
    seg = segments(a)
    inrange = (frac >= -0.01) & (frac <= 1.01)
    same = (np.diff(seg) == 0) & on[1:] & on[:-1]
    mono = np.ones(len(a), bool); mono[1:][same] = np.diff(frac)[same] >= -1e-6
    ok = inrange & mono
    return float(ok[on].mean()) if on.any() else 0.0


def choose_frac(a, verbose=True):
    """Pick the more consistent progress guess; returns (name, frac array)."""
    c = frac_candidates(a)
    s = {k: score(v, a) for k, v in c.items()}
    best = max(s, key=s.get)
    if verbose:
        print(f"spot progress consistency: pct(col6) {s['pct']:.3f}  time*speed/len {s['time']:.3f}  -> using '{best}'")
        on = np.flatnonzero(a[:, 8] > 0)
        rows = on[np.linspace(0, len(on) - 1, 8).astype(int)] if len(on) else []
        print(f"  {'row':>6} {'seg':>5} {'col6':>9} {'pct':>7} {'time':>7}")
        seg = segments(a)
        for i in rows:
            print(f"  {i:6d} {seg[i]:5d} {a[i, 6]:9.4g} {c['pct'][i]:7.3f} {c['time'][i]:7.3f}")
    return best, np.clip(c[best], 0, 1)


def spot_xyz(a, frac):
    """Laser spot position per row: start + frac * (end - start)."""
    return a[:, 10:13] + frac[:, None] * (a[:, 13:16] - a[:, 10:13])
