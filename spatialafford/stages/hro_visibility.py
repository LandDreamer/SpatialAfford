"""Vectorize the HRO per-pixel depth groups without changing their order."""

import inspect


def install(module):
    original = module._project_points_visible_stats
    source = inspect.getsource(original)
    first = source.index("    visible_orig = []")
    last = source.index("    if visible_idx.size == 0 or u_keep.size == 0:")
    replacement = """    if lin_s.size:
        starts = np.r_[0, np.flatnonzero(lin_s[1:] != lin_s[:-1]) + 1]
        group = np.cumsum(np.r_[True, lin_s[1:] != lin_s[:-1]]) - 1
        z_min = z_s[starts].astype(np.float64)
        thresholds = (z_min + z_min * float(z_band_scale) + float(z_band_bias)).astype(z_s.dtype)
        keep = z_s <= thresholds[group]
        visible_idx = np.unique(idx_s[keep].astype(np.int64, copy=False))
        u_keep = u_s[keep].astype(np.float32, copy=False)
        v_keep = v_s[keep].astype(np.float32, copy=False)
    else:
        visible_idx = np.zeros((0,), dtype=np.int64)
        u_keep = np.zeros((0,), dtype=np.float32)
        v_keep = np.zeros((0,), dtype=np.float32)
"""
    exec(
        compile(
            source[:first] + replacement + source[last:], original.__code__.co_filename, "exec"
        ),
        module.__dict__,
    )
    return original
