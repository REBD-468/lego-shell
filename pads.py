"""内部防晃垫块：从内壁向积木伸出，只留很小的间隙。

全部在高度图上完成：垫块处把“宽松内腔”换成“紧贴内腔”。结果仍是高度图，所以壳照样能直线取下。
顶面垫块管上下，侧面竖筋管左右前后。只选又平又厚、离突出件远的位置，再用最远点采样让它们分散。
"""
import math

import numpy as np
from scipy.ndimage import (binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter,
                           grey_dilation, grey_erosion, map_coordinates)


def disc(cells):
    r = np.arange(-cells, cells + 1)
    return np.hypot(*np.meshgrid(r, r)) <= cells + 0.3


def spread(cells, count, min_dist):
    """最远点采样：返回彼此至少相距 min_dist 格的若干格子。"""
    if len(cells) == 0:
        return cells
    first = np.argmax(np.hypot(*(cells - cells.mean(0)).T))
    chosen, d = [first], np.hypot(*(cells - cells[first]).T)
    while len(chosen) < count and d.max() >= min_dist:
        k = int(d.argmax())
        chosen.append(k)
        d = np.minimum(d, np.hypot(*(cells - cells[k]).T))
    return cells[chosen]


def flat_spots(H, thick, r, min_thick):
    """积木顶面上又平又厚、放得下半径 r 垫块的位置。"""
    H = np.where(np.isfinite(H), H, -1e3)
    span = grey_dilation(H, footprint=disc(r)) - grey_erosion(H, footprint=disc(r))
    return (span < 2.2) & (H > 1) & (thick > min_thick)            # 凸点高 1.7 mm


def column_thickness(halves):
    t = halves[0].H + halves[1].H
    return np.where(np.isfinite(t), t, 0)


def supported(halves, cfg):
    """上下两半是否都有地方放顶面垫块，用来挑分型面。"""
    t = column_thickness(halves)
    r = max(2, round(cfg["pads"]["radius"] / halves[0].grid.res))
    return all(flat_spots(h.H, t, r, 9).any() for h in halves)


def add_pads(halves, grid, limits, fragile_xy, cfg):
    """修改两半的 inner_map，返回 (顶面垫块数, 侧面竖筋数)。"""
    P, clearance, res = cfg["pads"], cfg["shell"]["clearance"], grid.res
    thick = column_thickness(halves)
    xy = np.stack(np.meshgrid(*(grid.lo[k] + np.arange(grid.n[k]) * res for k in (0, 1)), indexing="ij"), -1)
    inside = np.ones(grid.n, bool)
    for k in (0, 1):
        inside &= (xy[..., k] > limits[k][0] + P["radius"]) & (xy[..., k] < limits[k][1] - P["radius"])
    away = np.full(grid.n, np.inf)                                # 到最近突出件的水平距离
    if len(fragile_xy):
        near = np.zeros(grid.n, bool)
        ij = np.round((fragile_xy - grid.lo) / res).astype(int).clip(0, np.array(grid.n) - 1)
        near[tuple(ij.T)] = True
        away = distance_transform_edt(~near) * res
    # 条件由严到宽：垫块半径、最小厚度、离突出件的距离
    levels = [(P["radius"], 9, P["radius"] + 8), (P["radius"] * 0.7, 6, P["radius"] + 4),
              (P["radius"] * 0.5, 3, P["radius"] + 1)]
    yy, xx = np.ogrid[:grid.n[0], :grid.n[1]]
    masks = [np.zeros(grid.n, bool) for _ in halves]
    tops = 0
    sides = {}                                                    # 方向 -> [(哪一半, 候选格子)]
    for half, mask in zip(halves, masks):
        for radius, t, gap in levels:
            r = max(2, round(radius / res))
            spots = np.argwhere(flat_spots(half.H, thick, r, t) & inside & (away > gap))
            if len(spots):
                area = (half.H > 0).sum() * res * res
                picks = spread(spots, int(np.clip(area / 2500, 4, 12)), 25 / res)
                for a, b in picks:
                    mask |= (yy - a) ** 2 + (xx - b) ** 2 <= r * r
                tops += len(picks)
                break

    faces = []
    for half in halves:
        body = half.H > 0
        soft = gaussian_filter(body.astype(float), 2.5 / res)
        faces.append((body, body & ~binary_erosion(body), -np.stack(np.gradient(soft), -1)))
    for ax in (0, 1):
        for sign in (1, -1):
            for _, t, gap in levels:
                found = []
                for k, (half, (body, rim, g)) in enumerate(zip(halves, faces)):
                    facing = g[..., ax] * sign > 0.85 * np.hypot(g[..., 0], g[..., 1])
                    sturdy = grey_erosion(np.where(half.H > min(t, 6), thick, 0), footprint=disc(1)) > t
                    ok = rim & facing & inside & (away > gap) & \
                        binary_dilation(sturdy, disc(math.ceil(3 / res)))
                    found += [(k, c) for c in np.argwhere(ok)]
                if found:
                    # 两半一起挑，靠外的优先；每个方向 2~4 条
                    cells = np.array([c for _, c in found])
                    for c in spread(cells, 4 if len(cells) * res > 150 else 2, 20 / res):
                        k = next(k for k, d in found if (d == c).all())
                        sides[(k, *c)] = True
                    break
    reach = (P["radius"] + clearance) / res
    for k, a, b in sides:
        masks[k] |= ~faces[k][0] & ((yy - a) ** 2 + (xx - b) ** 2 <= reach ** 2)
    for half, mask in zip(halves, masks):
        tight = grid.dilate(half.H, math.ceil(P["gap"] / res - 1e-6) + 1, P["gap"] + res / 2)
        mask &= half.inner_map >= 0
        half.inner_map = np.where(mask, np.minimum(half.inner_map, tight), half.inner_map)
        half.pad_mask = mask
    return tops, len(sides)


def free_play(pts, halves):
    """积木在壳里沿 ±x、±y、±z 还能移动多少毫米（最多量到 8）。"""
    g = halves[0].grid
    p = pts[np.random.default_rng(0).permutation(len(pts))[:200000]]
    maps = [np.where(h.inner_map < 0, -30.0, h.inner_map) for h in halves]

    def clash(ax, d):
        q = p.copy()
        q[:, ax] += d
        for H, sign in zip(maps, (1, -1)):
            h = q[:, 2] * sign
            up = h > 0
            if (map_coordinates(H, ((q[up, :2] - g.lo) / g.res).T, order=1, cval=1e3) < h[up]).any():
                return True
        return False
    out = []
    for ax in range(3):
        for sign in (1, -1):
            lo, hi = 0.0, 8.0
            while hi - lo > 0.1:
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if clash(ax, sign * mid) else (mid, hi)
            out.append(hi)
    return out
