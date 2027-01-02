"""拼接：切缝寻优、底板错缝分块、底面蝴蝶榫、编号。

切缝位置用动态规划求全局最优：在“每块都放得进打印机”的约束下，让切缝穿过的障碍
（嵌入坑、支脚、铭牌、突出件）最少，同时块的大小尽量均匀。底板先切成行，再对每行单独求解，
上下两行的竖缝互相错开（像砌砖），比十字对缝更不容易整条折断，也更容易绕开障碍。
"""
import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType
from scipy.ndimage import distance_transform_edt, minimum_filter

GAP = 0.1                     # 每块拼接面各缩进这么多
KEY = (24.0, 12.0, 7.0, 2.6)  # 蝴蝶榫：长、两端宽、腰宽、厚
POCKET = 2.8                  # 榫槽深度


def best_cuts(cost, limit, n, uneven=1.0, mass=None, sliver=1.0, least=0.3):
    """一维最优切分。cost[i] 是在第 i 毫米处下刀的代价，返回 (总代价, n-1 个位置)；无解返回 None。

    f[k][j] = min_i f[k-1][i] + cost[j] + 段代价(i, j)，段长不超过 limit、不小于 least 倍平均长度。
    """
    size = len(cost) - 1
    if n == 1:
        return (0.0, []) if size <= limit + 1e-6 else None
    avg = size / n
    low = int(math.ceil(least * avg))
    total = np.r_[0, np.cumsum(mass)] if mass is not None else None
    f = np.full((n + 1, size + 1), np.inf)
    back = np.zeros((n + 1, size + 1), int)
    f[0, 0] = 0
    for k in range(1, n + 1):
        for j in ([size] if k == n else range(k * low, size)):
            i = np.arange(max(0, int(math.ceil(j - limit))), j - low + 1)
            if len(i) == 0:
                continue
            g = f[k - 1, i] + uneven * ((j - i - avg) / avg) ** 2
            if total is not None and total[-1] > 0:               # 含料太少的碎块
                part = (total[j] - total[i]) * n / total[-1]
                g = g + sliver * np.clip(0.35 - part, 0, None) / 0.35
            b = int(g.argmin())
            f[k, j] = g[b] + (cost[j] if k < n else 0)
            back[k, j] = i[b]
    if not np.isfinite(f[n, size]):
        return None
    cuts, j = [], size
    for k in range(n, 1, -1):
        j = back[k, j]
        cuts.append(j)
    return float(f[n, size]), cuts[::-1]


def raster(section, lo, n):
    """截面 -> 1 mm 栅格（奇偶规则）。"""
    turn = np.zeros((n[0] + 1, n[1]), np.int32)
    for ring in section.to_polygons():
        p = np.asarray(ring) - lo
        for (xa, ya), (xb, yb) in zip(p, np.roll(p, -1, 0)):
            if ya == yb:
                continue
            a, b = (ya, yb) if ya < yb else (yb, ya)
            j = np.arange(max(0, math.ceil(a - 0.5)), min(n[1] - 1, math.ceil(b - 0.5) - 1) + 1)
            if len(j) == 0:
                continue
            x = xa + (j + 0.5 - ya) * (xb - xa) / (yb - ya)
            np.add.at(turn, (np.clip(np.ceil(x - 0.5), 0, n[0]).astype(int), j), 1)
    return (np.cumsum(turn[::-1], 0)[::-1][1:] % 2).astype(bool)


@dataclass
class Tile:
    x0: float
    x1: float
    y0: float
    y1: float
    row: int
    col: int
    no: int = 0
    open: tuple = ()          # 有邻居的边：'l' 'r' 'd' 'u'


@dataclass
class Layout:
    tiles: list
    cost: float
    hit: float
    keys: list = field(default_factory=list)   # (x, y, 角度, 块a, 块b)
    loose: int = 0            # 放不下榫头的拼缝数


def layouts(weight, lo, usable, spec=None):
    """枚举行列数与方向，返回按优劣排序的 Layout。weight 是每平方毫米的切割代价，可为负（鼓励）。"""
    found = []
    for first in (1, 0):                                          # 1：先切成行；0：先切成列
        w = weight if first == 1 else weight.T                    # w[u, v]，沿 v 先切
        nu, nv = w.shape
        for lim in {(usable[0], usable[1]), (usable[1], usable[0])}:
            lu, lv = lim if first == 1 else lim[::-1]
            least_v = math.ceil(nv / lv - 1e-9)
            if spec:
                counts = [(spec[first], spec[1 - first])]
            else:
                counts = [(r, None) for r in (least_v, least_v + 1)]
            for rows, cols in counts:
                across = np.r_[w.sum(0), 0]
                got = best_cuts(across, lv, rows, 60.0)
                if got is None:
                    continue
                cost, vc = got
                edges = [0, *vc, nv]
                hit = sum(max(across[c], 0) for c in vc)
                tiles, last, ok = [], [], True
                for r in range(rows):
                    down = np.r_[w[:, edges[r]:edges[r + 1]].sum(1), 0]
                    bump = np.zeros(nu + 1)
                    for c in last:                                # 与上一行错缝
                        bump += 18 * np.exp(-((np.arange(nu + 1) - c) / 14.0) ** 2)
                    least_u = math.ceil(nu / lu - 1e-9)
                    tries = [best_cuts(down + bump, lu, k, 60.0) for k in ([cols] if cols else [least_u, least_u + 1])]
                    tries = [(t[0] + 60 * len(t[1]), t) for t in tries if t]
                    if not tries:
                        ok = False
                        break
                    c, (_, uc) = min(tries, key=lambda t: t[0])
                    cost += c
                    hit += sum(max(down[q], 0) for q in uc)
                    last = uc
                    ue = [0, *uc, nu]
                    for k in range(len(ue) - 1):
                        a = (ue[k], ue[k + 1], edges[r], edges[r + 1])
                        side = ("l" if k else "") + ("r" if k < len(ue) - 2 else "") + ("d" if r else "") + ("u" if r < rows - 1 else "")
                        if first == 0:
                            a = a[2:] + a[:2]
                            side = side.translate(str.maketrans("lrdu", "dulr"))
                        tiles.append(Tile(lo[0] + a[0], lo[0] + a[1], lo[1] + a[2], lo[1] + a[3], r, k, open=tuple(side)))
                if ok:
                    found.append(Layout(tiles, cost + 60 * rows, hit))
    for f in found:                                               # 编号：从正面看，由前到后、由左到右
        f.tiles.sort(key=lambda t: (round(t.y0, 1), round(t.x0, 1)))
        for k, t in enumerate(f.tiles):
            t.no = k + 1
    return sorted(found, key=lambda f: f.cost)


def place_keys(layout, free, lo, pitch=65.0):
    """沿每条公共边均匀布置蝴蝶榫；free 是底面允许开槽的 1 mm 栅格。"""
    ha, hb = int(KEY[0] / 2 + 2), int(KEY[1] / 2 + 2)
    room = {"v": minimum_filter(free, (2 * ha + 1, 2 * hb + 1), mode="constant", cval=0),   # 竖缝，榫沿 x
            "h": minimum_filter(free, (2 * hb + 1, 2 * ha + 1), mode="constant", cval=0)}
    link = {t.no: {t.no} for t in layout.tiles}
    used = np.zeros((0, 2))
    for s, t in itertools.combinations(layout.tiles, 2):
        for a, b in ((s, t), (t, s)):
            if abs(a.x1 - b.x0) < 0.5:
                kind, at, p, q = "v", a.x1, max(a.y0, b.y0), min(a.y1, b.y1)
            elif abs(a.y1 - b.y0) < 0.5:
                kind, at, p, q = "h", a.y1, max(a.x0, b.x0), min(a.x1, b.x1)
            else:
                continue
            if q - p < 6:
                continue
            s_ = np.arange(p + hb + 1, q - hb - 1)
            c = np.column_stack([np.full(len(s_), at), s_] if kind == "v" else [s_, np.full(len(s_), at)])
            i = np.floor(c - lo).astype(int).clip(0, np.array(free.shape) - 1)
            good = c[room[kind][tuple(i.T)]]
            live = free[tuple(i.T)].sum()                         # 拼缝的实际长度（外框可能是斜的）
            want = max(1, int(round(live / pitch)))
            put = 0
            for g in p + (np.arange(want) + 0.5) * (q - p) / want:
                if len(good) == 0:
                    break
                if len(used):
                    good = good[np.min(np.linalg.norm(good[:, None] - used[None], axis=2), axis=1) > KEY[0] + 3]
                    if len(good) == 0:
                        break
                k = good[np.argmin(np.abs(good[:, 1 if kind == "v" else 0] - g))]
                used = np.vstack([used, k])
                layout.keys.append((float(k[0]), float(k[1]), 0.0 if kind == "v" else 90.0, a.no, b.no))
                put += 1
            if put:
                both = link[a.no] | link[b.no]
                for m in both:
                    link[m] = both
            elif live > 20:
                layout.loose += 1
    return len({frozenset(v) for v in link.values()}) == 1        # 所有块是否连成一体


def bowtie(grow=0.0):
    l, w, m, _ = KEY
    c = CrossSection(np.array([(-l / 2, -w / 2), (0, -m / 2), (l / 2, -w / 2), (l / 2, w / 2), (0, m / 2), (-l / 2, w / 2)]))
    return c.offset(grow, JoinType.Miter) if grow else c


def pockets(layout, gap):
    s = bowtie(gap)
    return [s.rotate(r).extrude(POCKET + 1).translate((x, y, -1.0)) for x, y, r, *_ in layout.keys]


def key_sheet(count, usable):
    """把全部榫片排成一板（多给两片备用）。底边倒角，方便敲进槽里。"""
    body = bowtie()
    h = KEY[3]
    one = body.offset(-0.35, JoinType.Miter).extrude(0.4) + body.extrude(h - 0.4).translate((0, 0, 0.4))
    dx, dy = KEY[0] + 4, KEY[1] + 4
    nx = max(1, int((usable[0] - 4) // dx))
    return Manifold.batch_boolean([one.translate((dx * (k % nx), dy * (k // nx), 0)) for k in range(count)], OpType.Add)


SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
            "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}


def number(no, high=12.0):
    """七段数码管式的编号，不依赖字体。居中。"""
    w, t = high * 0.5, 1.3
    bars = {"a": (0, high, w, high), "g": (0, high / 2, w, high / 2), "d": (0, 0, w, 0), "f": (0, high / 2, 0, high),
            "b": (w, high / 2, w, high), "e": (0, 0, 0, high / 2), "c": (w, 0, w, high / 2)}
    text, parts = str(no), []
    for k, ch in enumerate(text):
        for s in SEGMENTS[ch]:
            x0, y0, x1, y1 = bars[s]
            x = k * (w + 3.5)
            parts.append(CrossSection.square((x1 - x0 + t, y1 - y0 + t)).translate((x + x0 - t / 2, y0 - t / 2)))
    out = CrossSection.batch_boolean(parts, OpType.Add)
    b = out.bounds()
    return out.translate((-(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2))


def label_spot(tile, free, lo, layout):
    """底面刻编号的位置：离榫槽、坑和边缘最远处。"""
    a = np.floor([tile.x0 - lo[0], tile.y0 - lo[1]]).astype(int).clip(0)
    b = np.ceil([tile.x1 - lo[0], tile.y1 - lo[1]]).astype(int)
    part = free[a[0]:b[0], a[1]:b[1]].copy()
    for x, y, r, *_ in layout.keys:
        i, j = int(x - lo[0]) - a[0], int(y - lo[1]) - a[1]
        h = (14, 8) if r == 0 else (8, 14)
        part[max(i - h[0], 0):max(i + h[0], 0), max(j - h[1], 0):max(j + h[1], 0)] = False
    d = distance_transform_edt(np.pad(part, 1))[1:-1, 1:-1]
    k = np.unravel_index(d.argmax(), d.shape)
    return (lo[0] + a[0] + k[0] + 0.5, lo[1] + a[1] + k[1] + 0.5) if d.max() > 10 else None


def joint_test(thickness, gap):
    """接头试配件：两小块加一片榫。"""
    t = max(thickness, 5.0)
    slot = bowtie(gap).extrude(POCKET + 1).translate((0, 0, -1.0))
    block = Manifold.cube((44, 24, t)).translate((-22, -12, 0)) - slot
    left, right = (block.trim_by_plane((s, 0, 0), GAP) for s in (1.0, -1.0))
    key = key_sheet(1, (100, 100)).translate((0, 24, 0))
    return Manifold.batch_boolean([left.translate((4, 0, 0)), right.translate((-4, 0, 0)), key], OpType.Add)
