"""展示底座：按模型底面自动生成贴合的支撑，再配上主题场景底板（见 themes.py）。

1. 姿态：把模型按抬头、侧倾、朝向转好。支撑有四种：直接停放、鞍座（整条贴合）、主干分枝、独立立柱。
2. 点支撑：在底面上找又平又厚、离突出件远的位置，挑三个让重心落在三角形里、且余量够大的。
3. 托爪：顶面照着底面形状做，遇到底面边缘就高出一圈挡边，倾斜时防止下滑。
4. 防碰撞：所有实体都与“模型底面以下的空间”求交，所以模型总能从上方直接放入、直接拿起。
"""
import base64
import copy
import html
import itertools
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import CrossSection, JoinType, Manifold, OpType
from scipy.ndimage import (binary_dilation, binary_opening, distance_transform_edt, grey_closing, grey_erosion,
                           grey_opening, label, minimum_filter)
from scipy.spatial import ConvexHull, QhullError, cKDTree

import decor
import lighten
import order
import split
import stability
import themes
from pads import disc, spread

HEAD = 9.0        # 托爪半径；小模型放不下时 run() 会依次改小
RES = 0.5         # 底座计算网格；模型很大时 run() 会改成 0.8
FAR = 1e4         # 上方没有积木


def rotation(pitch, roll, yaw):
    """抬头：前端（-Y）向上；侧倾：绕前后轴；朝向：绕竖直轴。单位为度。"""
    p, r, y = np.radians([-pitch, roll, yaw])
    X = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Y = np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])
    Z = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Z @ X @ Y


def centre_of_mass(pts, solid_mask):
    """积木是空心薄壁件，质量大致正比于表面积；再和实心假设对比，差值当作不确定度。"""
    cell = np.floor(pts - pts.min(0)).astype(np.int64)
    n = cell.max(0) + 1
    key = np.unique((cell[:, 0] * n[1] + cell[:, 1]) * n[2] + cell[:, 2])
    shell = np.array([(key // (n[1] * n[2])).mean(), (key // n[2] % n[1]).mean(), (key % n[2]).mean()]) + pts.min(0) + 0.5
    solid, lo, v = solid_mask
    filled = (np.argwhere(solid).mean(0) + 0.5) * v + lo
    return shell, float(np.linalg.norm((shell - filled)[:2]))


def triangle_margin(tri, p):
    """点到三角形三边的最小有符号距离，正数表示在里面。"""
    a, b, c = tri
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(cross) < 1:
        return -1e9
    out = 1e9
    for u, v in ((a, b), (b, c), (c, a)):
        e = v - u
        d = (e[0] * (p[1] - u[1]) - e[1] * (p[0] - u[0])) / np.hypot(*e)
        out = min(out, d * np.sign(cross))
    return out


class Under:
    """世界坐标里模型的底面：env(x, y) 是这一点上方积木的最低高度。"""

    def __init__(self, ls, pts, pad):
        self.grid = g = ls.Grid(pts, RES, pad)
        low = np.where(np.isfinite(g.bot), g.bot, -1e6)
        # 积木底部是空腔，先填平，免得托爪伸进空腔里
        closed = grey_closing(low, footprint=disc(round(5 / RES)))
        closed = np.where(np.isfinite(g.bot), closed, low)
        wide = g.dilate(np.where(closed < -1e5, -np.inf, closed), round(1.0 / RES), 0.01)
        self.env = np.where(wide < -1e5, FAR, -wide)
        self.solid = None                                         # 底面以下的实体，用到时再算
        self.low = None                                           # 按支杆粗细收缩后的净空，用到时再算

    def moved(self, dz):
        """整体升降 dz 后的底面，不用重新计算。"""
        new = copy.copy(self)
        new.env = np.where(self.env < FAR / 2, self.env + dz, FAR)
        new.solid = self.below().translate((0, 0, dz))
        new.low = None
        return new

    def below(self):
        if self.solid is None:
            env = np.where(self.env < FAR / 2, self.env, self.env[self.env < FAR / 2].max() + 200)
            up = 50.0 - env.min()                                 # Grid.solid 把负高度当成空，先整体抬高
            self.solid = self.grid.solid(env + up, -30.0).translate((0, 0, -up))
        return self.solid

    def index(self, xy):
        return tuple(np.round((np.asarray(xy) - self.grid.lo) / RES).astype(int).clip(0, self.grid.n - 1).T)

    def patch(self, xy, radius):
        """以 xy 为中心的方形窗口及其圆内掩码。"""
        i, j = self.index(xy)
        k = int(math.ceil(radius / RES)) + 2
        a, b = slice(max(i - k, 0), i + k + 1), slice(max(j - k, 0), j + k + 1)
        X, Y = np.meshgrid(self.grid.lo[0] + np.arange(self.grid.n[0])[a] * RES,
                           self.grid.lo[1] + np.arange(self.grid.n[1])[b] * RES, indexing="ij")
        return a, b, X - xy[0], Y - xy[1]


def candidates(ls, pts, fragile, R, shift, under, lip, downhill):
    """返回支撑点列表：dict(p=世界坐标, lip=下坡方向挡边的比例)。"""
    res = 0.8
    g = ls.Grid(pts, res, 6)
    thick = np.where(np.isfinite(g.top + g.bot), g.top + g.bot, 0)
    H = np.where(np.isfinite(g.bot), g.bot, -1e3)
    H = np.where(H > -1e3, grey_closing(H, footprint=disc(6)), H)
    xy = np.stack(np.meshgrid(*(g.lo[k] + np.arange(g.n[k]) * res for k in (0, 1)), indexing="ij"), -1)
    away = np.full(g.n, np.inf)
    if len(fragile.points):
        away = cKDTree(fragile.points).query(np.dstack([xy, -H]).reshape(-1, 3))[0].reshape(g.n)
    for radius, t, gap in ((0.45 * HEAD, 9, HEAD + 4), (0.35 * HEAD, 6, HEAD), (0.27 * HEAD, 3, 0.7 * HEAD)):
        r = max(2, round(radius / res))
        span = ls.grey_dilation(H, footprint=disc(r)) - grey_erosion(H, footprint=disc(r))
        ok = (H > -1e3) & (span < 1.0) & (thick > t) & (away > gap)
        ij = np.argwhere(ok)
        if len(ij) == 0:
            continue
        p = np.column_stack([xy[ok], -H[ok]]) @ R.T + shift
        e = under.env[under.index(p[:, :2])]
        seen = np.abs(e - p[:, 2]) < 2.0                          # 从正下方看得见，没被别的积木挡住
        ij, p = ij[seen], p[seen]
        if len(p) < 3:
            continue
        # 一部分均匀分布，一部分专挑靠近底面边缘、能做挡边的位置
        step = np.unique(np.round(p[:, :2] / 3).astype(int), axis=0, return_index=True)[1]
        p = p[step]
        score = np.array([lip_score(under, q, lip, downhill, R[:, 2]) for q in p])
        pick = spread(p[:, :2], 32, 6)
        keep = {int(np.argmin(np.hypot(*(p[:, :2] - c).T))) for c in pick}
        edge = np.flatnonzero(score > 0.12)
        if len(edge):
            for c in spread(p[edge, :2], 20, 5):
                keep.add(int(edge[np.argmin(np.hypot(*(p[edge, :2] - c).T))]))
        out = [dict(p=p[k], lip=float(score[k])) for k in sorted(keep)]
        if len(out) >= 3:
            yield out


def lip_mask(under, p, lip, normal):
    """托爪范围内：支撑平面高度，以及可以立起挡边的格子。"""
    a, b, X, Y = under.patch(p[:2], HEAD)
    env = under.env[a, b]
    inside = np.hypot(X, Y) <= HEAD
    plane = p[2] - (normal[0] * X + normal[1] * Y) / normal[2]
    wall = binary_opening(env > p[2] + lip + 0.3, disc(2)) & inside     # 挡边至少 2.5 mm 厚
    wall = binary_opening(wall, np.ones((3, 3)))
    lab, _ = label(wall)
    area = np.bincount(lab.ravel()) * RES * RES
    area[0] = 0
    return a, b, X, Y, env, inside, (area > 10)[lab], plane


def lip_score(under, p, lip, downhill, normal):
    _, _, X, Y, _, inside, wall, _ = lip_mask(under, p, lip, normal)
    if downhill is not None:
        half = X * downhill[0] + Y * downhill[1] > 0.35 * HEAD
        return (wall & half).sum() / max((inside & half).sum(), 1)
    return wall.sum() / inside.sum()


def choose(cands, com, target, tilt, room):
    """给三个支撑点的组合打分，从好到差返回：重心余量够大，其次要有挡边，最后尽量紧凑。"""
    found = []
    P = np.array([c["p"] for c in cands])
    for tri in itertools.combinations(range(len(cands)), 3):
        q = P[list(tri), :2]
        d = [np.hypot(*(q[i] - q[j])) for i, j in ((0, 1), (1, 2), (0, 2))]
        if min(d) < 2 * HEAD + 2 or np.ptp(q, axis=0).max() > room:
            continue
        m = triangle_margin(q, com)
        if m < max(2.0, 0.3 * HEAD):
            continue
        lips = sorted((cands[k]["lip"] for k in tri), reverse=True)
        score = min(m, target) / target * 3 + min(lips[0], 0.5) * (4 if tilt > 5 else 1.5) \
            + min(lips[1], 0.5) - sum(d) / 220 - (P[list(tri), 2].max() - P[:, 2].min()) / 60
        found.append((score, tri, m))
    return sorted(found, reverse=True)[:60]


def claw(under, p, lip, stem, normal):
    """托爪：顶面贴合底面，下面是 45 度锥面，打印时不需要支撑。"""
    a, b, X, Y, env, inside, wall, plane = lip_mask(under, p, lip, normal)
    top = np.where(wall, p[2] + lip, np.minimum(env, plane))
    top = grey_opening(top, footprint=disc(2))                    # 去掉细碎的尖刺，只会变低
    g = under.grid
    part = object.__new__(type(g))                                # 只取一小块网格
    part.res, part.lo, part.n = RES, np.array([g.lo[0] + a.start * RES, g.lo[1] + b.start * RES]), np.array(top.shape)
    base = p[2] - 4 - (HEAD - stem) - lip
    block = part.solid(top - base, -1.0).translate((0, 0, base))
    shape = Manifold.cylinder(HEAD - stem, stem, HEAD, 48).translate((p[0], p[1], base)) \
        + Manifold.cylinder(p[2] + lip + 2 - base - (HEAD - stem), HEAD, HEAD, 48).translate(
            (p[0], p[1], base + HEAD - stem - 0.01))
    return block ^ shape, base


def capsule(a, b, ra, rb):
    return Manifold.batch_hull([Manifold.sphere(ra, 32).translate(tuple(a)), Manifold.sphere(rb, 32).translate(tuple(b))])


def branch_plan(under, heads, com, thickness, stem):
    """主干加分枝：分枝与竖直方向不超过 48 度。放不下时返回 None，改用独立立柱。"""
    ends = np.array([[h[0][0], h[0][1], h[1] + 1.0] for h in heads])
    hub = 0.5 * ends[:, :2].mean(0) + 0.5 * com
    run = np.hypot(*(ends[:, :2] - hub).T)
    z = min(ends[:, 2] - run / math.tan(math.radians(48)))
    if z < thickness + 6:
        return None
    z = min(z, thickness + 0.55 * (ends[:, 2].min() - thickness))
    hub = np.array([*hub, z])
    if under.low is None:
        under.low = grey_erosion(under.env, footprint=disc(round((stem + 1.5) / RES)))
    low = under.low
    for e in ends:
        t = np.linspace(0, 1, 60)[:, None]
        q = hub * (1 - t) + e * t
        if (low[under.index(q[:, :2])] < q[:, 2] + stem * 0.7)[:-4].any():
            return None
    return hub, ends


# ---------------------------------------------------------------- 铭牌文字

FONTS = ["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
         "C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/PingFang.ttc",
         "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def text_section(ls, text, font_path, height, max_width):
    """把文字变成截面，左右居中、底边在 0。"""
    try:
        from fontTools.pens.basePen import BasePen
        from fontTools.ttLib import TTFont
    except ImportError:
        raise ls.UserError("铭牌文字需要先运行：pip install fonttools")
    path = next((f for f in ([font_path] if font_path else FONTS) if Path(f).is_file()), None)
    if path is None:
        raise ls.UserError("找不到可用字体，请在 config.toml 的 stand.font 里填一个 .ttf 或 .ttc 文件的路径")
    font = TTFont(path, fontNumber=0)
    glyphs, cmap = font.getGlyphSet(), font.getBestCmap()
    lost = sorted({c for c in text if ord(c) not in cmap and not c.isspace()})
    if lost:
        raise ls.UserError(f"字体 {Path(path).name} 里没有这些字：{''.join(lost)}，请换一个字体")

    class Flat(BasePen):
        def __init__(self):
            super().__init__(glyphs)
            self.rings = []

        def _moveTo(self, p):
            self.rings.append([p])

        def _lineTo(self, p):
            self.rings[-1].append(p)

        def _curveToOne(self, b, c, d):
            a = self.rings[-1][-1]
            for t in np.linspace(0, 1, 9)[1:]:
                s = 1 - t
                self.rings[-1].append(tuple(s ** 3 * a[k] + 3 * s * s * t * b[k] + 3 * s * t * t * c[k] + t ** 3 * d[k]
                                            for k in (0, 1)))

    out, x = CrossSection(), 0.0
    for ch in text:
        if ch.isspace():
            x += font["head"].unitsPerEm * 0.3
            continue
        name, pen = cmap[ord(ch)], Flat()
        glyphs[name].draw(pen)
        rings = [np.array(r, float) + [x, 0] for r in pen.rings if len(r) > 2]
        area = [0.5 * float(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1])) for r in rings]
        if rings:
            sign = np.sign(area[int(np.argmax(np.abs(area)))])
            solid = [CrossSection(r if a > 0 else r[::-1]) for r, a in zip(rings, area) if a * sign > 0]
            holes = [CrossSection(r if a > 0 else r[::-1]) for r, a in zip(rings, area) if a * sign < 0]
            glyph = CrossSection.batch_boolean(solid, OpType.Add)
            if holes:
                glyph = glyph - CrossSection.batch_boolean(holes, OpType.Add)
            out = out + glyph
        x += glyphs[name].width
    if out.is_empty():
        return out, 0.0
    a = out.bounds()
    s = min(height / (a[3] - a[1]), max_width / (a[2] - a[0]))
    out = out.translate((-(a[0] + a[2]) / 2, -a[1])).scale((s, s))
    return out, (a[3] - a[1]) * s


# ---------------------------------------------------------------- 面支撑

def hull_margin(xy, p):
    """点到一组接触点凸包边界的有符号距离，正数在里面。"""
    try:
        h = xy[ConvexHull(xy).vertices]
    except QhullError:
        return -1e9
    e = np.roll(h, -1, 0) - h
    return float(((e[:, 0] * (p[1] - h[:, 1]) - e[:, 1] * (p[0] - h[:, 0])) / np.hypot(*e.T)).min())


def clean(m, ls):
    """转成网格，并去掉布尔运算留下的微小空腔。"""
    t = ls.to_trimesh(m)
    bits = t.split(only_watertight=False)
    return trimesh.util.concatenate([b for b in bits if abs(b.volume) > 1.5]) if len(bits) > 1 else t


def cells_xy(under, mask):
    return np.argwhere(mask) * RES + under.grid.lo


def parked(under, T, com, doubt, depth):
    """停放：模型直接坐在场景面上，最低处陷进贴合的浅坑。

    起落架或轮子高低不一时，给够不着地面的几处加最高 12 mm 的贴合垫台。不稳时返回 None。
    """
    for rise in (0.0, 2.0, 4.0, 6.0, 9.0, 12.0):
        touch = under.env < T - 0.3 + rise
        lab, _ = label(touch)
        area = np.bincount(lab.ravel()) * RES * RES
        area[0] = 0
        touch = (area > 8)[lab]
        xy = cells_xy(under, touch)
        if len(xy) < 40:
            continue
        m = hull_margin(xy, com[:2])
        if m <= max(3.0, doubt):
            continue
        solids, high = [], touch & (under.env > T - 0.3)
        if rise and high.any():
            # 垫台做成杯状，比接触处大一圈
            wide = binary_dilation(high, disc(round(3.5 / RES)))
            lab, n = label(wide)
            bottom = np.array([0.0] + [under.env[(lab == k) & high].min() for k in range(1, n + 1)])[lab]
            # 杯口高出各自最低处 depth，和其它几处嵌得一样深
            top = np.where(wide, np.minimum(under.env, np.maximum(bottom + depth, T)), T - 1)
            solids = [under.grid.solid(np.maximum(top, 0), -1.0) ^ Manifold.cube((2000, 2000, 60), True).translate(
                (0, 0, T + 30 - 0.6))]
        return dict(margin=m, xy=xy, solids=solids, rise=rise)
    return None


def saddles(under, T, com, doubt, away, cap):
    """鞍座：两道横向托板，顶面整条贴着模型底面，像船台那样承托。"""
    g = under.grid
    X = g.lo[0] + np.arange(g.n[0]) * RES
    Y = g.lo[1] + np.arange(g.n[1]) * RES
    env = np.where(under.env < FAR / 2, under.env, np.nan)
    half, best = int(round(2.5 / RES)), None
    rows = []
    for j in range(half + 2, g.n[1] - half - 2, int(4 / RES)):
        band = env[:, j - half:j + half + 1]
        if np.isfinite(band).all(1).sum() < 24:
            continue
        # 贴着的一段：从最低处往上 6 mm 以内，且离突出件够远
        low = np.nanmin(np.where(away[:, j, None] > 6, band, np.nan)) if (away[:, j] > 6).any() else np.nan
        if not np.isfinite(low) or low < T + 3:
            continue
        good = np.isfinite(band).all(1) & (np.nan_to_num(band, nan=1e9).max(1) < low + 6) & (away[:, j] > 6)
        if good.sum() < 16:
            continue
        x = X[good]
        rows.append((Y[j], j, low, x.min(), x.max(), good.sum() * RES))
    for p in rows:
        for q in rows:
            if q[0] - p[0] < 20:
                continue
            xy = np.array([[p[3], p[0]], [p[4], p[0]], [q[3], q[0]], [q[4], q[0]]])
            m = hull_margin(xy, com[:2])
            if m < max(4.0, doubt):
                continue
            score = min(m, 25) / 25 * 2 + min(p[5] + q[5], 80) / 80 - (q[0] - p[0]) / 400 - abs(p[2] - q[2]) / 60
            if best is None or score > best[0]:
                best = (score, p, q, m, xy)
    if best is None:
        return None
    solids, feet = [], []
    for y, j, low, xa, xb, _ in best[1:3]:
        xa, xb = xa - 4, xb + 4
        ia, ib = (int(round((x - g.lo[0]) / RES)) for x in (xa, xb))
        ia, ib = max(ia, 0), min(ib, g.n[0] - 1)
        cols = under.env[ia:ib + 1, j - half:j + half + 1].min(1)
        top = np.minimum(cols, low + cap)
        top = np.minimum(top, grey_opening(top, size=5))
        xs = X[ia:ib + 1]
        poly = np.vstack([np.column_stack([xs, top]), [[xs[-1] + 5, T - 1], [xs[0] - 5, T - 1]]])[::-1]
        sec = CrossSection(poly)
        w, h = xs[-1] - xs[0], low - T
        if h > 14 and w > 26:                                     # 高的托板开拱洞，省料也好看
            r = min(w / 2 - 8, h - 7)
            arch = CrossSection.circle(r, 64).scale((1.0, 1.0)).translate(((xs[0] + xs[-1]) / 2, T))
            sec = sec - arch
        plate = sec.extrude(5.0).rotate((90, 0, 0)).translate((0, y + 2.5, 0))
        solids.append(plate)
        feet += [((xs[0] - 5, y), 2.5), ((xs[-1] + 5, y), 2.5)]
    return dict(solids=solids, feet=feet, margin=best[3], xy=best[4],
                at=(best[1][3] / 2 + best[1][4] / 2, best[1][0], best[1][2]))


# ---------------------------------------------------------------- 主流程

STYLES = {"auto", "parked", "saddle", "branch", "posts"}


def tile_spec(ls, text):
    """stand.tiles：auto 需要时拼接，off 不拼接，3x2 为 X 方向 3 块、Y 方向 2 块。"""
    text = str(text).strip().lower()
    if text in ("auto", "off"):
        return text
    m = re.fullmatch(r"(\d{1,2})x(\d{1,2})", text)
    if not m or not all(1 <= int(v) <= 12 for v in m.groups()):
        raise ls.UserError("底板拼接只能填 auto、off 或 3x2（X 方向 3 块、Y 方向 2 块）这种格式")
    return int(m[1]), int(m[2])


LATE = {"text", "text_height", "font", "decor", "decor_theme", "decor_mount", "margin", "strap_slots", "shape", "key_gap"}   # 不影响支撑分析的设置
SOLVED = {}


def solve(ls, cfg, usable, pts, tiling):
    """选支撑方式和嵌入深度（最费时的一步）。"""
    global RES
    S = cfg["stand"]
    pitch, roll, yaw = (float(S[k]) for k in ("pitch", "roll", "yaw"))
    R = rotation(pitch, roll, yaw).astype(np.float32)
    T0 = max(float(S["thickness"]), themes.THICKNESS.get(S["theme"], 5.0 if S["theme"] != "plain" else 0))
    fragile = lighten.Fragile(pts, cfg["lighten"]["fragile_thickness"], cfg["lighten"]["fragile_reach"])
    com0, doubt = centre_of_mass(pts, (fragile.solid, fragile.lo, fragile.v))
    tilt = math.degrees(math.acos(min(1, R[2, 2])))
    turned = (pts @ R.T).astype(np.float32)
    span = np.ptp(turned[:, :2], axis=0)
    RES = 0.8 if span.prod() > 2.2e5 else 0.5
    scene_size = span * float(S["scene_scale"]) if S["theme"] != "plain" else span * float(S["base_scale"])
    expect = False
    if tiling != "off" and (tiling != "auto" or not ls.fits((*(scene_size + 10), 1), usable)):
        expect = True
        T0 = max(T0, 6.0)                                         # 拼接时底面要开榫槽，底板加厚
    floor = turned[:, 2].min()

    shift0 = np.array([0, 0, -floor], np.float32)                             # 模型最低点在 z = 0
    under0 = Under(ls, (turned + shift0).astype(np.float32), 14)
    tree = cKDTree((turned + shift0)[np.random.default_rng(0).permutation(len(turned))[:700000]])
    weak = cKDTree(fragile.points @ R.T + shift0) if len(fragile.points) else None
    mu, goal = float(S["friction"]), float(S["stable_angle"])
    fixed = float(S["embed"])
    if not 0 <= fixed <= 20 or not 0.05 <= mu <= 1 or not 5 <= goal <= 45:
        raise ls.UserError("嵌入深度要在 0 到 20 mm 之间，摩擦系数 0.05 到 1，目标倾斜角 5 到 45 度")
    memo = {}

    def attempt(style, depth, choice=0):
        """按给定支撑方式和嵌入深度做一版支撑，并分析稳定性。做不出来时返回 None。"""
        base = T0
        if style == "parked":                                     # 整片平底要拼接时，坑底留够榫槽的厚度
            broad = expect and (under0.env < depth).sum() * RES * RES > 0.35 * span.prod()
            base = max(T0, depth + (split.POCKET + 1.8 if broad else 2.4))
        rise = base - depth if style == "parked" else base + float(S["lift"])
        under, com = under0.moved(rise), R @ com0 + shift0 + [0, 0, rise]
        got = dict(style=style, depth=depth, T=base, rise=rise, under=under, com=com, claws=[], plan=None, feet=[])
        if style == "parked":
            sup = parked(under, base, com, doubt, depth)
            if not sup:
                return None
            got.update(support=sup, solids=sup["solids"])
            q = sup["xy"]
            deck = Manifold.cube((*(np.ptp(q, axis=0) + 16), base)).translate((*(q.min(0) - 8), 0.0))
            body = Manifold.batch_boolean([deck, *sup["solids"]], OpType.Add)
        elif style == "saddle":
            away = np.full(under.grid.n, np.inf)
            if len(fragile.points):
                near = np.zeros(under.grid.n, bool)
                near[under.index((fragile.points @ R.T)[:, :2])] = True
                away = distance_transform_edt(~near) * RES
            sup = saddles(under, base, com, doubt, away, depth)
            if not sup:
                return None
            got.update(support=sup, solids=sup["solids"], feet=sup["feet"])
            body = Manifold.batch_boolean(sup["solids"], OpType.Add)
        else:
            if "points" not in memo:
                memo["points"] = pick_points(ls, pts, fragile, R, shift0 + [0, 0, rise], under, com, doubt, tilt,
                                             base, style, min(usable[:2]) - 36 if tiling == "off" else 1e9, mu)
            options, lip = memo["points"]
            if choice >= len(options):
                return None
            claws, margin = options[choice]
            got["style"], got["solids"], got["feet"], got["support"], got["claws"], got["plan"], _ = \
                point_support(under, claws, margin, lip + depth, R, com, base, style)
            got["lip"] = lip + depth
            body = Manifold.batch_boolean(got["solids"], OpType.Add)
        body ^= under.below()
        if body.is_empty():
            return None
        mesh = ls.to_trimesh(body)
        mesh.apply_translation((0, 0, -rise))                     # 接触分析在模型坐标里做，近邻树只建一次
        touch = stability.contacts(mesh, tree, weak)
        got["angles"] = stability.profile(touch, com - [0, 0, rise], doubt, mu)
        got["safe"] = float(got["angles"][2].min())
        got["walls"] = len(touch[2])
        return got

    def deepen(style):
        """从浅到深试嵌入深度，取达到目标的最浅一档；都达不到就取最稳的，但不为一两度多挖。"""
        if style in ("parked", "saddle"):                          # 3.2 mm 是一块薄板的厚度
            deep = (3.2, 4.8, 6.4, 8.0, 9.6) if style == "parked" else (7.0, 9.6, 12.0)
            most = max(deep[0], 0.15 * np.ptp(turned[:, 2]))
            steps = [(fixed, 0)] if fixed else [(d, 0) for d in deep if d <= most or style == "saddle"]
        else:                                                     # 托爪：先换位置，再加高挡边
            steps = [(fixed, k) for k in range(4)] if fixed else [(d, k) for d in (0.0, 2.0, 4.0) for k in range(4)]
        tries = []
        for d, k in steps:
            got = attempt(style, d, k)
            if got:
                tries.append(got)
                if got["safe"] >= goal:
                    return got, tries
        if not tries:
            return None, []
        top = max(t["safe"] for t in tries)
        return next(t for t in tries if t["safe"] >= top - 1.0), tries

    want_style, best, tries = S["style"], None, []
    if want_style == "auto":
        for st in (("parked", "saddle") if tilt < 2 else ()):
            best, tries = deepen(st)
            if best and best["safe"] > 0:
                break
            best = None
    elif want_style in ("parked", "saddle"):
        best, tries = deepen(want_style)
        if not best:
            raise ls.UserError("这个姿态下模型自己放不稳，不能直接停放。请改用鞍座、主干分枝或自动。" if want_style == "parked" else
                               "底面不适合做鞍座：找不到两段能整条贴合、又避开突出件的位置。\n请改用自动或独立立柱，或提高离台高度。")
    if best is None:
        best, tries = deepen(want_style if want_style != "parked" else "auto")
        if best is None:
            raise ls.UserError("支架被模型挡断了，请提高离台高度或减小倾角。")
    return R, fragile, com0, doubt, turned, shift0, best, tries


def run(cfg, ls, usable, loaded=None):
    global RES, HEAD
    S = cfg["stand"]
    tiling = tile_spec(ls, S["tiles"])
    pitch, roll, yaw = (float(S[k]) for k in ("pitch", "roll", "yaw"))
    if abs(pitch) > 45 or abs(roll) > 30:
        raise ls.UserError("抬头角度最多 45 度，侧倾最多 30 度")
    if not 5 <= S["lift"] <= 200:
        raise ls.UserError("离台高度要在 5 到 200 mm 之间")
    if S["shape"] not in ("rect", "ellipse") or S["style"] not in STYLES:
        raise ls.UserError(f"stand.shape 只能是 rect 或 ellipse，stand.style 只能是 {'、'.join(sorted(STYLES))}")
    if S["theme"] not in themes.NAMES:
        raise ls.UserError(f"stand.theme 只能是 {'、'.join(themes.NAMES)}")
    try:
        wanted = decor.parse(S["decor"])
        look = decor.theme_of(S["decor_theme"], S["theme"])
    except decor.DecorError as e:
        raise ls.UserError(str(e))
    if S["decor_mount"] not in decor.MOUNTS:
        raise ls.UserError(f"stand.decor_mount 只能是 {'、'.join(decor.MOUNTS)}")
    if not 0 <= float(S["margin"]) <= 150:
        raise ls.UserError("四周加宽要在 0 到 150 mm 之间")
    path, pts0, (tris, rgb) = loaded or ls.load(cfg)
    pts = pts0
    mid = (pts.min(0) + pts.max(0)) / 2
    pts, tris = pts - mid, tris - mid
    size = np.ptp(pts, axis=0)
    print(f"        {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm")

    key = (id(pts0), tiling, tuple(usable), repr({k: S[k] for k in sorted(S) if k not in LATE}),
           repr(cfg["lighten"]["fragile_thickness"]), repr(cfg["lighten"]["fragile_reach"]))
    if SOLVED.get("key") != key:                                  # 只改装饰、铭牌时不用重新分析支撑
        SOLVED.clear()
        SOLVED.update(key=key, keep=pts0, value=solve(ls, cfg, usable, pts, tiling), res=RES, head=HEAD)
    RES, HEAD = SOLVED["res"], SOLVED["head"]
    R, fragile, com0, doubt, turned, shift0, best, tries = SOLVED["value"]
    goal = float(S["stable_angle"])
    style, solids, feet, support = best["style"], best["solids"], best["feet"], best["support"]
    claws, under, com, T = best["claws"], best["under"], best["com"], best["T"]
    depth, safe = best["depth"], best["safe"]
    shift = shift0 + [0, 0, best["rise"]]
    world = (turned + shift).astype(np.float32)
    lift = -depth if style == "parked" else float(S["lift"])
    has_lip = best["walls"] > 0
    margin = support["margin"]
    where = f"嵌入底座 {depth:g} mm" if style == "parked" else f"最低处离底板 {lift:g} mm"
    print(f"姿态    抬头 {pitch:g}°、侧倾 {roll:g}°、朝向 {yaw:g}°，{where}")

    # 底板大小：罩住支脚，保证倾倒角；场景底板再大一些，衬得住模型
    need = com[2] * math.tan(math.radians(S["min_tip_angle"])) + doubt
    if style == "parked":
        xy = support["xy"]
        foot = np.array([[*xy.min(0), *xy.max(0)]])
    else:
        foot = np.array([[q[0] - r, q[1] - r, q[0] + r, q[1] + r] for q, r in feet])
    scene = S["theme"] != "plain" or style == "parked"
    want = (S["scene_scale"] if scene else S["base_scale"]) * np.ptp(world[:, :2], axis=0) / 2 \
        + (12 if S["theme"] != "plain" else 0)                    # 小模型四周也留出场景
    ell = 1.42 if S["shape"] == "ellipse" and S["theme"] == "plain" else 1.12 if S["theme"] in ("spaceport", "carrier", "moon") else 1.0
    text = str(S["text"]).strip()
    strap = 11.0 if S["strap_slots"] else 0.0
    wide = float(S["margin"])
    mid2 = (world[:, :2].min(0) + world[:, :2].max(0)) / 2 if scene else com[:2]
    x0 = min(mid2[0] - want[0], com[0] - need, foot[:, 0].min() - 6) - strap
    x1 = max(mid2[0] + want[0], com[0] + need, foot[:, 2].max() + 6) + strap
    y0 = min(mid2[1] - want[1], com[1] - need, foot[:, 1].min() - 6)
    y1 = max(mid2[1] + want[1], com[1] + need, foot[:, 3].max() + 6)
    if text:
        y0 = min(y0, foot[:, 1].min() - S["text_height"] - 9)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, x1, y0, y1 = cx + (x0 - cx) * ell, cx + (x1 - cx) * ell, cy + (y0 - cy) * ell, cy + (y1 - cy) * ell
    x0, x1, y0, y1 = x0 - wide, x1 + wide, y0 - wide, y1 + wide
    cut, tiled = False, isinstance(tiling, tuple) and tiling != (1, 1)
    if not tiled and not ls.fits((x1 - x0, y1 - y0, 1), usable):
        long, short = max(usable[:2]) - 0.2, min(usable[:2]) - 0.2
        lim = (long, short) if x1 - x0 > y1 - y0 else (short, long)
        box = [[x0, x1], [y0, y1]]
        reach = [(foot[:, k].min() - 4, foot[:, k + 2].max() + 4) for k in (0, 1)]
        room = all(q - p <= lim[k] for k, (p, q) in enumerate(reach))
        slight = all(q - p <= 1.1 * lim[k] for k, (p, q) in enumerate(box))
        if tiling == "auto" and not (room and slight):
            tiled = True                                          # 只超出一成以内就缩一点，否则拼接
        elif not room:
            raise ls.UserError("支撑范围超出打印机尺寸。请把底板拼接设为 auto，或换更大的打印机。")
        else:
            for k in (0, 1):
                a, b = box[k]
                if b - a > lim[k]:
                    cut = True
                    fa, fb = reach[k]
                    c = min(max((a + b) / 2, fb - lim[k] / 2), fa + lim[k] / 2)
                    box[k] = [c - lim[k] / 2, c + lim[k] / 2]
            (x0, x1), (y0, y1) = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = (x1 - x0) / 2, (y1 - y0) / 2
    theme = themes.build(S["theme"], a, b, S["shape"])
    # 异形外框可能切到支脚，切到就退回圆角矩形
    corner = np.array([[q[i], q[k]] for q in foot for i in (0, 2) for k in (1, 3)]) - [cx, cy]
    if min(edge_distance(theme["outline"], c) for c in corner) < 1.5 and not (S["theme"] == "plain" and S["shape"] == "ellipse"):
        theme["outline"] = themes.rounded(a, b, 6)

    label, box = CrossSection(), CrossSection()
    if text:
        room = 2 * a * (0.62 if S["theme"] in ("spaceport", "carrier", "moon") or S["shape"] == "ellipse" else 0.86) - 8
        sec, high = text_section(ls, text, S["font"], S["text_height"], room)
        up = 4.5 if S["shape"] == "rect" or S["theme"] != "plain" else 0.12 * b + 3
        label = sec.translate((0, -b + up + (3 if S["theme"] == "moon" else 0)))
        q = label.bounds()
        box = themes.rect(q[0] - 2.5, q[1] - 2, q[2] + 2.5, q[3] + 2)

    def ground(relief, top):
        """起伏地面；支撑点和铭牌附近压平。"""
        res = 0.8
        part = object.__new__(type(under.grid))
        part.res, part.lo = res, np.array([-a - 2, -b - 2])
        part.n = np.ceil(2 * np.array([a + 2, b + 2]) / res).astype(int) + 1
        X, Y = np.meshgrid(*(part.lo[k] + np.arange(part.n[k]) * res for k in (0, 1)), indexing="ij")
        flat = np.zeros(part.n, bool)
        if style == "parked":
            q = support["xy"] - [cx, cy]
            flat[tuple(np.round((q - part.lo) / res).astype(int).clip(0, part.n - 1).T)] = True
        else:
            for p, r in feet:
                flat |= np.hypot(X - p[0] + cx, Y - p[1] + cy) < r
        if text:
            q = box.bounds()
            flat |= (X > q[0]) & (X < q[2]) & (Y > q[1]) & (Y < q[3])
        d = distance_transform_edt(~flat) * res if flat.any() else np.full(part.n, 99.0)
        # 海面让水贴着船身，只在铭牌处压平
        mix = np.clip((d - 2) / 8, 0, 1)
        H = np.clip(relief(X, Y), -(top - (4.8 if tiled else 3.0)), 6) * mix
        return part.solid(top + H, -1.0).trim_by_plane((0, 0, 1), 0)

    ground_body, marks = themes.solidify(theme, T, box, ground)
    move = (cx, cy, 0)
    plate = ground_body.translate(move)
    marks = marks.translate(move)
    if strap:
        slots = [themes.rect(x - 2, cy - 11, x + 2, cy + 11).extrude(60).translate((0, 0, -1))
                 for x in (x0 + 8, x1 - 8)]
        slots = Manifold.batch_boolean(slots, OpType.Add)
        plate, marks = plate - slots, marks - slots
    # 与模型底面以下的空间求交，保证绝不碰撞；停放时轮子的浅坑也由此得到
    space = under_space(under, (x0, y0, x1, y1))
    plate_in, solids = plate ^ space, [m ^ space for m in solids]
    before = plate.slice(1.0).area()
    body = Manifold.batch_boolean([plate_in, *solids], OpType.Add)
    if body.slice(1.0).area() < 0.995 * before:
        raise RuntimeError("内部错误：嵌入坑把底板挖穿了")
    parts = [q for q in body.decompose() if q.volume() > 30]
    big = max(parts, key=lambda q: q.volume())
    if any(q.volume() > 300 for q in parts if q is not big):
        raise ls.UserError("支架被模型挡断了，请提高离台高度或减小倾角。")
    body = big.simplify(0.01)
    if not marks.is_empty():
        marks = (marks ^ space) - body
        bits = [q for q in marks.decompose() if q.volume() > 0.6]
        marks = Manifold.batch_boolean(bits, OpType.Add) if bits else Manifold()
    if text:
        marks = marks + label.extrude(themes.MARK).translate((cx, cy, T))
    # 标线往下扎一点，与底板连成一体
    whole = body
    if not marks.is_empty():
        whole = (body + marks.translate((0, 0, -0.1)) + marks).simplify(0.01)
        whole = max(whole.decompose(), key=lambda q: q.volume())

    extras, edit = place_decor(wanted, T, space, theme["outline"].translate((cx, cy)), box.translate((cx, cy)) if text else None,
                               under, warn := [])
    extras, plugs = (sockets(extras, body, solids, space, theme["outline"].translate((cx, cy)), box.translate((cx, cy)) if text else None,
                             T, warn) if S["decor_mount"] == "plug" else (extras, []))
    holes = Manifold.batch_boolean([h for *_, h in plugs], OpType.Add) if plugs else None
    if plugs:
        sheets = prop_sheets(ls, plugs, usable)
    if plugs and not tiled:
        whole, body, marks = (m if m.is_empty() else m - holes for m in (whole, body, marks))
    if extras and not tiled:
        whole = Manifold.batch_boolean([whole, *(m for _, m in extras)], OpType.Add).simplify(0.01)
        whole = max(whole.decompose(), key=lambda q: q.volume())

    mesh = clean(whole, ls)
    if not mesh.is_watertight:
        raise RuntimeError("底座不是封闭网格")
    if not tiled and not ls.fits(mesh.extents, usable):
        raise ls.UserError(f"底座 {mesh.extents[0]:.0f}x{mesh.extents[1]:.0f}x{mesh.extents[2]:.0f} mm，超出打印机可用尺寸。")
    pieces = None
    if tiled:
        pieces = cut_tiles(ls, usable, tiling, plate_in, solids, marks, body, under, theme, (cx, cy), T, style, foot, feet,
                           box if text else None, float(S["key_gap"]), extras, space, holes)
    edge = edge_distance(theme["outline"], com[:2] - [cx, cy])
    tip = math.degrees(math.atan2(max(edge - doubt, 0), max(com[2], 1)))
    hug = {"parked": f"停放，底部嵌入 {depth:g} mm" + ("，够不着的几处加了杯状垫台" if support.get("solids") else ""),
           "saddle": f"鞍座，两道托板整条贴合，挡边高 {depth:g} mm",
           "branch": f"主干分枝，3 个托爪，挡边高 {best.get('lip', 0):.1f} mm",
           "posts": f"独立立柱，3 个托爪，挡边高 {best.get('lip', 0):.1f} mm"}[style]
    t, nominal, careful = best["angles"]
    worst = int(careful.argmin())
    side = ["右", "右后", "后", "左后", "左", "左前", "前", "右前"][int(round(t[worst] / (math.pi / 4))) % 8]
    print(f"主题    {themes.NAMES[S['theme']]}")
    print(f"支撑    {hug}" + ("" if has_lip else "，没有可用的侧向挡边"))
    if len(tries) > 1:
        shown = tries if style in ("parked", "saddle") else sorted(
            {x["lip"]: max((y for y in tries if y["lip"] == x["lip"]), key=lambda y: y["safe"]) for x in tries}.values(),
            key=lambda x: x["lip"])
        print("嵌入    " + "，".join(f"{x.get('lip', x['depth']):.1f} mm → {max(x['safe'], 0):.0f}°" for x in shown)
              + f"（目标 {goal:g}°）")
    print(f"稳定性  模型在底座上能承受约 {max(safe, 0):.0f}° 倾斜（保守值；名义值 {max(nominal.min(), 0):.0f}°），"
          f"相当于 {math.tan(math.radians(max(safe, 0))):.2f} g 侧推，最弱方向：{side}")
    print(f"        连同底座一起倾倒约 {tip:.0f}°")
    if extras:
        print(f"装饰    {len(extras)} 件和底板一体" if plugs else f"装饰    {len(extras)} 件")
    if plugs:
        print(f"插件    {len(plugs)} 件单独打印，插进底板上 {decor.SINK + 0.1:.1f} mm 深的插座")
    if pieces:
        lay = pieces["layout"]
        held = math.degrees(math.atan2(max(hull_margin(pieces["hull"], com[:2]) - doubt, 0), max(com[2], 1)))
        shape = "x".join(str(v) for v in pieces["grid"]) if pieces["grid"] else f"{max(t.row for t in lay.tiles) + 1} 行"
        print(f"拼接    {len(lay.tiles)} 块（{shape}），{len(lay.keys)} 片蝴蝶榫藏在底面")
        print("        切缝" + (("避开了铭牌；模型底面整片贴合，切缝从下面穿过不影响承托" if pieces["broad"] else "避开了所有支撑、嵌入坑和铭牌") if pieces["hit"] < 3 else f"有约 {pieces['hit']:.0f} mm 穿过支撑、嵌入坑或铭牌"))
        print(f"        接头完全不粘时，整体倾倒约 {min(held, tip):.0f}°；粘牢后约 {tip:.0f}°")
        if not pieces["joined"] or lay.loose:
            warn.append("有拼缝放不下榫片，请把这些边直接涂胶粘接。")
        if held < 0.6 * tip and held < S["min_tip_angle"]:
            warn.append("这个底座的稳定性依赖接头，榫片和拼缝必须涂胶。")
    if safe < 0:
        warn.append("保守估算下模型可能放不稳，请减小倾角或换支撑方式。")
    elif safe < goal - 0.5:
        flat = style == "parked" and len(tries) > 1 and max(x["safe"] for x in tries) < goal
        warn.append(f"没达到目标的 {goal:g}°，最弱方向是{side}侧。" + (
            "模型太高、重心太高，再嵌深也帮助不大，建议靠墙摆放，或用蓝丁胶把脚粘在坑里。" if flat else
            "可以加大嵌入深度、减小倾角，或在接触面贴防滑胶垫。"))
    if tip < S["min_tip_angle"] - 1:
        warn.append("底板受打印机尺寸限制，偏小，请加配重或粘在台面上。")
    if cut and scene:
        warn.append("场景底板已按打印机尺寸缩小，模型边缘会伸出底板。")
    for w in warn:
        print(f"注意    {w}")

    # 输出
    tag = re.sub(r"[^\w-]+", "_", path.name.split(".")[0])
    out = Path(cfg["output"]["dir"]) / f"{tag}-stand"
    (out / "fit_test").mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.stl"):
        old.unlink()
    for old in (*(out / "fit_test").glob("*.stl"), *(out / "props").glob("*.stl")):
        old.unlink()
    home = -np.r_[mesh.bounds.mean(0)[:2], mesh.bounds[0, 2]]

    def save(m, name):
        t = clean(m, ls) if m is not marks else ls.to_trimesh(m)
        t.apply_translation(home)
        t.export(out / name)
        return t
    rho = cfg["output"]["density"]
    info = dict(T=T, tip=tip, safe=max(safe, 0), rows=[], keys=0, marks=[])
    rise = np.array([0, 0, -0.6 * (com[2] + max(lift, 20))])
    tint = [np.clip(np.array(theme["base"]) * k, 0, 255).astype(int).tolist() for k in (1.0, 0.93)]
    shells, colours, grams, drawn = [], [], 0.0, []

    def weigh(t):
        """20% 填充、约 0.8 mm 外壳的估计克重。"""
        skin = min(t.area * 0.8 / 1000, t.volume / 1000)
        return (skin + 0.2 * (t.volume / 1000 - skin)) * rho
    if pieces:
        (out / "color").mkdir(exist_ok=True)
        for old in (out / "color").glob("*.stl"):
            old.unlink()
        files = []
        for t, full, base, line, more in pieces["parts"]:
            g = clean(full, ls)
            if not g.is_watertight:
                raise RuntimeError(f"第 {t.no} 块不是封闭网格")
            if not ls.fits(g.extents, usable):
                raise ls.UserError(f"第 {t.no} 块 {g.extents.round()} 超出打印机，请增加拼接份数。")
            home = -np.r_[g.bounds.mean(0)[:2], g.bounds[0, 2]]
            name = f"tile_{t.no:02d}"
            g.apply_translation(home)
            g.export(out / f"{name}.stl")
            files.append(f"{name}.stl")
            w = weigh(g)
            grams += w
            info["rows"].append(dict(no=t.no, file=f"{name}.stl", x=g.extents[0], y=g.extents[1], z=g.extents[2],
                                     cm3=g.volume / 1000, count=1))
            out_of = np.array([(t.x0 + t.x1) / 2 - cx, (t.y0 + t.y1) / 2 - cy, 0]) * 0.22
            away = rise + out_of
            b3 = ls.to_trimesh(base)
            shells.append([name, "upper", b3, w, away])
            colours.append(tint[(t.row + t.col) % 2])
            far = b3.copy()
            far.apply_translation(out_of)
            drawn.append((far, colours[-1]))
            info["marks"].append((t.no, far))
            layers = ([("marks", line, theme["mark"])] if not line.is_empty() else []) + [(g, m, look["colours"][g]) for g, m in more.items()]
            for kind, m, c in ([("base", base, None)] if layers else []) + layers:
                q = ls.to_trimesh(m)
                q.apply_translation(home)
                q.export(out / "color" / f"{name}_{kind}.stl")
                files.append(f"color/{name}_{kind}.stl")
                if c is None:
                    continue
                b3 = ls.to_trimesh(m)
                shells.append([f"{name}_{kind}", "upper", b3, 0, away])
                colours.append(list(c))
                far = b3.copy()
                far.apply_translation(out_of)
                drawn.append((far, c))
        info["keys"] = len(pieces["layout"].keys)
        if info["keys"]:
            sheet = ls.to_trimesh(split.key_sheet(info["keys"] + 2, usable))
            sheet.apply_translation(-np.r_[sheet.bounds.mean(0)[:2], 0])
            sheet.export(out / "keys.stl")
            files.append("keys.stl")
            info["rows"].append(dict(no="榫", file="keys.stl", x=sheet.extents[0], y=sheet.extents[1], z=sheet.extents[2],
                                     cm3=sheet.volume / 1000, count=1))
            grams += sheet.volume / 1000 * rho
            ls.to_trimesh(split.joint_test(T, float(S["key_gap"]))).export(out / "fit_test" / "joint.stl")
        volume = sum(r["cm3"] for r in info["rows"])
    else:
        flat = save(whole, "stand.stl")
        files = ["stand.stl"]
        if not marks.is_empty():                                  # 多色打印：两个文件坐标一致，叠在一起用
            save(body, "color_base.stl")
            save(marks, "color_marks.stl")
            files += ["color_base.stl", "color_marks.stl"]
        grams, volume = weigh(flat), flat.volume / 1000
        info["rows"].append(dict(no=1, file="stand.stl", x=flat.extents[0], y=flat.extents[1], z=flat.extents[2], cm3=volume, count=1))
        groups = grouped(extras, body)
        for g, m in groups.items():
            save(m, f"color_{g}.stl")
            files.append(f"color_{g}.stl")
        if groups and "color_base.stl" not in files:
            save(body, "color_base.stl")
            files.append("color_base.stl")
        for m, name, c in ((body, "stand", theme["base"]), (marks, "marks", theme["mark"]),
                           *((m, g, look["colours"][g]) for g, m in groups.items())):
            if not m.is_empty():
                q = ls.to_trimesh(m)
                shells.append([name, "upper", q, grams if name == "stand" else 0, rise])
                colours.append(list(c))
                drawn.append((q, c))
    if plugs:                                                     # 插装摆件：按颜色排成几盘，另给每种一个单件
        for g, n, sheet, count in sheets:
            name = f"props_{g}{'' if n == 1 else f'_{n}'}.stl"
            sheet = ls.to_trimesh(sheet)
            sheet.export(out / name)
            files.append(name)
            info["rows"].append(dict(no="摆件", file=name, x=sheet.extents[0], y=sheet.extents[1], z=sheet.extents[2],
                                     cm3=sheet.volume / 1000, count=1))
            grams += weigh(sheet)
            volume += sheet.volume / 1000
        (out / "props").mkdir(exist_ok=True)
        for (kind, size), d in {(d["type"], d["s"]): d for d, *_ in plugs}.items():
            name = f"props/{kind}{'' if size == 1 else f'_{size * 100:.0f}'}.stl"
            ls.to_trimesh(decor.loose(d)[0].translate((0, 0, decor.SINK))).export(out / name)
            files.append(name)
        for g in decor.GROUPS:
            m = [m for d, m, _ in plugs if decor.group(d) == g]
            if m:
                q = ls.to_trimesh(Manifold.batch_boolean(m, OpType.Add))
                shells.append([f"props_{g}", "upper", q, 0, rise + [0, 0, 60]])
                colours.append(list(look["colours"][g]))
                drawn.append((q, look["colours"][g]))
        names = {}
        for d, *_ in plugs:
            names[decor.name(d)] = names.get(decor.name(d), 0) + 1
        info["plugs"] = "、".join(f"{k} {v} 件" for k, v in names.items())
        small = min((d for d, *_ in plugs), key=lambda d: decor.loose(d)[1].area())
        puck, pad = decor.loose(small)
        w = float(np.ptp(np.vstack(pad.to_polygons()), axis=0).max()) + 8
        block = Manifold.cube((w, w, 4.0)).translate((-w / 2, -w / 2, 0)) - pad.offset(decor.SEAT, JoinType.Round).extrude(9).translate((0, 0, 1.9))
        ls.to_trimesh(block + puck.translate((w + 4, 0, decor.SINK))).export(out / "fit_test" / "socket.stl")
    # 试配件：截下一处接触面
    if style == "parked":
        q = support["xy"]
        c = q[np.argmax(np.hypot(*(q - com[:2]).T))]
        near = q[np.hypot(*(q - c).T) < 12]
        at = (*near.mean(0), T)
        block = Manifold.cube((36, 36, 40), True).translate((at[0], at[1], 20.0))
    elif style == "saddle":
        at = support["at"]
        block = Manifold.cube((44, 12, 30), True).translate((at[0], at[1], at[2] + 9))
    else:
        c = max(claws, key=lambda c: c["lip"])["p"]
        block = Manifold.cylinder(60, HEAD + 0.5, HEAD + 0.5, 48).translate((c[0], c[1], c[2] - 5))
    piece = whole ^ block
    test = ls.to_trimesh(max(piece.decompose(), key=lambda q: q.volume()))
    test.apply_translation(-np.r_[test.bounds.mean(0)[:2], test.bounds[0, 2]])
    test.export(out / "fit_test" / "contact.stl")
    print(f"\n底座    {mesh.extents[0]:.0f} x {mesh.extents[1]:.0f} x {mesh.extents[2]:.0f} mm，"
          f"20% 填充约 {grams:.0f} g，实心约 {volume * rho:.0f} g")
    if pieces:
        for r in info["rows"]:
            print(f"  {r['file']:14s} {r['x']:4.0f} x {r['y']:4.0f} x {r['z']:4.0f} mm")
    view = (tris @ R.T + shift).astype(np.float32)
    data = ls.view_data(tag, (view, rgb), shells, grams=grams, hot=fragile.contains(tris.mean(1)),
                        colours=colours)
    data["edit"] = edit
    data.update(kind="stand", note=f"模型在底座上能承受约 {max(safe, 0):.0f}° 倾斜，连同底座约 {tip:.0f}°", warn=warn,
                stability=dict(safe=np.maximum(careful, 0).round(1).tolist(), nominal=np.maximum(nominal, 0).round(1).tolist(),
                               goal=goal))
    (out / "preview.html").write_text(ls.viewer_page(data), "utf-8")
    package(out, tag, drawn, theme, files, info, cfg)
    print(f"已写入 {out}/：{'tile_*.stl 是各块底板' if pieces else 'stand.stl 是底座'}，preview.html 看效果，order.zip 发给代打商家")
    return dict(view=data, out=out, mesh=mesh, world=world, com=com, margin=margin, tip=tip, style=style,
                under=under, support=support, claws=claws, safe=safe, depth=depth, tries=tries, best=best, pieces=pieces, plugs=plugs, whole=whole)


def grouped(extras, base):
    """按颜色分组，并去掉和底板重叠的部分，供多色打印。"""
    out = {}
    for d, m in extras:
        out.setdefault(decor.group(d), []).append(m)
    return {g: m for g, v in out.items() if not (m := Manifold.batch_boolean(v, OpType.Add) - base).is_empty()}


def place_decor(wanted, T, space, outline, textbox, under, warn):
    """把装饰放到底板上。返回 ([(描述, 实体)], 编辑器用的数据)；会碰到模型或伸出底板的去掉并提示。"""
    extras = []
    inside = outline.offset(0.2).extrude(400).translate((0, 0, -50))
    lost = {"模型": [], "底板边缘": [], "铭牌": []}
    for k, d in enumerate(wanted):
        m = decor.make(d).translate((0, 0, T))
        v = m.volume()
        fence = d["type"] == "fence"
        if (m ^ inside).volume() < (0.9 if fence else 0.97) * v:
            lost["底板边缘"].append(decor.name(d))
            continue
        fit = m ^ space
        if fit.volume() < (0.7 if fence else 0.97) * v:
            lost["模型"].append(decor.name(d))
            continue
        if fence and textbox is not None:                         # 围栏在铭牌处断开
            fit -= textbox.extrude(400).translate((0, 0, -50))
        elif textbox is not None and not (m.project() ^ textbox).is_empty():
            lost["铭牌"].append(decor.name(d))
            continue
        bits = [q for q in fit.decompose() if q.bounding_box()[2] < T + 0.1]      # 被模型切断后悬空的碎段不要
        if bits:
            extras.append((d, Manifold.batch_boolean(bits, OpType.Add) ^ inside))
    for what, names in lost.items():
        if names:
            warn.append(f"有 {len(names)} 件装饰会碰到{what}，没有加上：{'、'.join(dict.fromkeys(names))}。")

    # 编辑器：每 3 mm 一格，能放多高的东西
    step = 3.0
    b = outline.bounds()
    lo, n = np.array(b[:2]), np.ceil((np.array(b[2:]) - b[:2]) / step).astype(int) + 1
    X, Y = np.meshgrid(lo[0] + np.arange(n[0]) * step, lo[1] + np.arange(n[1]) * step, indexing="ij")
    low = minimum_filter(under.env, 2 * int(round(1.5 / RES)) + 1)
    at = np.stack([X, Y], -1).reshape(-1, 2)
    room = np.clip(low[under.index(at)] - T, 0, 250)
    off = ((at < under.grid.lo) | (at > under.grid.lo + (under.grid.n - 1) * RES)).any(1)
    room[off] = 250
    ok = split.raster(outline.offset(-0.5), np.floor(lo), np.ceil((n + 1) * step).astype(int))
    i = np.floor(at - np.floor(lo)).astype(int)
    room[~ok[tuple(i.T)]] = 0
    if textbox is not None:
        q = textbox.bounds()
        room[(at[:, 0] > q[0]) & (at[:, 0] < q[2]) & (at[:, 1] > q[1]) & (at[:, 1] < q[3])] = 0
    ring = outline.offset(-5.5, JoinType.Miter).simplify(0.6)
    ring = max(ring.to_polygons(), key=len)
    if len(ring) > 40:
        ring = ring[:: max(1, len(ring) // 36)]
    return extras, dict(top=T, lo=lo.tolist(), step=step, n=n.tolist(), ring=np.round(ring, 1).tolist(),
                        room=base64.b64encode(room.astype(np.uint8).tobytes()).decode())


def sockets(extras, body, solids, space, outline, textbox, T, warn):
    """插装：每件摆件脚下的底片沉进底板，留出插座。返回 (仍做成一体的, [(描述, 实体, 插座)])。"""
    stay = [(d, m) for d, m in extras if d["type"] == "fence"]
    fixed, plugs, busy = list(stay), [], []
    rim = outline.offset(-1.2, JoinType.Round)
    block = [m for m in [*solids, *(m for _, m in stay)] if not m.is_empty()]
    block = Manifold.batch_boolean(block, OpType.Add) if block else None
    for d, m in extras:
        if d["type"] == "fence":
            continue
        puck, pad = decor.loose(d)
        puck, seat = decor.place(d, puck).translate((0, 0, T)), decor.place(d, pad.offset(decor.SEAT, JoinType.Round))
        depth = decor.SINK + 0.1
        hole = seat.extrude(depth + 8).translate((0, 0, T - depth))
        good = (seat - rim).is_empty() and (textbox is None or (seat ^ textbox).is_empty()) \
            and all((seat ^ q).is_empty() for q in busy) and (block is None or (hole ^ block).volume() < 0.01) \
            and (puck ^ space).volume() > 0.999 * puck.volume() \
            and (hole ^ body).volume() > 0.75 * seat.area() * depth                     # 坑洼太深的地方插不稳
        if good:
            plugs.append((d, puck, hole))
            busy.append(seat.offset(0.8, JoinType.Round))                               # 两个插座之间至少留 0.8 mm
        else:
            fixed.append((d, m))
    lost = len(fixed) - len(stay)
    if lost:
        warn.append(f"有 {lost} 件摆件离边缘、模型、围栏或别的摆件太近，放不下插座，仍和底板做成一体。")
    return fixed, plugs


def prop_sheets(ls, plugs, usable):
    """把插装摆件按颜色排进打印盘。返回 [(颜色组, 第几盘, 实体, 件数)]。"""
    out = []
    for g in decor.GROUPS:
        todo = []
        for d in (d for d, *_ in plugs if decor.group(d) == g):
            m = decor.loose(d)[0]
            b = m.bounding_box()
            if not ls.fits((b[3] - b[0], b[4] - b[1], b[5] - b[2]), usable):
                raise ls.UserError(f"摆件“{decor.name(d)}”放不进打印机，请缩小一点。")
            todo.append((m.translate((-b[0], -b[1], -b[2])), b[3] - b[0], b[4] - b[1]))
        todo.sort(key=lambda q: (-q[2], -q[1]))
        sheets, x, y, row = [[]], 0.0, 0.0, 0.0
        for m, w, h in todo:
            if x + w > usable[0]:
                x, y, row = 0.0, y + row + 4, 0.0
            if y + h > usable[1]:
                sheets.append([])
                x = y = row = 0.0
            sheets[-1].append(m.translate((x, y, 0)))
            x, row = x + w + 4, max(row, h)
        out += [(g, n, Manifold.batch_boolean(s, OpType.Add), len(s)) for n, s in enumerate(sheets, 1) if s]
    return out


def seam_points(d, lay):
    """围栏折线与各条拼缝的交点。"""
    pts = [np.array(p) for p in d["pts"]] + ([np.array(d["pts"][0])] if d["closed"] else [])
    out = []
    for t in lay.tiles:
        for side, k, at, p, q in (("r", 0, t.x1, t.y0, t.y1), ("u", 1, t.y1, t.x0, t.x1)):
            if side not in t.open:
                continue
            for a, b in zip(pts, pts[1:]):
                if (a[k] - at) * (b[k] - at) < 0:
                    c = a + (b - a) * (at - a[k]) / (b[k] - a[k])
                    if p - 1 <= c[1 - k] <= q + 1:
                        out.append(c)
    return out


def cut_tiles(ls, usable, spec, plate, solids, marks, body, under, theme, centre, T, style, foot, feet, textbox, gap, extras=(), space=None, holes=None):
    """把底座切成能打印的块，并在底面开蝴蝶榫槽。"""
    b = plate.bounding_box()
    lo = np.floor(np.array(b[:2]))
    n = np.ceil(np.array(b[3:5]) - lo).astype(int)

    def grid(section):
        return split.raster(section, lo, n)
    pits = np.zeros(n, bool)
    xy = cells_xy(under, under.env < T - 0.2)
    if len(xy):
        q = np.floor(xy - lo).astype(int)
        q = q[((q >= 0) & (q < n)).all(1)]
        pits[tuple(q.T)] = True
    holder = Manifold.batch_boolean(solids, OpType.Add) if solids else Manifold()
    over, base = np.zeros(n, bool), np.zeros(n, bool)
    if not holder.is_empty():
        over, base = grid(holder.project()), grid(holder.slice(T + 0.4))
    text = grid(textbox.translate(centre[:2])) if textbox is not None else np.zeros(n, bool)
    broad = pits.mean() > 0.3                                     # 底面整片贴合：切缝从下面穿过不影响承托
    hard = base | text if broad else pits | base | text
    near = distance_transform_edt(~(hard | over)) if (hard | over).any() else np.full(n, 99.0)
    # 切穿障碍的代价高，贴着障碍切也要罚一点；沿底板原有的接缝切则有奖励
    weight = (0.02 if broad else 3.0) * pits + 6.0 * base + 4.0 * text + 2.0 * (over & ~base) + 0.25 * (near < 8)
    if not theme["cuts"].is_empty():
        weight = weight - 0.2 * binary_dilation(grid(theme["cuts"].translate(centre[:2]))) * (near > 4)
    for p in theme["props"]:
        q = p.project()
        if q.area() < 400:
            weight = weight + 0.5 * grid(q.translate(centre[:2]))
    for d, m in extras:
        if d["type"] != "fence":
            weight = weight + 4.0 * grid(m.project())
    lim = usable[0] - 0.4, usable[1] - 0.4

    whole = style in ("branch", "posts") and not holder.is_empty()
    comps = []
    if whole:                                                     # 悬在上方的支架整体归支脚所在的块
        for m in holder.decompose():
            if m.volume() > 30:
                ring = np.vstack(m.slice(T + 0.3).to_polygons() or [np.array(m.bounding_box())[[[0, 1], [3, 4]]]])
                comps.append((m, (ring.min(0) + ring.max(0)) / 2))

    things = [(d, m, np.array([d["x"], d["y"]])) for d, m in extras if d["type"] != "fence"]

    def owner(lay, p):
        return min(lay.tiles, key=lambda t: max(t.x0 - p[0], p[0] - t.x1, 0) + max(t.y0 - p[1], p[1] - t.y1, 0))

    best = None
    for lay in split.layouts(weight, lo, lim, spec if isinstance(spec, tuple) else None):
        box = {t.no: [t.x0, t.y0, t.x1, t.y1] for t in lay.tiles}
        for m, p in [*comps, *((m, p) for _, m, p in things)]:
            q, c = box[owner(lay, p).no], m.bounding_box()
            q[:] = [min(q[0], c[0]), min(q[1], c[1]), max(q[2], c[3]), max(q[3], c[4])]
        tall = max([body.bounding_box()[5], *(m.bounding_box()[5] for _, m in extras)])
        if all(ls.fits((q[2] - q[0], q[3] - q[1], tall), usable) for q in box.values()):
            best = lay
            break
    if best is None:
        if body.bounding_box()[5] > usable[2]:
            raise ls.UserError(f"支架高 {body.bounding_box()[5]:.0f} mm，超出打印机高度，请降低离台高度。")
        raise ls.UserError("按这个份数切，每块仍放不进打印机，请增加份数或把底板拼接设为 auto。" if isinstance(spec, tuple) else
                           "支架跨度太大，没有一种切法能放进打印机。请改用直接停放或独立立柱。")
    lay = best
    free = grid(plate.slice(0.3)) & grid(plate.slice(split.POCKET + 1.2))
    joined = split.place_keys(lay, free, lo)
    cutters = split.pockets(lay, gap)

    flat = plate if whole else Manifold.batch_boolean([plate, *solids], OpType.Add)
    if whole:
        flat = plate - holder
    fences = []
    for d, m in extras:                                           # 围栏跨过拼缝的地方补一根立柱，切开后两边各半根
        if d["type"] == "fence":
            at = seam_points(d, lay)
            again = decor.make(d, at).translate((0, 0, T)) if at else m
            if at:
                again = again ^ space
                if textbox is not None:
                    again -= textbox.translate(centre[:2]).extrude(400).translate((0, 0, -50))
            fences.append((d, again if at else m))
    parts, polys = [], []
    for t in lay.tiles:
        g = {k: split.GAP if k in t.open else -5.0 for k in "lrdu"}
        a, c = (t.x0 + g["l"], t.y0 + g["d"]), (t.x1 - g["r"], t.y1 - g["u"])
        cell = Manifold.cube((c[0] - a[0], c[1] - a[1], 1000)).translate((a[0], a[1], -100))
        m = flat ^ cell
        mine = [q for q, p in comps if owner(lay, p).no == t.no]
        if mine:
            m = Manifold.batch_boolean([m, *mine], OpType.Add)
        slots = [q for q, key in zip(cutters, lay.keys) if t.no in key[3:]]
        spot = split.label_spot(t, free, lo, lay)
        if spot:
            slots.append(split.number(t.no).mirror((1, 0)).extrude(1.4).translate((*spot, -1.0)))
        if holes is not None:
            slots.append(holes)
        if slots:
            m -= Manifold.batch_boolean(slots, OpType.Add)
        for d, q, p in things:                                    # 别的块上的摆件压过拼缝时，给它让位
            b3 = q.bounding_box()
            if owner(lay, p).no != t.no and b3[0] < c[0] and b3[3] > a[0] and b3[1] < c[1] and b3[4] > a[1]:
                m -= q
        m = m.simplify(0.01)
        bits = m.decompose()
        big = max(bits, key=lambda q: q.volume())
        if any(q.volume() > 300 for q in bits if q is not big):
            raise ls.UserError("切开后有零散的小块，请换一种拼接份数。")
        line = marks ^ cell
        for q in comps if whole else []:                          # 支架占掉的标线
            line = line - q[0] if owner(lay, q[1]).no != t.no else line
        bits = [q for q in line.decompose() if q.volume() > 0.6] if not line.is_empty() else []
        line = Manifold.batch_boolean(bits, OpType.Add) - big if bits else Manifold()
        if holes is not None and not line.is_empty():
            line -= holes
        full = big
        if not line.is_empty():
            full = (big + line.translate((0, 0, -0.1)) + line).simplify(0.01)
            full = max(full.decompose(), key=lambda q: q.volume())
        own = [(d, q) for d, q, p in things if owner(lay, p).no == t.no] + \
            [(d, e) for d, q in fences if not (e := q ^ cell).is_empty()]
        if own:
            full = Manifold.batch_boolean([full, *(q for _, q in own)], OpType.Add).simplify(0.01)
            full = max(full.decompose(), key=lambda q: q.volume())
        parts.append((t, full, big, line, grouped(own, big)))
        polys.append(np.vstack(big.slice(0.3).to_polygons()))

    # 只靠承重的那几块（接头不传力）时的支承范围
    touch = np.array([p for p, _ in feet]) if feet else xy
    used = {owner(lay, p).no for p in touch[:: max(1, len(touch) // 4000)]}
    hull = np.vstack([q for (t, *_), q in zip(parts, polys) if t.no in used])
    hit = 0
    for t in lay.tiles:
        i0, j0 = (int(v) for v in (t.x0 - lo[0], t.y0 - lo[1]))
        i1, j1 = (int(v) for v in (t.x1 - lo[0], t.y1 - lo[1]))
        hit += hard[min(i1, n[0] - 1), j0:j1].sum() if "r" in t.open else 0
        hit += hard[i0:i1, min(j1, n[1] - 1)].sum() if "u" in t.open else 0
    return dict(layout=lay, parts=parts, joined=joined, hull=hull, hit=float(hit), broad=broad, grid=spec if isinstance(spec, tuple) else None)


def pick_points(ls, pts, fragile, R, shift, under, com, doubt, tilt, T, style, room, mu):
    """选三个托爪的位置：几何初选，再用接触力分析挑最稳的。返回 (最多 4 组 (托爪, 重心余量), 挡边高度)。"""
    global HEAD
    down = R[:2, 2] if tilt > 2 else None                         # 底面法向的水平分量指向下滑方向
    if down is not None:
        down = down / np.hypot(*down)
    best = None
    for HEAD in (9.0, 7.0, 5.0):                                  # 模型越小，托爪越小
        lip = 0.35 * HEAD + 0.5 + HEAD * math.tan(math.radians(tilt))
        target = max(1.1 * HEAD, doubt + 6)
        for cands in candidates(ls, pts, fragile, R, shift, under, lip, down):
            got = choose(cands, com[:2], target, tilt, room)
            if got and (best is None or got[0][0] > best[0][0][0] + 0.5):
                best = got, cands
            if got and got[0][2] >= target:
                break
        if best:
            break
    if best is None:
        raise ls.UserError("找不到能稳稳托住模型的支撑位置。\n试试减小抬头或侧倾角度；"
                           "或者模型旁边有散件，勾选“忽略旁边的人仔、铭牌”。")
    ranked, cands = best
    stem = HEAD / 2
    pool = [r for r in ranked if r[0] > ranked[0][0] - 1.0]
    if style != "posts":                                          # 能用主干分枝的组合优先
        good = [r for r in pool if branch_ok(under, [cands[k] for k in r[1]], lip, stem, com, T)]
        pool = good or pool
    normal = R[:, 2]
    pool = sorted(pool[:14], key=lambda r: -min(stability.triple_score(
        [(cands[k]["p"], cands[k]["lip"]) for k in r[1]], normal, down, com, doubt, mu, HEAD), 25) - r[0])
    return [([cands[k] for k in tri], margin) for _, tri, margin in pool[:4]], lip


def branch_ok(under, claws, lip, stem, com, T):
    tops = [(c["p"], c["p"][2] - 4 - (HEAD - stem) - lip) for c in claws]
    return min(b for _, b in tops) >= T and branch_plan(under, tops, com[:2], T, stem) is not None


def point_support(under, claws, margin, lip, R, com, T, style):
    """三个托爪加分枝或立柱。"""
    stem = HEAD / 2
    heads, solids = [], []
    for c in claws:
        m, base = claw(under, c["p"], lip, stem, R[:, 2])
        solids.append(m)
        heads.append((c["p"], base))
    if min(b for _, b in heads) < T:
        style = "posts"
    plan = branch_plan(under, heads, com[:2], T, stem) if style != "posts" else None
    if plan is None and style == "branch":
        print("提示    空间不够做分枝，已改用独立立柱；提高离台高度可以改善")
    feet = []
    if plan:
        hub, ends = plan
        trunk = stem + 3
        solids.append(Manifold.cylinder(hub[2] - T + 1, trunk + 5, trunk, 64).translate((hub[0], hub[1], T - 1)))
        solids.append(Manifold.sphere(trunk, 48).translate(tuple(hub)))
        solids += [capsule(hub, e, stem + 1.5, stem) for e in ends]
        feet = [(hub[:2], trunk + 5)]
    else:
        for p, base in heads:
            if base > T:
                solids.append(Manifold.cylinder(base - T + 1.5, stem + 3, stem, 48).translate((p[0], p[1], T - 1)))
            feet.append((p[:2], stem + 3 if base > T else HEAD))
    return ("branch" if plan else "posts"), solids, feet, dict(margin=margin), claws, plan, \
        max(c["lip"] for c in claws) > 0.12


def under_space(under, box):
    """模型底面以下的空间；网格范围之外不限制高度。"""
    g, low = under.grid, under.below()
    top = low.bounding_box()[5]
    lo, hi = g.lo + 0.01, g.lo + (g.n - 1) * RES - 0.01
    a, b = np.minimum([box[0], box[1]], lo) - 5, np.maximum([box[2], box[3]], hi) + 5
    outer = Manifold.cube((*(b - a), top + 1)).translate((*a, -1.0))
    hole = Manifold.cube((*(hi - lo), top + 3)).translate((*lo, -2.0))
    return low + (outer - hole)


def edge_distance(section, p):
    """点到底板外缘（取凸包）的有符号距离。"""
    return hull_margin(np.vstack(section.to_polygons()), p)


def package(out, title, drawn, theme, files, info, cfg):
    """代打资料：说明页、STL、试配件。"""
    S, T, rows = cfg["stand"], info["T"], info["rows"]
    tiled = len(info["marks"]) > 0
    image, spots = order.render([m for m, _ in drawn], [c for _, c in drawn])
    labels = ""
    if tiled:
        where = {id(m): k for k, (m, _) in enumerate(drawn)}
        labels = "".join(f'<b style="left:{100 * spots[where[id(m)]][0] / 1100:.2f}%;top:{100 * spots[where[id(m)]][1] / 760:.2f}%">{no}</b>'
                         for no, m in info["marks"])
    table = "".join(f"<tr><td>{r['no']}<td>{r['file']}<td>{r['x']:.1f} × {r['y']:.1f} × {r['z']:.1f}<td>{r['cm3']:.0f}<td>{r['count']}</tr>"
                    for r in rows)
    two = any("color" in f for f in files)
    folder = "color 文件夹里同编号的文件" if tiled else "color_ 开头的文件"
    joint = f"""<h2>拼装</h2><ol>
<li>把各块反过来，正面朝下放在平整的桌面上，按底面刻的编号和上图排好，编号 1 在模型正面的左侧。</li>
<li>把 {info['keys']} 片蝴蝶榫敲进底面的槽里（keys.stl 里多给了 2 片）。太紧就轻轻打磨榫片。</li>
<li>拼缝和榫片涂胶（PLA、PETG 可用环氧胶或氰基丙烯酸酯胶），压平放干再翻面。</li>
<li>搬动时托住整个底面，不要只提一角。</li></ol>""" if tiled else ""
    if info.get("plugs"):
        joint += f"""<h2>插装摆件</h2><ul><li>共：{info['plugs']}。props_*.stl 已排好盘，按颜色分开，每盘打 1 份；props 文件夹里是单件，补打时用。</li>
<li>摆件底片朝下放在热床上打印，底片是 2 mm 厚的圆角片。对照上图插进底板上形状相同的插座。</li>
<li>先不涂胶试插，位置和朝向确认后，在插座里点一滴胶。太紧就打磨底片边缘。</li></ul>"""
    page = f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>{html.escape(title)} 底座打印说明</title>
<style>body{{font:14px/1.65 system-ui,"Microsoft YaHei",sans-serif;max-width:820px;margin:24px auto;padding:0 16px;color:#1d2329;background:#fff}}h1{{font-size:22px}}h2{{font-size:16px;margin-top:24px}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #cfd5da;padding:5px 8px;text-align:left}}tr,.pic{{break-inside:avoid}}.pic{{position:relative}}img{{width:100%;display:block}}
.pic b{{position:absolute;transform:translate(-50%,-50%);background:#1d2329;color:#fff;border-radius:50%;min-width:24px;height:24px;line-height:24px;text-align:center;font-size:13px}}</style>
<h1>{html.escape(title)} 展示底座（{themes.NAMES[S['theme']]}）：打印说明</h1>
<p>共 {len(rows)} 个文件，每个打 1 份。单位毫米，1:1 打印，<b>不要缩放</b>。</p>
<div class="pic"><img src="data:image/png;base64,{base64.b64encode(image).decode()}" alt="底座外形">{labels}</div>
<h2>清单</h2><table><tr><th>编号<th>文件<th>外形 mm<th>实心体积 cm³<th>数量</tr>{table}</table>
{joint}
<h2>颜色</h2><ul><li>单色：只打{' tile_*.stl' if tiled else ' stand.stl'}。</li>
{f'<li>双色（单喷头）：在高度 {T:g} mm 处暂停换色，标线和文字就是第二种颜色。高出这一层的支架和小件也会跟着变色。</li><li>双色（多色打印机）：{folder} 坐标一致，导入时选“作为一个对象的多个部件”。</li>' if two else ''}</ul>
<h2>生产要求</h2><ul>
<li>FDM：PLA 或 PETG，层高 0.2 mm，外壁不少于 3 圈，底板填充 20% 即可，支架部分建议打实。</li>
<li>底面朝下打印，文件已摆好。底板面积较大，请注意防翘边{'，翘曲会让拼缝不平' if tiled else ''}。</li>
{'<li>底面的榫槽是 2.8 mm 深的浅槽，跨度小，不需要加支撑。</li>' if tiled else ''}
<li>接触积木的表面请去除毛刺。</li></ul>
<h2>试配件</h2><p>fit_test/contact.stl：从底座截下的一处接触面，建议先打出来试贴合。{'fit_test/joint.stl：两小块加一片榫，用来试接头松紧。' if tiled else ''}{'fit_test/socket.stl：一个插座加一件摆件，用来试插装松紧。' if info.get('plugs') else ''}</p>
<h2>说明</h2><p>按接触力分析，模型在底座上约可承受 {info['safe']:.0f}° 倾斜，连同底座约 {info['tip']:.0f}°{'（接头粘牢后）' if tiled else ''}。重心按零件表面积估算，没有做强度仿真，也未经实物验证。第一次放模型时请用手扶住。</p></html>"""
    (out / "order_sheet.html").write_text(page, "utf-8")
    tests = ["contact.stl"] + (["joint.stl"] if tiled and info["keys"] else []) + (["socket.stl"] if info.get("plugs") else [])
    with zipfile.ZipFile(out / "order.zip", "w", zipfile.ZIP_DEFLATED) as f:
        for n in (*files, "order_sheet.html", "preview.html", *(f"fit_test/{t}" for t in tests)):
            f.write(out / n, n)
    with zipfile.ZipFile(out / "fit_test.zip", "w", zipfile.ZIP_DEFLATED) as f:
        for t in tests:
            f.write(out / "fit_test" / t, t)
        f.writestr("readme.txt", "\ufeff单位毫米，1:1 打印，不要缩放。" + "、".join(tests) + " 各 1 件。")
