"""主题场景底板。每个主题返回：外形、凸起标线、凹槽、立体小件、起伏函数和配色。

坐标以底板中心为原点，模型正面朝 -Y。标线统一凸起 MARK 毫米，所以单色打印机在这一层换色即可得到双色。
"""
import math

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

MARK = 0.8
NAMES = {"plain": "素面", "apron": "停机坪", "carrier": "航母甲板", "spaceport": "太空港平台",
         "road": "公路街道", "moon": "月面", "sea": "海面"}


def rect(x0, y0, x1, y1):
    return CrossSection.square((x1 - x0, y1 - y0)).translate((x0, y0))


def line(p, q, w):
    p, q = np.array(p, float), np.array(q, float)
    e = (q - p) / np.linalg.norm(q - p)
    n = np.array([-e[1], e[0]]) * w / 2
    return CrossSection(np.array([p - n, q - n, q + n, p + n]))


def dashes(p, q, w, on, off):
    p, q = np.array(p, float), np.array(q, float)
    size = np.linalg.norm(q - p)
    e = (q - p) / size
    k = max(1, int((size + off) // (on + off)))
    start = (size - k * on - (k - 1) * off) / 2
    return [line(p + e * (start + i * (on + off)), p + e * (start + i * (on + off) + on), w) for i in range(k)]


def circle(r, w=None, at=(0, 0)):
    c = CrossSection.circle(r, 96)
    return (c - CrossSection.circle(r - w, 96) if w else c).translate(at)


def add(parts):
    parts = [p for p in parts if not p.is_empty()]
    return CrossSection.batch_boolean(parts, OpType.Add) if parts else CrossSection()


def rounded(a, b, r):
    r = min(r, a / 2, b / 2)
    return rect(-a + r, -b + r, a - r, b - r).offset(r, JoinType.Round, 2.0, 64)


def joints(a, b, pitch, w):
    """板块接缝。"""
    nx, ny = max(1, round(2 * a / pitch)), max(1, round(2 * b / pitch))
    return [line((x, -b), (x, b), w) for x in np.linspace(-a, a, nx + 1)[1:-1]] + \
        [line((-a, y), (a, y), w) for y in np.linspace(-b, b, ny + 1)[1:-1]]


def domes(points, r):
    return [Manifold.sphere(r, 24).translate((float(x), float(y), 0.0)) for x, y in points]


def plain(a, b, shape):
    if shape == "ellipse":
        t = np.linspace(0, 2 * np.pi, 121)[:-1]
        return dict(outline=CrossSection(np.column_stack([np.cos(t) * a, np.sin(t) * b])))
    return dict(outline=rounded(a, b, 12), base=(90, 150, 210), mark=(235, 235, 235))


def apron(a, b, _):
    out = rounded(a, b, 5)
    s = min(a, b)
    marks = [line((0, -b * 0.94), (0, b * 0.94), 2.0),                       # 滑行引导线
             line((-s * 0.22, -b * 0.55), (s * 0.22, -b * 0.55), 2.0),       # 停止线
             line((-s * 0.12, -b * 0.62), (s * 0.12, -b * 0.62), 1.4)]
    edge = rounded(a - 5, b - 5, 3) - rounded(a - 7, b - 7, 2)               # 安全区边线，做成虚线
    gaps = add([line((x, -b), (x, b), 5) for x in np.arange(-a, a, 16)]) if a > 20 else CrossSection()
    gaps2 = add([line((-a, y), (a, y), 5) for y in np.arange(-b, b, 16)])
    horizontal = edge ^ (rect(-a, -b, a, -b + 8) + rect(-a, b - 8, a, b))
    vertical = edge - rect(-a, -b, a, -b + 8) - rect(-a, b - 8, a, b)
    marks += [horizontal - gaps, vertical - gaps2]
    lights = [(x * (a - 2.6), y * (b - 2.6)) for x in (-1, 1) for y in (-1, -0.33, 0.33, 1)]
    return dict(outline=out, marks=marks, cuts=joints(a, b, 42, 0.9), props=domes(lights, 1.6),
                base=(150, 152, 150), mark=(245, 200, 40))


def carrier(a, b, _):
    out = CrossSection(np.array([(-.70, -1), (.70, -1), (1, -.72), (1, .82), (.86, 1), (-.62, 1), (-1, .72), (-1, -.40)])
                       * [a, b])
    p, q = np.array([-a * 0.50, -b * 0.93]), np.array([a * 0.10, b * 0.93])  # 斜角跑道中线
    e = (q - p) / np.linalg.norm(q - p)
    n = np.array([-e[1], e[0]]) * a * 0.40
    marks = dashes(p, q, 2.2, 13, 8) + [line(p + n - e * b, q + n + e * b, 1.8), line(p - n - e * b, q - n + e * b, 1.8)]
    foul = p - n * 1.22
    marks += dashes(foul - e * 4, q - n * 1.22, 1.3, 5, 4)                   # 警戒虚线
    wires = [line(p + e * t * np.linalg.norm(q - p) - n * 0.93, p + e * t * np.linalg.norm(q - p) + n * 0.93, 0.9)
             for t in (0.66, 0.75, 0.84)]                                   # 拦阻索
    cat = [line((a * x, -b * 0.95), (a * x, b * 0.15), 1.1) for x in (0.62, 0.655)]  # 弹射滑轨
    ties = [circle(0.9, at=(x, y)) for x in np.arange(-a + 9, a - 4, 17) for y in np.arange(-b + 9, b - 4, 17)]
    return dict(outline=out, marks=[(add(marks + wires) ^ out.offset(-2.5, JoinType.Miter))], cuts=cat + ties, hull=4.0,
                thickness=8.0, base=(92, 98, 104), mark=(240, 240, 235))


def spaceport(a, b, _):
    c = 0.42 * min(a, b)
    pts = [(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)]
    out = CrossSection(np.array(pts))
    r = min(a, b) * 0.74
    marks = [circle(r, 2.0), circle(r * 0.80, 1.2)]
    ring = circle(r - 2.6) - circle(r * 0.80 + 0.8)
    for k in range(4):                                                       # 四段警示斜纹
        t0 = math.pi / 4 + k * math.pi / 2
        for i in range(-3, 4):
            t = t0 + i * 0.085
            u, v = np.array([math.cos(t), math.sin(t)]), np.array([math.cos(t + .09), math.sin(t + .09)])
            marks.append(line(u * r * 0.74, v * r * 1.04, 2.2) ^ ring)
    for k in range(4):                                                       # 指向中心的箭头
        t = k * math.pi / 2
        u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
        tip = u * r * 0.52
        marks += [line(tip, tip + u * 7 + v * 6, 1.8), line(tip, tip + u * 7 - v * 6, 1.8)]
    cuts = [circle(r * 1.10, 0.9)] + [line(np.array([math.cos(t), math.sin(t)]) * r * 1.10,
                                           np.array([math.cos(t), math.sin(t)]) * 3 * max(a, b), 0.9)
                                      for t in np.arange(8) * math.pi / 4 + math.pi / 8]
    inner = out.offset(-3.0, JoinType.Miter)
    cuts.append(out.offset(-2.6, JoinType.Miter) - out.offset(-3.4, JoinType.Miter))
    props = []
    for sx in (-1, 1):                                                       # 角落的设备箱和灯
        for sy in (-1, 1):
            x, y = sx * (a - c * 0.62), sy * (b - c * 0.62)
            box = Manifold.cube((9, 5, 3.0), True) + Manifold.cube((5, 3, 5.0), True)
            props.append(box.rotate((0, 0, 45.0 if sx * sy < 0 else -45.0)).translate((x, y, 1.0)))
    return dict(outline=out, marks=[add(marks) ^ inner], cuts=cuts, props=props + domes([(x, 0) for x in (-a + 6, a - 6)], 1.8),
                base=(120, 124, 132), mark=(235, 130, 40))


def road(a, b, _):
    out = rounded(a, b, 4)
    walk = min(16.0, a * 0.24)
    lane = a - walk
    marks = dashes((0, -b * 0.55), (0, b), 2.0, 14, 9)
    marks += [line((s * (lane - 3), -b * 0.60), (s * (lane - 3), b), 1.4) for s in (-1, 1)]
    marks += [rect(x, -b * 0.88, x + 4.2, -b * 0.66) for x in np.arange(-lane + 4, lane - 7, 8.4)]  # 斑马线
    props, cuts = [], []
    for s in (-1, 1):                                                        # 两侧人行道
        slab = (rect(min(s * lane, s * a), -b, max(s * lane, s * a), b) ^ out)
        joint = add([line((s * lane, y), (s * a, y), 0.8) for y in np.arange(-b + 12, b, 12)]
                    + [line((s * (lane + 2.4), -b), (s * (lane + 2.4), b), 0.8)])
        props.append(slab.extrude(1.8) + (slab - joint).extrude(2.4))
    return dict(outline=out, marks=marks, cuts=cuts, props=props, base=(98, 100, 104), mark=(245, 245, 240))


def blob(a, b, seed, rough):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 145)[:-1]
    # 介于椭圆和矩形之间的圆角外形，再加低频起伏
    r = (np.abs(np.cos(t)) ** 3 + np.abs(np.sin(t)) ** 3) ** (-1 / 3)
    wob = sum(rng.uniform(-1, 1) * np.cos(k * t + rng.uniform(0, 6)) / k for k in range(2, 7))
    r = r * (1 - rough * (wob - wob.min()) / np.ptp(wob))
    return CrossSection(np.column_stack([np.cos(t) * r * a, np.sin(t) * r * b]))


def moon(a, b, _):
    rng = np.random.default_rng(11)
    n = int(np.clip(a * b / 260, 8, 46))
    pits = [(rng.uniform(-a, a), rng.uniform(-b, b), r) for r in np.sort(rng.pareto(2.2, n) * 3 + 2.6).clip(2.6, 15)[::-1]]
    waves = [(rng.uniform(.02, .11), rng.uniform(0, 6.3), rng.uniform(0, 6.3)) for _ in range(9)]

    def relief(X, Y):
        H = sum(np.sin(f * (X * math.cos(d) + Y * math.sin(d)) + p) * 0.045 / f for f, d, p in waves) * 0.55 + 0.6
        for x, y, r in pits:
            q = np.hypot(X - x, Y - y) / r
            H += r * np.where(q < 1, 0.20 * q ** 2 - 0.14, 0.06 * np.exp(-((q - 1) / 0.35) ** 2))
        return H
    return dict(outline=blob(a, b, 4, 0.10), relief=relief, thickness=7.0, base=(168, 166, 160), mark=(235, 235, 235))


def sea(a, b, _):
    rng = np.random.default_rng(3)
    waves = [(rng.uniform(.10, .34), rng.normal(1.3, .45), rng.uniform(0, 6.3)) for _ in range(12)]

    def relief(X, Y):
        H = 0
        for f, d, p in waves:
            s = np.sin(f * (X * math.cos(d) + Y * math.sin(d)) + p)
            H = H + (1 - np.abs(s)) ** 1.5 * 0.16 / f                          # 尖波峰
        return H * 0.75 - 1.4
    return dict(outline=rounded(a, b, 8), relief=relief, thickness=8.0, base=(50, 110, 160), mark=(235, 240, 245))


def build(name, a, b, shape):
    t = {"plain": plain, "apron": apron, "carrier": carrier, "spaceport": spaceport, "road": road,
         "moon": moon, "sea": sea}[name](a, b, shape)
    out = dict(marks=[], cuts=[], props=[], relief=None, hull=1.0, base=(90, 150, 210), mark=(235, 235, 235))
    out.update(t)
    out["marks"], out["cuts"] = add(out["marks"]) ^ out["outline"], add(out["cuts"]) ^ out["outline"]
    return out


THICKNESS = {"carrier": 8.0, "moon": 7.0, "sea": 8.0}


def solidify(theme, T, clear, ground):
    """clear: 要留给铭牌的区域；ground: 由高度图生成实体的函数。返回 (底板实体, 标线实体)。"""
    out = theme["outline"]
    thin = 0.01
    if theme["relief"]:
        body = ground(theme["relief"], T) ^ out.extrude(T + 30)
    else:
        low = out.offset(-theme["hull"], JoinType.Miter if theme["hull"] > 2 else JoinType.Round)
        if theme["hull"] > 2:                                                # 船舷内收
            body = Manifold.batch_hull([low.extrude(thin), out.extrude(thin).translate((0, 0, T - 3))]) \
                + out.extrude(3).translate((0, 0, T - 3))
        else:
            body = out.extrude(T - 1) + Manifold.batch_hull([out.extrude(thin).translate((0, 0, T - 1 - thin)),
                                                             low.extrude(thin).translate((0, 0, T - thin))])
        if not theme["cuts"].is_empty():
            cuts = theme["cuts"] - clear - theme["marks"].offset(0.5, JoinType.Miter)   # 标线下面不留暗槽
            body -= cuts.offset(-0.25, JoinType.Miter).offset(0.25, JoinType.Miter).extrude(2).translate((0, 0, T - 0.7))
        for p in theme["props"]:
            body += p.translate((0, 0, T - 0.05)) ^ out.offset(-0.3, JoinType.Round).extrude(60)
    marks = (theme["marks"] - clear)
    marks = marks.offset(-0.3, JoinType.Miter).offset(0.3, JoinType.Miter)   # 去掉打不出来的细丝
    marks = marks ^ out.offset(-1.2, JoinType.Round)
    return body, (marks.extrude(MARK).translate((0, 0, T)) if not marks.is_empty() else Manifold())
