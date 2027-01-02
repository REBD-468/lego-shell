"""底座装饰：围栏和摆件。

坐标是世界坐标（毫米），底板顶面在 z = top。每件都按“正着打印、尽量不用支撑”设计：
悬空面不小于 45 度，横杆的跨度都在 20 mm 以内。最细处 1.6 mm。
"""
import math

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

SINK = 2.0        # 往底板里扎这么深，和底板连成一体
MAX_ITEMS = 300
FENCES = {"iron": "铁艺栏杆", "wood": "木栅栏", "wall": "石墙", "balustrade": "石柱栏杆", "rail": "护栏", "tech": "桁架护栏"}
ITEMS = {"tree": "树", "pine": "松树", "hedge": "绿篱", "lamp": "路灯", "pillar": "石柱", "flag": "旗杆", "bench": "长椅",
         "fountain": "喷泉", "arch": "拱门", "steps": "台阶", "sign": "说明牌", "crate": "木箱", "sandbag": "沙袋",
         "cone": "锥桶", "rock": "石头", "torch": "火把", "beacon": "信标灯", "dish": "雷达天线", "dome": "穹顶舱",
         "crystal": "晶体", "barrel": "木桶", "bollard": "系缆桩", "lighthouse": "灯塔", "signal": "红绿灯",
         "hydrant": "消防栓", "snowman": "雪人", "lantern": "石灯笼", "torii": "鸟居"}
GREEN = {"tree", "pine", "hedge", "crystal"}
SMALL = {"rock", "crate", "barrel", "bench", "sandbag", "cone", "hydrant"}      # 小物件单独一种颜色
GROUPS = ("deco", "prop", "plant")
ROLE = {"lamp": "light", "torch": "light", "beacon": "light", "lantern": "light",
        "flag": "tall", "pillar": "tall", "dish": "tall", "lighthouse": "tall", "signal": "tall",
        "tree": "green", "pine": "green", "crystal": "green", "hedge": "edge", "sandbag": "edge",
        "bench": "seat", "crate": "seat", "rock": "small", "cone": "small", "barrel": "small", "bollard": "small", "hydrant": "small",
        "fountain": "feature", "dome": "feature", "snowman": "feature", "arch": "gate", "torii": "gate"}


def _theme(name, fence, height, gap, ring, deco, prop, plant, **roles):
    """ring: 一键布置时沿边依次摆的东西；roles: 换主题时，同一类摆件换成什么。"""
    return dict(name=name, fence=fence, h=height, gap=gap, ring=ring.split(), roles=roles, colours=dict(deco=deco, prop=prop, plant=plant))


THEMES = {
    "garden": _theme("庭园", "iron", 16, 34, "lamp hedge tree hedge", (84, 92, 90), (150, 146, 138), (74, 138, 72), light="lamp", tall="pillar",
                     green="tree", edge="hedge", seat="bench", small="rock", feature="fountain", gate="arch"),
    "plaza": _theme("广场", "balustrade", 16, 46, "lamp bench hedge bench", (200, 190, 168), (138, 104, 74), (88, 142, 80), light="lamp", tall="pillar",
                    green="tree", edge="hedge", seat="bench", small="bollard", feature="fountain", gate="arch"),
    "castle": _theme("城堡", "wall", 18, 46, "torch barrel flag barrel", (148, 144, 136), (140, 98, 60), (72, 112, 66), light="torch", tall="flag",
                     green="pine", edge="hedge", seat="crate", small="barrel", feature="fountain", gate="arch"),
    "base": _theme("军事基地", "rail", 16, 42, "crate sandbag cone sandbag", (128, 126, 92), (176, 152, 104), (84, 104, 60), light="lamp", tall="flag",
                   green="pine", edge="sandbag", seat="crate", small="cone", feature="dome", gate="arch"),
    "space": _theme("太空基地", "tech", 14, 44, "beacon crystal dish crystal", (206, 212, 220), (150, 158, 170), (72, 178, 208), light="beacon", tall="dish",
                    green="crystal", edge="crystal", seat="crate", small="barrel", feature="dome", gate="arch"),
    "harbor": _theme("港口", "rail", 14, 36, "bollard lamp barrel crate", (186, 78, 60), (160, 118, 74), (70, 124, 96), light="lamp", tall="lighthouse",
                     green="pine", edge="sandbag", seat="crate", small="bollard", feature="lighthouse", gate="arch"),
    "street": _theme("城市街道", "rail", 12, 42, "lamp hydrant tree bench", (98, 106, 114), (196, 64, 50), (86, 146, 78), light="lamp", tall="signal",
                     green="tree", edge="hedge", seat="bench", small="hydrant", feature="fountain", gate="arch"),
    "farm": _theme("乡野", "wood", 14, 38, "pine barrel tree hedge", (156, 112, 70), (146, 142, 134), (92, 142, 66), light="lamp", tall="pine",
                   green="tree", edge="hedge", seat="bench", small="barrel", feature="rock", gate="arch"),
    "winter": _theme("冬日", "wood", 14, 42, "pine lamp snowman pine", (236, 240, 244), (132, 94, 64), (44, 104, 80), light="lamp", tall="pine",
                     green="pine", edge="hedge", seat="bench", small="rock", feature="snowman", gate="arch"),
    "zen": _theme("日式庭院", "wood", 12, 42, "lantern rock pine hedge", (178, 70, 54), (146, 146, 142), (78, 124, 72), light="lantern", tall="lantern",
                  green="pine", edge="hedge", seat="bench", small="rock", feature="torii", gate="torii"),
}
SCENE = {"plain": "garden", "apron": "base", "carrier": "base", "spaceport": "space", "road": "street", "moon": "space", "sea": "harbor"}
MOUNTS = {"fixed": "和底板一体", "plug": "插装"}
SEAT = 0.2        # 插座每边的间隙


def theme_of(name, scene):
    """装饰主题；auto 时跟随底座场景。"""
    if name != "auto" and name not in THEMES:
        raise DecorError(f"装饰主题只能是 auto、{'、'.join(THEMES)}")
    return THEMES[SCENE.get(scene, "garden") if name == "auto" else name]


class DecorError(Exception):
    pass


def cyl(h, a, b=None, z=0.0, n=32):
    return Manifold.cylinder(h, a, a if b is None else b, n).translate((0, 0, z))


def box(x, y, h, z=0.0, at=(0, 0)):
    return Manifold.cube((x, y, h)).translate((at[0] - x / 2, at[1] - y / 2, z))


def union(parts):
    return Manifold.batch_boolean(list(parts), OpType.Add)


def prism(profile, depth):
    """xz 平面里的轮廓，沿 y 方向居中拉伸。"""
    return profile.extrude(depth).rotate((90, 0, 0)).translate((0, depth / 2, 0))


def poly(*pts):
    return CrossSection(np.array(pts, float))


def square(x0, z0, x1, z1):
    return CrossSection.square((x1 - x0, z1 - z0)).translate((x0, z0))


def item(kind):
    """一件摆件，底面中心在原点，z = 0 是地面。"""
    foot = -SINK
    if kind == "tree":
        return union([cyl(14 + SINK, 2.4, z=foot), cyl(7, 2.4, 9, 9), cyl(6, 9, 10, 16), cyl(6, 10, 7.5, 22), cyl(5, 7.5, 2.5, 28)])
    if kind == "pine":
        return union([cyl(8 + SINK, 2.2, z=foot), *(m for k, r in enumerate((10, 8.2, 6.4)) for m in
                      (cyl(r - 2.0, 2.0, r, 4 + 9 * k), cyl(12.5, r, 0.8, 2 + r + 9 * k)))])
    if kind == "hedge":
        top = CrossSection.square((24, 7)).translate((-12, -3.5))
        return union([top.extrude(9 + SINK).translate((0, 0, foot)),
                      Manifold.batch_hull([top.extrude(0.1).translate((0, 0, 9)), top.offset(-1.5, JoinType.Round).extrude(0.1).translate((0, 0, 10.5))])])
    if kind == "lamp":
        return union([cyl(3 + SINK, 4, z=foot), cyl(2, 4, 2, 3), cyl(36, 1.8, z=4), cyl(2.6, 1.8, 4.4, 38), cyl(6, 4.4, z=40.6, n=6),
                      cyl(3.5, 5.2, 1.2, 46.6, 6)])
    if kind == "pillar":
        return union([box(12, 12, 3 + SINK, foot), box(9, 9, 21, 2), Manifold.batch_hull([box(9, 9, 0.1, 21), box(12, 12, 0.1, 22.5)]),
                      box(12, 12, 2, 22.5), cyl(2, 2.5, z=24), Manifold.sphere(3.6, 32).translate((0, 0, 28))])
    if kind == "flag":
        cloth = poly((0, 46), (22, 62), (22, 72), (0, 72))
        return union([cyl(3 + SINK, 5, z=foot), cyl(73, 1.8, z=0), Manifold.sphere(2.6, 24).translate((0, 0, 74)), prism(cloth, 1.8)])
    if kind == "bench":
        side = square(-3.5, foot, 3.5, 6).extrude(2).rotate((90, 0, 90))
        return union([side.translate((-9, 0, 0)), side.translate((7, 0, 0)), box(24, 8, 2, 6), box(24, 2, 8, 7, (0, 3))])
    if kind == "fountain":
        basin = cyl(7 + SINK, 17, z=foot, n=8) - cyl(10, 14.5, z=3, n=8)
        bowl = cyl(6, 2.5, 8.5, 11) + cyl(1.6, 8.5, z=17)
        return union([basin, cyl(16, 2.5, z=0), bowl, cyl(5, 1.8, z=18), Manifold.sphere(2.6, 24).translate((0, 0, 24))])
    if kind == "arch":
        shape = square(-18, foot, 18, 34) - square(-11, foot - 1, 11, 20) - CrossSection.circle(11, 48).translate((0, 20))
        roof = poly((-20.5, 36.5), (20.5, 36.5), (20.5, 38.5), (-20.5, 38.5)) + poly((-18, 33.9), (18, 33.9), (20.5, 36.6), (-20.5, 36.6))
        return prism(shape, 7) + prism(roof, 9)
    if kind == "steps":
        return union([box(30, 18 - 5 * k, 3 * (k + 1) + SINK, foot, (0, 2.5 * k)) for k in range(3)])
    if kind == "sign":
        wedge = poly((-6, foot), (6, foot), (6, 12), (4, 12), (-6, 3))
        return wedge.extrude(26).rotate((90, 0, 90)).translate((-13, 0, 0))
    if kind == "crate":
        b = box(13, 13, 13 + SINK, foot)
        for k in range(4):
            dent = (square(-4.6, 2, 4.6, 11) - line2((-4.6, 2), (4.6, 11), 1.8)).extrude(2).rotate((90, 0, 0)).translate((0, -5.7, 0))
            b -= dent.rotate((0, 0, 90.0 * k))
        return b
    if kind == "sandbag":
        bags = []
        for row, n in enumerate((3, 2, 1)):
            for k in range(n):
                s = CrossSection.square((8, 4)).translate((-4, -2)).offset(2, JoinType.Round, 2.0, 24)
                b = Manifold.batch_hull([s.offset(-1.2, JoinType.Round).extrude(0.1), s.extrude(2).translate((0, 0, 1.2)),
                                         s.offset(-1.2, JoinType.Round).extrude(0.1).translate((0, 0, 4.4))])
                bags.append(b.translate(((k - (n - 1) / 2) * 11.4, 0, row * 4.0)))
        return union([*bags, box(30, 5, 1 + SINK, foot)])
    if kind == "cone":
        return union([box(11, 11, 1.6 + SINK, foot), cyl(13, 4, 1.2, 1.5)])
    if kind == "torch":
        return union([cyl(3 + SINK, 4, z=foot), cyl(20, 1.8, z=0), cyl(4, 1.8, 4.6, 19), cyl(2, 4.6, z=22.9), cyl(8, 3.4, 0.6, 24.8, 12)])
    if kind == "beacon":
        return union([cyl(4 + SINK, 5, z=foot, n=6), cyl(18, 2.2, z=3), cyl(2, 2.2, 4, 20), cyl(5, 4, z=21.9), cyl(2.5, 4, 1.5, 26.8)])
    if kind == "dish":
        return union([cyl(3 + SINK, 7, z=foot, n=8), cyl(4, 7, 3, 2.9, 8), cyl(10, 2.6, z=6),
                      cyl(8, 2.6, 10.6, 15, 48) - cyl(7.2, 1.4, 9.4, 16.4, 48), cyl(10, 1.2, z=15), Manifold.sphere(1.9, 20).translate((0, 0, 25.5))])
    if kind == "dome":
        ball = Manifold.sphere(13, 64).trim_by_plane((0, 0, 1), 0)
        ribs = union([box(27, 1.4, 14).rotate((0, 0, 45.0 * k)) for k in range(4)]) ^ Manifold.sphere(13.7, 64)
        return union([cyl(2 + SINK, 15, z=foot, n=48), ball.translate((0, 0, 1.5)), ribs.translate((0, 0, 1.5)),
                      prism(poly((-4, foot), (4, foot), (4, 6), (2, 9), (-2, 9), (-4, 6)), 5).translate((0, -14, 0))])
    if kind == "crystal":
        def spike(h, r, tilt, turn, x):
            return (cyl(h * .7, r, z=-4, n=6) + cyl(h * .3, r, 0.5, h * .7 - 4.01, 6)).rotate((0, tilt, turn)).translate((x[0], x[1], 0))
        m = union([spike(27, 3.6, 4, 20, (0, 0)), spike(20, 2.8, 22, 10, (3, 1)), spike(17, 2.6, 24, 140, (-2.5, 2)), spike(15, 2.4, 26, 255, (0, -3)),
                   cyl(2.5 + SINK, 7, 5, foot, 7)])
        return m.trim_by_plane((0, 0, 1), foot)
    if kind == "barrel":
        return union([cyl(7.5 + SINK, 4.8, 5.8, foot), cyl(7, 5.8, 4.8, 5.4), cyl(1.2, 5.9, z=2.2), cyl(1.2, 5.9, z=8.2)])
    if kind == "bollard":
        return union([cyl(1.5 + SINK, 5, z=foot), cyl(8, 3, z=0), cyl(2, 3, 5, 7), cyl(1.6, 5, z=8.9), cyl(1.4, 5, 3.2, 10.4)])
    if kind == "lighthouse":
        return union([cyl(3 + SINK, 10.5, z=foot, n=8), cyl(38, 8, 5, 2.9, 48), cyl(2.5, 5, 7.5, 40.8, 48), cyl(1.5, 7.5, z=43.2, n=48),
                      cyl(8, 4.2, z=44.6, n=8), cyl(1.8, 4.2, 6, 51, 8), cyl(5.5, 6, 0.8, 52.7, 8)])
    if kind == "signal":
        head = box(6, 6, 17, 27) + Manifold.batch_hull([cyl(0.1, 1.8, z=24.5), box(6, 6, 0.1, 27)]) + box(7.6, 7.6, 1.2, 43.9).translate((0, 0, 0))
        eyes = union([Manifold.cylinder(1.2, 1.9, 1.9, 24).rotate((90, 0, 0)).translate((0, -2, z)) for z in (30, 35.3, 40.6)])
        return union([cyl(3 + SINK, 4.5, z=foot), cyl(26, 1.8, z=0), head - union([eyes, eyes.rotate((0, 0, 180))])])
    if kind == "hydrant":
        arm = Manifold.cylinder(11, 1.7, 1.7, 24, True).rotate((0, 90, 0)).translate((0, 0, 8.5))
        return union([cyl(1.6 + SINK, 4.6, z=foot), cyl(11, 3.3, z=0), cyl(1, 3.3, 4, 10), cyl(1, 4, z=10.9), Manifold.sphere(3.4, 32).trim_by_plane((0, 0, 1), 0).translate((0, 0, 11.8)),
                      cyl(1.5, 1.2, z=14.8, n=6), arm])
    if kind == "snowman":
        balls = union([Manifold.sphere(r, 40).translate((0, 0, z)) for r, z in ((8, 5.6), (5.8, 15), (4.4, 22.4))]).trim_by_plane((0, 0, 1), 0)
        nose = Manifold.cylinder(4, 1.1, 0.5, 12).rotate((90, 0, 0)).translate((0, -3.8, 22.6))
        return union([balls, cyl(1 + SINK, 6.2, z=foot), cyl(1.2, 5, z=25.4), cyl(5, 3.2, z=26), nose])
    if kind == "lantern":
        room = box(8.4, 8.4, 7, 16.4)
        for turn in (0, 90):
            room -= prism(poly((-1.8, 17.8), (1.8, 17.8), (1.8, 20.2), (0, 22), (-1.8, 20.2)), 3).translate((0, -4.2, 0)).rotate((0, 0, turn))
        return union([cyl(3 + SINK, 6.5, z=foot, n=6), cyl(11, 2.6, z=2), Manifold.batch_hull([cyl(0.1, 2.6, z=11), box(9.6, 9.6, 0.1, 15)]), box(9.6, 9.6, 1.5, 15),
                      room, Manifold.batch_hull([box(8.4, 8.4, 0.1, 23.2), box(13, 13, 0.1, 25.5)]), Manifold.batch_hull([box(13, 13, 0.8, 25.5), box(3, 3, 0.1, 30)]),
                      cyl(3, 1.6, 0.8, 29.9)])
    if kind == "torii":
        legs = [cyl(3 + SINK, 4, z=foot).translate((x, 0, 0)) + cyl(30, 2.4, z=0).translate((x, 0, 0)) for x in (-11.5, 11.5)]
        beam = prism(poly((-15.5, 22.5), (15.5, 22.5), (15.5, 25.5), (-15.5, 25.5)), 3)
        top = prism(poly((-14, 29.5), (14, 29.5), (18.5, 34), (18.5, 35.2), (-18.5, 35.2), (-18.5, 34)), 5.5)
        return union([*legs, beam, top, box(3, 3, 5, 25)])
    rng = np.random.default_rng(5)
    p = rng.normal(size=(26, 3))
    p = p / np.linalg.norm(p, axis=1, keepdims=True) * [9, 7, 8] * rng.uniform(0.8, 1, (26, 1))
    p[:, 2] = np.maximum(p[:, 2], -SINK)
    ring = np.array([[8 * math.cos(t), 6 * math.sin(t), -SINK] for t in np.arange(8) * math.pi / 4])
    return Manifold.hull_points(np.vstack([p, ring]))


def line2(p, q, w):
    p, q = np.array(p, float), np.array(q, float)
    e = (q - p) / np.linalg.norm(q - p)
    n = np.array([-e[1], e[0]]) * w / 2
    return CrossSection(np.array([p - n, q - n, q + n, p + n]))


def post(style, h):
    f = -SINK
    if style == "iron":
        return union([box(4, 4, h + 1 + SINK, f), cyl(3, 2, 0.6, h + 1, 16)])
    if style == "wood":
        return union([box(4.5, 4.5, h + SINK, f), Manifold.batch_hull([box(4.5, 4.5, 0.1, h - 0.1), box(1, 1, 0.1, h + 1.6)])])
    if style == "wall":
        return union([box(8, 8, h + 2 + SINK, f), Manifold.batch_hull([box(8, 8, 0.1, h + 1.9), box(4, 4, 0.1, h + 3.9)])])
    if style == "balustrade":
        return union([box(7, 7, h + 1.5 + SINK, f), cyl(1.5, 2, z=h + 1.4), Manifold.sphere(2.6, 24).translate((0, 0, h + 4.2))])
    if style == "tech":
        return union([box(5, 5, h + 1 + SINK, f), Manifold.batch_hull([box(5, 5, 0.1, h + 0.9), box(3, 3, 0.1, h + 1.9)])])
    return cyl(h + 1 + SINK, 2.2, z=f)


def panel(style, L, h):
    """一段围栏（沿 x 从 0 到 L），不含两端立柱。"""
    f = -SINK
    parts = []
    if style == "iron":
        parts = [square(0, f, L, 1.6), square(0, h - 4, L, h - 2)]
        n = max(1, int(round(L / 5)))
        for k in range(1, n):
            x = L * k / n
            parts.append(poly((x - .9, 0), (x + .9, 0), (x + .9, h - .8), (x, h + .6), (x - .9, h - .8)))
        return prism(CrossSection.batch_boolean(parts, OpType.Add), 2.0)
    if style == "wood":
        n = max(1, int(round(L / 7)))
        for k in range(n):
            x = L * (k + .5) / n
            parts.append(poly((x - 2.4, f), (x + 2.4, f), (x + 2.4, h - 2.4), (x, h), (x - 2.4, h - 2.4)))
        rails = [square(0, .28 * h, L, .28 * h + 2.2), square(0, .66 * h, L, .66 * h + 2.2)]
        return prism(CrossSection.batch_boolean(parts, OpType.Add), 1.8) + \
            prism(CrossSection.batch_boolean(rails, OpType.Add), 1.8).translate((0, .8, 0))
    if style == "wall":
        cap = Manifold.batch_hull([prism(square(0, h - 2.5, L, h - 2.4), 5), prism(square(0, h - 1.5, L, h), 7)])
        body = prism(square(0, f, L, h - 2.4), 5)
        cuts = []
        rows = max(1, int((h - 2.5) // 4))
        for r in range(rows):                                     # 砖缝
            z = (h - 2.5) * (r + 1) / rows
            if r < rows - 1:
                cuts.append(square(0, z - .3, L, z + .3))
            for x in np.arange(4 if r % 2 else 8, L, 8.0):
                cuts.append(square(x - .3, z - (h - 2.5) / rows, x + .3, z))
        if cuts:
            g = CrossSection.batch_boolean(cuts, OpType.Add)
            body -= prism(g, 1.0).translate((0, 2.5, 0)) + prism(g, 1.0).translate((0, -2.5, 0))
        return body + cap
    if style == "balustrade":
        n = max(1, int(round(L / 7)))
        out = [prism(square(0, f, L, 2), 5)]
        for k in range(n):
            x = L * (k + .5) / n
            t = h - 5
            out += [m.translate((x, 0, 0)) for m in (cyl(t * .35, 1.5, 2.4, 2, 16), cyl(t * .4, 2.4, 1.2, 2 + t * .35, 16),
                                                     cyl(t * .25 + .1, 1.2, 2.2, 2 + t * .75, 16))]
        out.append(prism(square(0, h - 3, L, h), 5))
        return union(out)
    if style == "tech":
        n = max(1, int(round(L / (h - 4))))
        w = L / n
        for k in range(n):
            parts.append(line2((w * k, 1), (w * (k + .5), h - 2), 1.8))
            parts.append(line2((w * (k + .5), h - 2), (w * (k + 1), 1), 1.8))
        parts += [square(0, f, L, 2), square(0, h - 2.4, L, h)]
        return prism(CrossSection.batch_boolean(parts, OpType.Add) ^ square(0, f, L, h), 2.2)
    bars = [square(0, h * k, L, h * k + 2) for k in (.3, .62, .94)]
    return prism(CrossSection.batch_boolean(bars, OpType.Add), 2.0) + prism(square(0, f, L, 1), 2.4)


PITCH = {"iron": 30.0, "wood": 28.0, "wall": 48.0, "balustrade": 42.0, "rail": 18.0, "tech": 36.0}


def fence(d, extra=()):
    """折线围栏。extra 是必须立柱的位置（拼缝处），切开后两边各留半根，悬空的横杆不会断。"""
    pts = [np.array(p, float) for p in d["pts"]]
    if d["closed"]:
        pts.append(pts[0])
    h, style, out = d["h"], d["style"], []
    must, ends, rest = [], [], []                                 # 拼缝处的立柱必须有，其次是端点，其余太挤就省掉
    for k, (a, b) in enumerate(zip(pts, pts[1:])):
        L = float(np.linalg.norm(b - a))
        if L < 1:
            continue
        ang = math.degrees(math.atan2(*(b - a)[::-1]))
        out.append(panel(style, L, h).rotate((0, 0, ang)).translate((*a, 0)))
        n = max(1, math.ceil(L / PITCH[style] - 0.2))
        for s in extra:
            t = float((s - a) @ (b - a)) / L
            if 0 <= t <= L and np.linalg.norm(a + (b - a) * t / L - s) < 0.5:
                must.append((a + (b - a) * t / L, ang))
        for q in range(n + 1):
            tip = not d["closed"] and (k == 0 and q == 0 or k == len(pts) - 2 and q == n)
            (ends if tip else rest).append((a + (b - a) * q / n, ang))
    done = []
    for group_, gap in ((must, 2.5), (ends, 5.0), (rest, 8.5)):
        for p, ang in group_:
            if all(np.linalg.norm(p - q) > gap for q in done):
                done.append(p)
                out.append(post(style, h).rotate((0, 0, ang)).translate((*p, 0)))
    return union(out)


def parse(items):
    """检查并规范化用户给的布置。"""
    def num(v, lo, hi, what):
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise DecorError(f"装饰的{what}要填数字")
        if not (math.isfinite(v) and lo <= v <= hi):
            raise DecorError(f"装饰的{what}要在 {lo:g} 到 {hi:g} 之间")
        return v
    if not isinstance(items, list) or len(items) > MAX_ITEMS:
        raise DecorError(f"装饰布置应是一个列表，最多 {MAX_ITEMS} 件")
    out = []
    for d in items:
        if not isinstance(d, dict):
            raise DecorError("装饰布置的格式不对")
        kind = d.get("type")
        if kind == "fence":
            if d.get("style") not in FENCES:
                raise DecorError(f"围栏样式只能是 {'、'.join(FENCES)}")
            pts = d.get("pts")
            if not isinstance(pts, list) or not 2 <= len(pts) <= 200 or any(not isinstance(p, list) or len(p) != 2 for p in pts):
                raise DecorError("围栏至少要有两个点")
            out.append(dict(type=kind, style=d["style"], h=num(d.get("h", 16), 8, 60, "围栏高度"), closed=bool(d.get("closed")),
                            pts=[[num(v, -2000, 2000, "位置") for v in p] for p in pts]))
        elif kind in ITEMS:
            out.append(dict(type=kind, x=num(d.get("x"), -2000, 2000, "位置"), y=num(d.get("y"), -2000, 2000, "位置"),
                            r=num(d.get("r", 0), -3600, 3600, "角度"), s=num(d.get("s", 1), 0.6, 3, "大小")))
        else:
            raise DecorError(f"不认识的装饰：{kind!r}")
    return out


_cache = {}


def make(d, extra=()):
    """一件装饰的实体，z = 0 是地面。"""
    if d["type"] == "fence":
        return fence(d, extra)
    if d["type"] not in _cache:
        _cache[d["type"]] = item(d["type"])
    s = d["s"]
    m = _cache[d["type"]].scale((s, s, s))
    if s > 1:                                                     # 放大后扎进底板的部分不能太深
        m = m.trim_by_plane((0, 0, 1), -SINK)
    return m.rotate((0, 0, d["r"])).translate((d["x"], d["y"], 0))


def name(d):
    return FENCES[d["style"]] if d["type"] == "fence" else ITEMS[d["type"]]


def group(d):
    return "plant" if d["type"] in GREEN else "prop" if d["type"] in SMALL else "deco"


def unpack(layout):
    """布置文件可以是单纯的列表，也可以是 {"theme":…, "mount":…, "items":[…]}。返回 (要覆盖的设置, 列表)。"""
    if isinstance(layout, dict):
        return {k: layout[v] for k, v in (("decor_theme", "theme"), ("decor_mount", "mount")) if v in layout}, layout.get("items", [])
    return {}, layout


def loose(d):
    """插装用：不带位置的摆件。脚下是一片 2 mm 厚、比底脚大一圈的圆角底片，平放着打不用支撑。返回 (实体, 底片轮廓)。"""
    m = make({**d, "x": 0.0, "y": 0.0, "r": 0.0})
    pad = m.slice(-0.05).hull().offset(2.2, JoinType.Round, 2.0, 32)
    puck = Manifold.batch_hull([pad.offset(-0.5, JoinType.Round, 2.0, 32).extrude(0.01).translate((0, 0, -SINK)),
                                pad.extrude(SINK - 0.5).translate((0, 0, 0.5 - SINK))])
    return m.trim_by_plane((0, 0, 1), -0.01) + puck, pad


def place(d, shape):
    """把 loose() 的结果（实体或轮廓）放到位。"""
    if isinstance(shape, CrossSection):
        return shape.rotate(d["r"]).translate((d["x"], d["y"]))
    return shape.rotate((0, 0, d["r"])).translate((d["x"], d["y"], 0))


def catalogue():
    """界面用的清单：名字、尺寸、主题。"""
    size = {}
    for k in ITEMS:
        m = make(dict(type=k, x=0, y=0, r=0, s=1)).trim_by_plane((0, 0, 1), 0)
        b, p = m.bounding_box(), np.vstack(m.project().to_polygons())
        half = np.abs(p).max(0)
        long = half[0] > 1.5 * half[1]
        r = float(half[0] if long else np.hypot(*p.T).max())
        size[k] = [round(r + .5, 1), round(b[5] + 1, 1), round(float(half[1] if long else r) + .5, 1), int(long)]
    return dict(names=ITEMS, fences=FENCES, size=size, role=ROLE, scene=SCENE, themes=THEMES)
