"""减重与加固：识别细长突出件，并在壳面上生成随风险变化的 Voronoi 镂空。

1. 突出件：对积木实体做形态学开运算，三个方向截面都比 fragile_thickness 细、
   且伸出主体足够远的部分就是突出件。
2. 孔位：在壳面上做加权质心 Voronoi 剖分（Lloyd 迭代）。距离同时计入位置和法向（六维），
   所以单元不会跨过折角；靠近突出件的地方单元更小。
3. 开孔：每个单元收缩出筋宽，再用半平面把碰到折角、法兰、加固区的部分切掉，最后倒圆角。
"""
import numpy as np
import trimesh
from manifold3d import CrossSection, JoinType, Manifold, OpType
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from scipy.spatial import cKDTree


class Fragile:
    """积木上的细长突出件。points 是突出件的体素中心，groups 是逐件的点集。"""

    def __init__(self, pts, thickness, reach):
        lo = pts.min(0)
        size = np.ptp(pts, axis=0)
        self.v = v = max(1.0, float((size.prod() / 8e6) ** (1 / 3)))
        self.lo = lo - 2 * v
        ij = np.floor((pts - self.lo) / v).astype(int)
        solid = np.zeros(ij.max(0) + 3, bool)
        solid[tuple(ij.T)] = True
        # 积木是空心的：三个方向上都被夹在中间的格子视为实体
        between = np.ones_like(solid)
        for ax in range(3):
            between &= np.maximum.accumulate(solid, ax) & \
                np.flip(np.maximum.accumulate(np.flip(solid, ax), ax), ax)
        solid |= between
        self.solid = solid
        # 细杆在三个方向的截面里都放不下直径为 thickness 的圆盘；薄板至少有一个方向放得下，不算突出件
        far_apart = [np.where(np.arange(3) == ax, 1e4, 1.0) for ax in range(3)]
        depth = [distance_transform_edt(solid, sampling=f) * v for f in far_apart]
        self.mask = np.zeros_like(solid)
        r = thickness / 2
        for _ in range(4):
            body = np.zeros_like(solid)
            for f, d in zip(far_apart, depth):
                core = d > r
                if core.any():
                    body |= distance_transform_edt(~core, sampling=f) * v <= r + v
            body &= solid
            if body.any():
                away = distance_transform_edt(~body) * v
                lab, n = label(solid & ~body, np.ones((3, 3, 3)))
                far = np.zeros(n + 1)
                np.maximum.at(far, lab.ravel(), away.ravel())
                good = (far > reach) & (np.bincount(lab.ravel(), minlength=n + 1) >= 6)
                good[0] = False
                mask = good[lab]
                if mask.sum() < 0.3 * solid.sum():                # 整个模型都很细时放宽标准
                    self.mask = mask
                    break
            r *= 0.7
        lab, n = label(self.mask, np.ones((3, 3, 3)))
        idx = np.argwhere(self.mask)
        self.points = (idx + 0.5) * v + self.lo
        ids = lab[tuple(idx.T)]
        self.groups = [self.points[ids == k] for k in range(1, n + 1)]

    def contains(self, p):
        """p 是否落在突出件上（容差一格）。"""
        if len(self.points) == 0:
            return np.zeros(len(p), bool)
        return cKDTree(self.points).query(p, distance_upper_bound=1.8 * self.v)[0] < np.inf

    def local(self, z, sign):
        """换到半壳的局部坐标。"""
        f = np.array([1, 1, sign])
        return (self.points - [0, 0, z]) * f, [(g - [0, 0, z]) * f for g in self.groups]


def zones(groups, radius):
    """每个突出件外扩 radius 的凸包，壳在里面加厚。"""
    ball = trimesh.creation.icosphere(subdivisions=1, radius=radius).vertices
    out = []
    for g in groups:
        if len(g) > 40:                                           # 只留凸包顶点，省时间
            dirs = trimesh.creation.icosphere(subdivisions=2).vertices
            g = g[np.unique((g @ dirs.T).argmax(0))]
        out.append(Manifold.hull_points((g[:, None] + ball[None]).reshape(-1, 3)))
    return Manifold.batch_boolean(out, OpType.Add) if out else Manifold()


def surface_points(outer, limits, spacing):
    g = outer.trim_by_plane((0, 0, 1), 0.05).to_mesh()
    mesh = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=False)
    keep = ~((mesh.face_normals[:, 2] < -0.9) & (mesh.triangles_center[:, 2] < 0.1))
    mesh.update_faces(keep)                                       # 去掉分型面上的切口
    p, f = trimesh.sample.sample_surface(mesh, int(mesh.area / spacing ** 2 * 2), seed=1)
    n = mesh.face_normals[f]
    ok = np.ones(len(p), bool)
    for ax, (a, b) in enumerate(limits):
        ok &= (p[:, ax] > a) & (p[:, ax] < b)
    p, n = np.asarray(p[ok]), n[ok]
    if len(p) < 50:
        return p, n
    nb = cKDTree(p).query(p, k=24, workers=-1)[1]                 # 平滑掉网格台阶造成的法向抖动
    m = n[nb]
    w = (np.einsum("ijk,ik->ij", m, n) > 0.4)[..., None]
    n = (m * w).sum(1)
    return p, n / np.linalg.norm(n, axis=1, keepdims=True)


def perforate(half, limits, fragile_pts, cfg, keep_out):
    """返回要从壳上减去的所有孔。"""
    L, wall = cfg["lighten"], cfg["shell"]["wall"]
    ft, strut = cfg["joint"]["flange_thickness"], L["strut"]
    big, small = L["cell_size"], max(L["cell_size"] * 0.6, strut + 4)
    H = np.where(half.outer_map > 0, half.outer_map, 0)
    total = (np.abs(np.diff(H, axis=0)).sum() + np.abs(np.diff(H, axis=1)).sum()) * half.grid.res + (H > 0).sum() * half.grid.res ** 2
    step = float(np.clip((total / 6e5) ** 0.5, 1.0, 2.0))         # 大壳放宽采样间距，控制内存和时间
    p, n = surface_points(half.outer, limits, step)
    if len(p) < 50:
        return Manifold(), 0
    banned = (p[:, 2] < ft + strut / 2) & (n[:, 2] < 0.7)
    if half.pad_mask.any():                                       # 垫块背后保持实心
        ij = np.round((p[:, :2] - half.grid.lo) / half.grid.res).astype(int).clip(0, half.grid.n - 1)
        banned |= binary_dilation(half.pad_mask, iterations=2)[tuple(ij.T)]
    size = np.full(len(p), float(big))
    if len(fragile_pts):
        d = cKDTree(fragile_pts).query(p, workers=-1)[0]
        banned |= d < keep_out
        size = small + (big - small) * np.clip((d - keep_out) / 25, 0, 1)

    # 加权质心 Voronoi：单元边长正比于 density^(-1/4)
    beta = 0.8 * big
    q = np.hstack([p, n * beta])
    rng = np.random.default_rng(3)
    area = 0.5 * step ** 2                                                   # 每个采样点代表的面积
    count = max(1, int((area / (0.87 * size ** 2)).sum()))
    prob = size ** -2.0
    seeds = q[rng.choice(len(q), min(count, len(q)), replace=False, p=prob / prob.sum())]
    weight = size ** -4.0
    for _ in range(25):
        own = cKDTree(seeds).query(q, workers=-1)[1]
        mass = np.bincount(own, weight, len(seeds))
        seeds = np.stack([np.bincount(own, weight * q[:, k], len(seeds)) for k in range(6)], 1)
        seeds = seeds[mass > 0] / mass[mass > 0, None]

    # 种子落回壳面
    at = cKDTree(q).query(seeds)[1]
    c, normal = p[at], n[at]
    surf, tree = cKDTree(p), cKDTree(c)
    near = tree.query(c, k=min(16, len(c)))[1].reshape(len(c), -1)
    holes = []
    R = big * 1.1
    g = np.arange(-R, R + 0.01, 0.9)
    pix = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    pix = pix[np.hypot(*pix.T) <= R]
    for i in range(len(c)):
        w = normal[i]
        u = np.cross(w, [0, 0, 1.0] if abs(w[2]) < 0.9 else [1.0, 0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        frame = np.stack([u, v])
        planes = []                                               # (方向, 距离)：保留 x·dir <= dist
        for k in near[i]:
            if k == i or normal[k] @ w < 0.6:
                continue
            e = frame @ (c[k] - c[i])
            d = np.linalg.norm(e)
            if d > 1e-6:
                planes.append((e / d, d / 2 - strut / 2))
        inside = np.ones(len(pix), bool)
        for d, r in planes:
            inside &= pix @ d <= r + strut / 2
        cand = pix[inside]
        if len(cand) == 0:
            continue
        dist, j = surf.query(c[i] + cand @ frame, distance_upper_bound=3 * step)
        hit = np.minimum(j, len(p) - 1)
        off = np.abs((p[hit] - c[i]) @ w)
        bad = cand[(dist > 1.3 * step) | (off > 1.3) | (n[hit] @ w < 0.8) | banned[hit]]
        for _ in range(16):                                       # 逐个用半平面切掉不能开孔的地方
            if len(bad) == 0:
                break
            r = np.hypot(*bad.T)
            k = r.argmin()
            if r[k] < strut:
                planes = None
                break
            d = bad[k] / r[k]
            planes.append((d, r[k] - strut / 2))
            bad = bad[bad @ d < r[k] - 1e-6]
        if planes is None or len(bad):
            continue
        cs = outline(planes, R)
        if cs is not None:
            holes.append([planes, np.stack([u, v, w, c[i]], 1), cs])

    holes = widen_struts(holes, R, strut, wall)
    prisms = [cs.extrude(wall + 3.0).translate((0, 0, -wall - 1.5)).transform(M) for _, M, cs in holes]
    return (Manifold.batch_boolean(prisms, OpType.Add) if prisms else Manifold()), len(prisms)


def outline(planes, R):
    """半平面围成的孔，倒圆角；太小或太窄时返回 None。"""
    poly = np.array([[-R, -R], [R, -R], [R, R], [-R, R]])
    for d, r in planes:
        poly = clip(poly, d, r)
        if len(poly) < 3:
            return None
    cs = CrossSection([poly]).offset(-1.5, JoinType.Miter).offset(1.5, JoinType.Round, 2.0, 16)
    return None if cs.is_empty() or cs.area() < 12 else cs


def widen_struts(holes, R, strut, wall):
    """跨折角的相邻孔在各自平面里看不出彼此有多近，这里按三维距离让它们各自退让。"""
    for step in range(13):
        P, own, flat = [], [], []
        for i, (_, M, cs) in enumerate(holes):
            for ring in cs.to_polygons():
                ring = np.asarray(ring)
                nxt = np.roll(ring, -1, 0)
                k = np.maximum(np.ceil(np.linalg.norm(nxt - ring, axis=1) / 0.5).astype(int), 1)
                t = np.concatenate([np.arange(m) / m for m in k])[:, None]
                q = np.repeat(ring, k, 0) * (1 - t) + np.repeat(nxt, k, 0) * t
                for h in (0.0, -wall):                            # 壁的外侧和内侧都要够宽
                    P.append(q @ M[:, :2].T + M[:, 2] * h + M[:, 3])
                    own.append(np.full(len(q), i))
                    flat.append(q)
        if not P:
            return holes
        P, own, flat = np.concatenate(P), np.concatenate(own), np.concatenate(flat)
        pairs = cKDTree(P).query_pairs(strut * 0.9, output_type="ndarray")
        pairs = pairs[own[pairs[:, 0]] != own[pairs[:, 1]]]
        if len(pairs) == 0:
            return holes
        gap = np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1)
        close = {}                                                # 每对孔只看最近的一处
        for k in np.argsort(gap):
            a, b = pairs[k]
            close.setdefault((min(own[a], own[b]), max(own[a], own[b])), (a, b, gap[k]))
        dead = set()
        for a, b, d in close.values():
            if step == 12:                                        # 仍不达标就去掉较小的那个
                dead.add(min(own[a], own[b], key=lambda i: holes[i][2].area()))
                continue
            for me, other in ((a, b), (b, a)):
                hole = holes[own[me]]
                e = (P[other] - hole[1][:, 3]) @ hole[1][:, :2] - flat[me]
                n = np.linalg.norm(e)
                if n < 0.3:                                       # 正对着重叠，改向自己的中心退
                    e, n = flat[me], np.linalg.norm(flat[me])
                e = e / max(n, 1e-6)
                hole[0].append((e, flat[me] @ e - max((strut - d) / 2, 0.2)))
        kept = []
        for i, (planes, M, cs) in enumerate(holes):
            if i not in dead and (cs := outline(planes, R)) is not None:
                kept.append([planes, M, cs])
        holes = kept
    return holes


def clip(poly, d, r):
    """凸多边形保留 x·d <= r 的一侧。"""
    s = poly @ d - r
    out = []
    for k in range(len(poly)):
        a, b, sa, sb = poly[k - 1], poly[k], s[k - 1], s[k]
        if (sa <= 0) != (sb <= 0):
            out.append(a + (b - a) * sa / (sa - sb))
        if sb <= 0:
            out.append(b)
    return np.array(out).reshape(-1, 2)
