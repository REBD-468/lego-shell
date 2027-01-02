"""稳定性分析：接触力可行性（wrench feasibility，机器人抓取与登月器着陆分析常用的方法）。

模型看作刚体，底座给它一组单向接触（只能推、不能拉）。对每个水平方向 d 解一个线性规划：
    求最大的侧向加速度 a，使得存在一组接触力，同时平衡重力、惯性力 a·d 以及它们的力矩。
承重面用库仑摩擦锥（8 棱锥近似）；嵌入坑的侧壁只算法向力，不算摩擦。
结果 a（单位 g）等价于能承受的倾斜角 atan(a)，滑动、倾倒和侧壁挡力都已包含在内。

取保守值的地方：
- 坑壁和积木之间有约 1 mm 间隙，所以推向 d 时只有迎面的侧壁起作用，对面的不算，避免虚假的夹持力矩。
- 侧壁总力不超过模型重量的 3 倍；细长突出件旁边的侧壁不算。
- “保守”结果把摩擦系数打 6 折、重心抬高 10%，并朝不利方向偏移估算误差。
"""
import math

import numpy as np
import trimesh
from scipy.optimize import linprog

WALL_LIMIT = 3.0


def contacts(mesh, tree, fragile_tree, seed=0):
    """从底座网格上找出接触点。返回 (承重点, 法向, 侧壁点, 法向)，法向指向模型。"""
    p, f = trimesh.sample.sample_surface(mesh, int(np.clip(mesh.area * 3, 20000, 300000)), seed=seed)
    p, n = np.asarray(p), mesh.face_normals[f]
    up = n[:, 2] > 0.5
    d, i = tree.query(p, distance_upper_bound=2.6, workers=-1)
    hit = np.isfinite(d)
    toward = np.zeros(len(p))
    toward[hit] = np.einsum("ij,ij->i", tree.data[i[hit]] - p[hit], n[hit]) / np.maximum(d[hit], 1e-6)
    # 斜面上 1 mm 的侧向间隙会变成竖直间隙，模型稍微下沉就会贴上
    floor = hit & up & (d < 1.6) & (toward > 0.5)
    wall = hit & (np.abs(n[:, 2]) < 0.5) & (toward > 0.7)
    if fragile_tree is not None and wall.any():
        k = np.flatnonzero(wall)
        wall[k[fragile_tree.query(p[k])[0] < 3.0]] = False
    fp, fn = thin(p[floor], n[floor], 70)
    wp, wn = p[wall], n[wall]
    if len(wp):                                                   # 每 4 mm、每个朝向留最高的一点
        ang = np.round(np.arctan2(wn[:, 1], wn[:, 0]) / (math.pi / 4)).astype(int) % 8
        order = np.argsort(-wp[:, 2])
        key = np.column_stack([np.floor(wp[:, :2] / 4).astype(int), ang])[order]
        first = order[np.unique(key, axis=0, return_index=True)[1]]
        wp, wn = wp[first], wn[first].copy()
        wn[:, 2] = 0
        wn /= np.linalg.norm(wn, axis=1, keepdims=True)
        if len(wp) > 160:
            keep = np.random.default_rng(0).permutation(len(wp))[:160]
            wp, wn = wp[keep], wn[keep]
    return fp, fn, wp, wn


def thin(p, n, count):
    """先保留各方向最外侧的点，再用最远点采样补足。"""
    if len(p) <= count:
        return p, n
    t = np.arange(24) * math.pi / 12
    keep = list(np.unique((p[:, :2] @ np.stack([np.cos(t), np.sin(t)])).argmax(0)))
    d = np.min([np.linalg.norm(p - p[k], axis=1) for k in keep], axis=0)
    while len(keep) < count:
        k = int(d.argmax())
        keep.append(k)
        d = np.minimum(d, np.linalg.norm(p - p[k], axis=1))
    return p[keep], n[keep]


def cone(n, mu, sides=8):
    """每个接触点的摩擦锥棱线，形状 (点数, sides, 3)。"""
    a = np.where(np.abs(n[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    u = np.cross(n, a)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(n, u)
    t = np.arange(sides) * 2 * math.pi / sides
    return n[:, None] + mu * (np.cos(t)[None, :, None] * u[:, None] + np.sin(t)[None, :, None] * v[:, None])


def push_limit(touch, com, mu, d):
    """沿水平单位向量 d 推时能承受的最大加速度（g）；连静置都不能平衡时返回 -1。"""
    fp, fn, wp, wn = touch
    if len(fp) < 3:
        return -1.0
    face = wn @ d < -0.3 if len(wp) else np.zeros(0, bool)
    g = cone(fn, mu)
    force = np.concatenate([g.reshape(-1, 3), wn[face]]) if len(wp) else g.reshape(-1, 3)
    arm = np.concatenate([np.repeat(fp, g.shape[1], 0), wp[face]]) if len(wp) else np.repeat(fp, g.shape[1], 0)
    size = 100.0                                                  # 力矩按 100 mm 归一，改善数值条件
    torque = np.cross((arm - com) / size, force)
    A = np.vstack([force.T, torque.T])
    A = np.column_stack([A, np.r_[d, 0, 0, 0]])                # 惯性力作用在重心，不产生力矩
    b = np.array([0, 0, 1.0, 0, 0, 0])
    cost = np.zeros(A.shape[1])
    cost[-1] = -1
    extra = {}
    k = int(face.sum())
    if k:
        row = np.zeros(A.shape[1])
        row[-1 - k:-1] = 1
        extra = dict(A_ub=row[None], b_ub=[WALL_LIMIT])
    r = linprog(cost, A_eq=A, b_eq=b, bounds=[(0, None)] * (A.shape[1] - 1) + [(0, 3.0)], method="highs", **extra)
    return float(r.x[-1]) if r.status == 0 else -1.0


def profile(touch, com, doubt, mu, sides=24):
    """各方向的临界倾斜角（度）。返回 (方向角, 名义值, 保守值)；-1 表示静置就不平衡。"""
    t = np.arange(sides) * 2 * math.pi / sides
    base = touch[0][:, 2].min() if len(touch[0]) else 0.0
    high = com + [0, 0, 0.1 * (com[2] - base)]
    nominal, safe = [], []
    for a in t:
        d = np.array([math.cos(a), math.sin(a), 0.0])
        nominal.append(push_limit(touch, com, mu, d))
        safe.append(push_limit(touch, high + d * doubt, 0.6 * mu, d))
    return t, to_angle(nominal), to_angle(safe)


def to_angle(a):
    a = np.asarray(a)
    return np.where(a < 0, -1.0, np.degrees(np.arctan(np.maximum(a, 0))))


def triple_score(tips, normal, down, com, doubt, mu, radius):
    """快速比较三个托爪的不同组合：每个托爪用 6 个点代替，挡边算一处侧壁。"""
    t = np.arange(6) * math.pi / 3
    a = np.cross(normal, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    ring = 0.6 * radius * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b)
    fp = np.concatenate([p + ring for p, _ in tips])
    wp = np.array([p + np.r_[down * 0.8 * radius, 2.0] for p, lip in tips if lip > 0.12]) if down is not None else np.zeros((0, 3))
    wn = np.tile(np.r_[-down, 0.0], (len(wp), 1)) if len(wp) else np.zeros((0, 3))
    touch = fp, np.tile(normal, (len(fp), 1)), wp.reshape(-1, 3), wn
    return float(profile(touch, com, doubt, mu, 8)[2].min())
