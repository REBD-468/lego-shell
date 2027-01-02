#!/usr/bin/env python3
"""把乐高成品的数字模型变成可 3D 打印、可拆分的保护壳。

用法: python lego_shell.py [--set 7140-1] [--printer 256|220x220x250] [--pieces auto|8|2x1x1x1]
"""
import argparse
import base64
import json
import math
import re
import sys
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import JoinType, Manifold, Mesh, OpType
from scipy.ndimage import binary_dilation, grey_dilation, label
from scipy.spatial import cKDTree

import lighten
import order
import pads
import split
import stand

LDU = 0.4        # 1 LDraw 单位 = 0.4 mm
MAX_POINTS = 12_000_000  # 采样点上限，超过时只取外露表面并放大间距
VIEW_TRIS = 600_000   # 预览里积木的三角形上限，超过时省略最小的面
OUT = -30.0      # 高度图中“此处没有东西”的高度，必须低于 -法兰宽度
AXES = {"z": (0, 1, 2), "x": (1, 2, 0), "y": (2, 0, 1)}


class UserError(Exception):
    pass


# ---------------------------------------------------------------- 读取模型

def builtin_libraries():
    """项目里 ldraw/ 文件夹中的零件库：解压好的目录或 zip，官方库优先。"""
    home = Path(__file__).resolve().parent / "ldraw"
    found = [d for d in (home, home / "ldraw") if (d / "parts").is_dir()]
    zips = sorted(home.glob("*.zip"), key=lambda p: (p.name.lower() != "complete.zip", p.name.lower()))
    return found + zips


class LDraw:
    """读取 LDraw 模型，输出表面采样点（毫米，Z 朝上）。"""

    def __init__(self, path, library, step):
        self.step = step / LDU
        self.files, self.tri_cache, self.pt_cache = {}, {}, {}
        self.missing = set()
        self.dirs, self.zips = [], []
        if library and not Path(library).exists():
            raise UserError(f"找不到 LDraw 零件库：{library}")
        for lib in ([Path(library)] if library else []) + builtin_libraries():
            if lib.is_dir():
                self.dirs += [lib / d for d in
                              ("parts", "p", "models", "", "unofficial/parts", "unofficial/p",
                               "UnOfficial/parts", "UnOfficial/p")]
                continue
            try:
                z = zipfile.ZipFile(lib)
            except (zipfile.BadZipFile, OSError):
                raise UserError(f"零件库 {lib.name} 打不开，可能没下载完整，请重新下载。")
            self.zips.append((z, {n.lower().removeprefix("ldraw/"): n for n in z.namelist()}))
        if path.suffix.lower() == ".io" and zipfile.is_zipfile(path):  # Studio 文件自带的自定义零件
            z = zipfile.ZipFile(path)
            self.zips.append((z, {n.lower().removeprefix("customparts/"): n for n in z.namelist()
                                  if n.lower().startswith("customparts/") and n.lower().endswith(".dat")}))
        self.dirs.append(path.parent)
        self.main = self._load_model(path)

    @staticmethod
    def _key(name):
        return name.strip().lower().replace("\\", "/")

    def _load_model(self, path):
        current, blocks, order = "", {"": []}, []
        for line in read_ldraw_text(path).splitlines():
            m = re.match(r"\s*0\s+FILE\s+(.+)", line)
            if m:
                current = self._key(m[1])
                order.append(current)
                blocks[current] = []
            elif re.match(r"\s*0\s+NOFILE", line):
                current = ""
            else:
                blocks[current].append(line)
        self.files.update(blocks)
        has_geometry = any(l.split()[:1] and l.split()[0] in "134" for l in blocks[""])
        return "" if has_geometry or not order else order[0]

    def _lines(self, key):
        if key in self.files:
            return self.files[key]
        text = None
        for d in self.dirs:
            p = d / key
            if p.is_file():
                text = p.read_text("utf-8", errors="replace")
                break
        if text is None:
            text = next((z.read(names[d + key]).decode("utf-8", "replace") for z, names in self.zips
                         for d in ("parts/", "p/", "models/", "") if d + key in names), None)
        if text is None:
            # 打包过的模型会带目录前缀，例如 parts/3001.dat
            for d in ("parts/", "p/", "models/"):
                if d + key in self.files:
                    return self.files[d + key]
            self.missing.add(key)
            text = ""
        self.files[key] = text.splitlines()
        return self.files[key]

    def _parse(self, key):
        refs, tris = [], []
        for line in self._lines(key):
            t = line.split(None, 14)
            if not t:
                continue
            if t[0] == "1" and len(t) == 15:
                v = np.array(t[2:14], float)
                refs.append((v[3:].reshape(3, 3), v[:3], self._key(t[14])))
            elif t[0] == "3" and len(t) >= 11:
                tris.append(np.array(t[2:11], float).reshape(3, 3))
            elif t[0] == "4" and len(t) >= 14:
                q = np.array(t[2:14], float).reshape(4, 3)
                tris += [q[[0, 1, 2]], q[[0, 2, 3]]]
        return refs, tris

    def _tris(self, key):
        if key not in self.tri_cache:
            self.tri_cache[key] = np.zeros((0, 3, 3))      # 防止循环引用
            refs, tris = self._parse(key)
            out = [np.array(tris).reshape(-1, 3, 3)]
            out += [self._tris(k) @ m.T + p for m, p, k in refs]
            self.tri_cache[key] = np.concatenate(out)
        return self.tri_cache[key]

    def _points(self, key):
        if key not in self.pt_cache:
            self.pt_cache[key] = np.zeros((0, 3), np.float32)
            if key.endswith(".dat"):                       # 零件：同型号只采样一次
                out = sample(self._tris(key), self.step)
            else:
                refs, tris = self._parse(key)
                out = [sample(np.array(tris).reshape(-1, 3, 3), self.step)]
                out += [self._points(k) @ m.T.astype(np.float32) + p.astype(np.float32)
                        for m, p, k in refs]
                out = np.concatenate(out)
            self.pt_cache[key] = out
        return self.pt_cache[key]

    def _count(self, key, memo):
        """按当前间距采样的总点数（只采样零件，不展开实例）。"""
        if key.endswith(".dat"):
            return len(self._points(key))
        if key not in memo:
            memo[key] = 0
            refs, tris = self._parse(key)
            memo[key] = sum(self._count(k, memo) for *_, k in refs) + 4 * len(tris)
        return memo[key]

    def _placed(self, key, m, p):
        """逐个给出摆好位置的零件采样点，不在内存里保留整个模型。"""
        if key.endswith(".dat"):
            yield self._points(key) @ m.T + p
            return
        refs, tris = self._parse(key)
        if tris:
            yield sample(np.array(tris).reshape(-1, 3, 3), self.step) @ m.T + p
        for a, b, k in refs:
            yield from self._placed(k, m @ a.astype(np.float32), m @ b.astype(np.float32) + p)

    def _stream(self):
        yield from self._placed(self.main, np.eye(3, dtype=np.float32), np.zeros(3, np.float32))

    def points(self):
        fine = self.step
        if self._count(self.main, {}) <= MAX_POINTS:
            p = self._points(self.main) * LDU
        else:
            p = self._outer_points(fine) * LDU
        return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)   # LDraw 的 -Y 朝上

    def _outer_points(self, fine):
        """大模型：先粗采样找出从外面够不着的内部，再只对外露表面细采样。"""
        self.step = 1.5 / LDU
        self.pt_cache.clear()
        rough = np.concatenate(list(self._stream()))
        lo, size = rough.min(0), np.ptp(rough, axis=0)
        v = max(2.0 / LDU, float((size.prod() / 6e7) ** (1 / 3)))
        lo = lo - 3 * v
        ij = np.floor((rough - lo) / v).astype(np.int32)
        solid = np.zeros(ij.max(0) + 4, bool)
        solid[tuple(ij.T)] = True
        lab, _ = label(~solid)
        near = binary_dilation(lab == lab[0, 0, 0], iterations=2)     # 与外界连通的空间，再向里两格
        del lab, solid
        share = near[tuple(ij.T)].mean()
        del rough, ij
        self.step = fine
        for _ in range(6):                                           # 点数仍太多就放大间距，最大 1 mm
            self.pt_cache.clear()
            n = self._count(self.main, {}) * share
            if n <= MAX_POINTS or self.step >= 1.0 / LDU:
                break
            self.step = min(self.step * max(1.1, (n / MAX_POINTS) ** 0.6), 1.0 / LDU)
        out = []
        for p in self._stream():
            p = p.astype(np.float32)
            out.append(p[near[tuple(np.floor((p - lo) / v).astype(np.int32).T)]])
        print(f"        大型模型：只取外露表面，采样间距 {self.step * LDU:.2f} mm")
        return np.concatenate(out)

    # 以下只用于预览：带颜色的三角形

    def _palette(self):
        lines = list(self.files.get("", []))
        for d in self.dirs:
            for p in (d / "LDConfig.ldr", d.parent / "LDConfig.ldr"):
                if p.is_file():
                    lines += p.read_text("utf-8", errors="replace").splitlines()
        for z, names in self.zips:
            if "ldconfig.ldr" in names:
                lines += z.read(names["ldconfig.ldr"]).decode("utf-8", "replace").splitlines()
        out = dict(BASIC_COLOURS)
        for line in lines:
            m = re.search(r"!COLOUR\s.*?CODE\s+(\d+)\s+VALUE\s+#([0-9A-Fa-f]{6})", line)
            if m:
                out[int(m[1])] = int(m[2], 16)
        return out

    def _coloured(self, key, cache, cap):
        """返回 (三角形, 颜色号)，16 表示沿用上一级颜色。"""
        if key in cache:
            return cache[key]
        cache[key] = (np.zeros((0, 3, 3), np.float32), np.zeros(0, int))
        T, C = [], []
        for line in self._lines(key):
            t = line.split(None, 14)
            if not t or t[0] not in ("1", "3", "4"):
                continue
            code = int(t[1], 0)
            if t[0] == "1" and len(t) == 15:
                v = np.array(t[2:14], np.float32)
                child = self._key(t[14])
                a, c = self._coloured(child, cache, cap)
                if child.endswith(".dat") and not key.endswith(".dat"):
                    a, c = biggest(a, cap, c)
                T.append(a @ v[3:].reshape(3, 3).T + v[:3])
                C.append(np.where(c == 16, code, c))
            elif t[0] == "3" and len(t) >= 11:
                T.append(np.array(t[2:11], np.float32).reshape(1, 3, 3))
                C.append(np.array([code]))
            elif t[0] == "4" and len(t) >= 14:
                q = np.array(t[2:14], np.float32).reshape(4, 3)
                T.append(q[[[0, 1, 2], [0, 2, 3]]])
                C.append(np.array([code, code]))
        if T:
            cache[key] = (np.concatenate(T), np.concatenate(C))
        return cache[key]

    def _count_parts(self, key, seen):
        if key.endswith(".dat"):
            return 1
        if key not in seen:
            seen[key] = 0
            seen[key] = sum(self._count_parts(self._key(t[14]), seen) for t in
                            (l.split(None, 14) for l in self._lines(key)) if len(t) == 15 and t[0] == "1")
        return seen[key]

    def view_tris(self):
        cap = max(150, VIEW_TRIS // max(1, self._count_parts(self.main, {})))
        t, c = self._coloured(self.main, {}, cap)
        pal = self._palette()
        u = np.unique(c)
        rgb = np.array([k & 0xFFFFFF if k >= 0x2000000 else pal.get(int(k), 0x9BA19D)
                        for k in u], int)
        t = t * LDU
        return np.stack([t[..., 0], t[..., 2], -t[..., 1]], -1), rgb[np.searchsorted(u, c)]


# 找不到 LDConfig.ldr 时用的近似颜色
BASIC_COLOURS = {0: 0x1B2A34, 1: 0x1E5AA8, 2: 0x00852B, 4: 0xB40000, 7: 0x8A928D, 8: 0x545955,
                 14: 0xFAC80A, 15: 0xF4F4F4, 19: 0xD7BA8C, 70: 0x5F3109, 71: 0x969696, 72: 0x646464}


def biggest(tris, limit, *extra):
    if len(tris) > limit:
        area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        keep = np.sort(np.argpartition(-area, limit)[:limit])
        tris, extra = tris[keep], [e[keep] for e in extra]
    return (tris, *extra)


def read_ldraw_text(path):
    if path.suffix.lower() != ".io":
        return path.read_text("utf-8", errors="replace")
    try:                                                   # Studio 的 .io 是一个 zip
        with zipfile.ZipFile(path) as z:
            names = {n.lower(): n for n in z.namelist()}
            for n in ("model.ldr", "model2.ldr", "modelv2.ldr"):
                if n in names:
                    return z.read(names[n]).decode("utf-8-sig", "replace")
    except zipfile.BadZipFile:
        raise UserError(f"{path.name} 不是有效的 Studio 文件")
    except RuntimeError:                                   # 旧版 Studio 会加密
        raise UserError(f"{path.name} 是加密的旧版 Studio 文件，程序读不了。\n请安装最新版 BrickLink Studio，"
                        f"打开它，用“另存为”存成新的 .io，或用“Export as LDraw”导出 .ldr，再导入新文件。")
    raise UserError(f"{path.name} 里没有找到模型数据")


def sample(tris, step):
    """在三角形上撒点，间距不超过 step，并去掉重复点。"""
    if len(tris) == 0:
        return np.zeros((0, 3), np.float32)
    edge = np.linalg.norm(np.roll(tris, -1, 1) - tris, axis=2)
    k = edge.argmax(1)
    idx = (k[:, None] + np.arange(3)) % 3
    a, b, c = np.moveaxis(np.take_along_axis(tris, idx[:, :, None], 1), 1, 0)
    length = edge.max(1)
    height = np.linalg.norm(np.cross(b - a, c - a), axis=1) / np.maximum(length, 1e-9)
    n = np.stack([np.ceil(length / step), np.ceil(height / step)], 1).astype(int).clip(1)
    out = []
    for n1, n2 in np.unique(n, axis=0):
        sel = (n == (n1, n2)).all(1)
        u, v = np.meshgrid(np.linspace(0, 1, n1 + 1), np.linspace(0, 1, n2 + 1))
        u, v = u.reshape(1, -1, 1), v.reshape(1, -1, 1)
        A, B, C = a[sel][:, None], b[sel][:, None], c[sel][:, None]
        chunk = max(1, 2_000_000 // u.size)
        for i in range(0, len(A), chunk):
            s = slice(i, i + chunk)
            out.append(((1 - v) * (A[s] + u * (B[s] - A[s])) + v * C[s]).reshape(-1, 3))
    p = np.concatenate(out)
    _, first = np.unique(np.round(p / (step / 2)).astype(np.int32), axis=0, return_index=True)
    return p[first].astype(np.float32)


def keep_main_body(pts, view, only_main):
    """找出和主体不相连的东西（旁边的人仔、铭牌），按需去掉。"""
    cell = 2.0
    ij = np.floor((pts[:, :2] - pts[:, :2].min(0)) / cell).astype(int)
    occ = np.zeros(ij.max(0) + 1, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, n = label(occ, np.ones((3, 3)))
    if n == 1:
        return pts, view
    if not only_main:
        print(f"提示    俯视有 {n} 个互不相连的部分；只想包最大的那个，可设 main_body_only = true")
        return pts, view
    ids = lab[ij[:, 0], ij[:, 1]]
    print(f"        已忽略 {n - 1} 个与主体不相连的部分")
    main = np.bincount(lab.ravel())[1:].argmax() + 1
    tris, rgb = view
    t = np.floor((tris.mean(1)[:, :2] - pts[:, :2].min(0)) / cell).astype(int)
    t = t.clip(0, np.array(lab.shape) - 1)
    # 大三角形的中心可能落在采样点之间，只去掉明确属于其它部分的
    near = np.isin(lab[t[:, 0], t[:, 1]], (0, main))
    return pts[ids == main], (tris[near], rgb[near])


def find_model(cfg):
    m = cfg["model"]
    if m["file"]:
        path = Path(m["file"])
        if not path.is_file():
            raise UserError(f"找不到模型文件：{path}")
        return path
    folder, num = Path(m["models_dir"]), str(m["set"]).strip()
    if not num:
        raise UserError("config.toml 里的 model.set 和 model.file 至少要填一个")
    # 编号后面不能紧跟数字，否则 714 会误中 7140
    pat = re.compile(re.escape(num) + r"(?!\d).*\.(mpd|ldr|io|stl|obj|ply|3mf|fbx|glb|gltf)$", re.I)
    hits = sorted(p for p in folder.glob("*") if pat.match(p.name))
    if not hits:
        raise UserError(f"{folder}/ 里没有套装 {num} 的模型。\n"
                        f"可以到 https://library.ldraw.org/omr/sets 搜索并下载，"
                        f"把文件放进 {folder}/，文件名以 {num} 开头。\n"
                        f"没有收录的话，在 BrickLink Studio 里搭好后导出为 LDraw。")
    if len(hits) > 1:
        names = "\n  ".join(p.name for p in hits)
        raise UserError(f"套装 {num} 匹配到多个文件，请用 --file 指定其中一个：\n  {names}")
    return hits[0]


MESH_TYPES = (".stl", ".obj", ".ply", ".3mf", ".fbx", ".glb", ".gltf")


def load_mesh(path, m):
    """读取普通三维模型，返回 (n, 3, 3) 三角形，毫米，Z 朝上。"""
    kind = path.suffix.lower()
    try:
        tris = load_fbx(path) if kind == ".fbx" else \
            np.array(trimesh.load(path, force="mesh").triangles, float)
    except UserError:
        raise
    except Exception as e:
        raise UserError(f"读不了 {path.name}：{e}")
    if len(tris) == 0:
        raise UserError(f"{path.name} 里没有网格")
    up = m["mesh_up"]
    if up not in ("auto", "y", "z"):
        raise UserError("model.mesh_up 只能是 auto、y 或 z")
    if kind in (".glb", ".gltf"):
        tris *= 1000                                       # glTF 规定单位是米、Y 朝上
    if up == "y" or up == "auto" and kind in (".glb", ".gltf"):
        tris = np.stack([tris[..., 0], -tris[..., 2], tris[..., 1]], -1)
    if m["real_size"]:
        tris *= m["real_size"] / np.ptp(tris.reshape(-1, 3), axis=0).max()
    else:
        tris *= m["mesh_scale"]
    size = np.ptp(tris.reshape(-1, 3), axis=0).max()
    if not 10 <= size <= 2000:
        raise UserError(f"模型最长边是 {size:.3g} mm，不像乐高成品的真实尺寸。\n"
                        f"请量一下实物最长边，用 --real-size 填毫米数。")
    return tris


def load_fbx(path):
    try:
        import ufbx
    except ImportError:
        raise UserError("读取 FBX 需要先运行：pip install ufbx")
    scene = ufbx.load_file(str(path), target_axes=ufbx.axes_right_handed_z_up,
                           target_unit_meters=0.001)
    out = []
    for node in scene.nodes:                               # 同一网格可被多个物体引用
        mesh = node.mesh
        if mesh is None:
            continue
        g = node.geometry_to_world
        M = np.array([[c.x, c.y, c.z] for c in (g.c0, g.c1, g.c2, g.c3)])
        v = np.array([[p.x, p.y, p.z] for p in mesh.vertices]) @ M[:3] + M[3]
        idx = np.array(mesh.vertex_indices, int)
        fan = [(f.index_begin, f.index_begin + k, f.index_begin + k + 1)
               for f in mesh.faces for k in range(1, f.num_indices - 1)]
        if fan:
            out.append(v[idx[np.array(fan)]])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def load_points(path, cfg, step):
    if path.suffix.lower() in MESH_TYPES:
        tris = load_mesh(path, cfg["model"])
        shown, = biggest(tris, VIEW_TRIS)
        return sample(tris, step), (shown, np.full(len(shown), 0xC9B27C))
    if path.suffix.lower() not in (".mpd", ".ldr", ".dat", ".io"):
        raise UserError(f"不支持 {path.suffix or path.name} 文件。Unity 的 prefab / 场景请先导出成 FBX，"
                        f"其它格式请先导出成 LDraw、FBX 或 STL。")
    ld = LDraw(path, cfg["model"]["ldraw_library"], step)
    pts = ld.points()
    if ld.missing and cfg["model"]["allow_missing"]:
        names = ", ".join(sorted(ld.missing)[:8])
        print(f"注意    跳过了 {len(ld.missing)} 种找不到的零件：{names}。如果它们在模型底部，底座可能会碰到，请对照预览检查。")
    elif ld.missing:
        names = ", ".join(sorted(ld.missing)[:8])
        raise UserError(f"缺少 {len(ld.missing)} 个零件定义（{names} ...），缺零件算出的壳会撞到积木。\n"
                        + ("这些可能是非官方零件，请下载 ldrawunf.zip，也放进项目的 ldraw 文件夹。" if ld.zips or builtin_libraries()
                           else "请下载 https://library.ldraw.org/library/updates/complete.zip，"
                                "不用解压，放进项目的 ldraw 文件夹。")
                        + "\n如果只缺少量软管、旗帜之类的零件，可以勾选“跳过找不到的零件”（--allow-missing）。")
    if len(pts) == 0:
        raise UserError("模型里没有任何几何体")
    return pts, ld.view_tris()


# ---------------------------------------------------------------- 几何

class Grid:
    def __init__(self, pts, res, pad):
        self.res = res
        self.lo = pts[:, :2].min(0) - pad
        self.n = np.ceil((pts[:, :2].max(0) + pad - self.lo) / res).astype(int) + 1
        ij = np.round((pts[:, :2] - self.lo) / res).astype(int)
        flat = ij[:, 0] * self.n[1] + ij[:, 1]
        self.top = np.full(self.n.prod(), -np.inf)
        self.bot = np.full(self.n.prod(), -np.inf)
        np.maximum.at(self.top, flat, pts[:, 2])
        np.maximum.at(self.bot, flat, -pts[:, 2])
        self.top, self.bot = self.top.reshape(self.n), self.bot.reshape(self.n)

    def dilate(self, H, cells, height):
        """高度图外扩：水平 cells 格，竖直 height 毫米，圆角过渡。"""
        r = np.arange(-cells, cells + 1)
        d = np.hypot(*np.meshgrid(r, r))
        ok = d <= cells + 0.5                  # 多取半格，否则对角方向会偏薄
        d = d / cells
        s = np.where(ok, height * np.sqrt(np.clip(1 - d * d, 0, 1)), 0)
        H = np.where(np.isfinite(H), H, -1e6)
        return grey_dilation(H, footprint=ok, structure=s, mode="constant", cval=-1e6)

    def solid(self, H, bottom):
        """高度图 -> 封闭实体。"""
        nx, ny = self.n
        X, Y = np.meshgrid(self.lo[0] + np.arange(nx) * self.res,
                           self.lo[1] + np.arange(ny) * self.res, indexing="ij")
        H = np.where(H < 0, OUT, H)
        top = np.stack([X, Y, H], -1).reshape(-1, 3)
        low = np.stack([X, Y, np.full_like(H, bottom)], -1).reshape(-1, 3)
        i = np.arange(nx * ny).reshape(nx, ny)
        a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
        t = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        ring = np.concatenate([i[:-1, 0], i[-1, :-1], i[:0:-1, -1], i[0, :0:-1]])
        nxt, k = np.roll(ring, -1), nx * ny
        side = np.concatenate([np.stack([ring + k, nxt + k, nxt], 1),
                               np.stack([ring + k, nxt, ring], 1)])
        tri = np.concatenate([t, t[:, ::-1] + k, side])
        m = Manifold(Mesh(np.concatenate([top, low]).astype(np.float32), tri.astype(np.uint32)))
        if m.is_empty():
            raise RuntimeError(f"高度图转实体失败：{m.status()}")
        return m


class Half:
    """半个壳。局部坐标 h = 到分型面的距离，上下两半用同一套代码。"""

    def __init__(self, grid, H, cfg):
        s, res = cfg["shell"], grid.res
        # 多留 1 格，抵消网格取整和斜坡带来的误差
        inner = grid.dilate(H, math.ceil(s["clearance"] / res - 1e-6) + 1, s["clearance"] + res / 2)
        outer = grid.dilate(np.where(inner < 0, -1e6, inner),
                            max(1, math.ceil(s["wall"] / res - 1e-6)), s["wall"])
        self.inner_map, self.outer_map, self.grid = inner, outer, grid
        self.H, self.pad_mask = H, np.zeros(H.shape, bool)
        self.height = max(float(outer.max()), 0.0)

    def area(self):
        H = np.where(self.outer_map < 0, 0, self.outer_map)
        r = self.grid.res
        return float((np.abs(np.diff(H, axis=0)).sum() + np.abs(np.diff(H, axis=1)).sum()) * r * 0.8
                     + (H > 0).sum() * r * r)

    def add_cover(self, mask, wall):
        """对面那半有积木、这半没有的地方，补一层与壁厚相同的盖板。"""
        self.outer_map = np.where(mask, np.maximum(self.outer_map, wall), self.outer_map)
        self.height = float(self.outer_map.max())

    def thick(self, wall):
        cells = max(1, math.ceil(wall / self.grid.res - 1e-6))
        H = self.grid.dilate(np.where(self.inner_map < 0, -1e6, self.inner_map), cells, wall)
        return self.grid.solid(H, OUT - 10)

    def build(self):
        self.inner = self.grid.solid(self.inner_map, OUT - 20)
        self.outer = self.grid.solid(self.outer_map, OUT - 10)


def choose_plane(grid, zmin, zmax, cfg):
    at = cfg["shell"]["open_at"]
    fractions = np.linspace(0.1, 0.9, 9) if at == "auto" else [float(at)]
    if not all(0 < f < 1 for f in fractions):
        raise UserError("shell.open_at 必须是 \"auto\" 或 0 到 1 之间的数")
    best = None
    for f in fractions:
        z = zmin + f * (zmax - zmin)
        up, low = Half(grid, grid.top - z, cfg), Half(grid, grid.bot + z, cfg)
        cost = up.area() + low.area()
        if cfg["pads"]["enable"] and not pads.supported((up, low), cfg):
            cost *= 1.4                                    # 上下都顶得住比省一点料更重要
        if best is None or cost < best[0]:
            best = (cost, z, f, up, low)
    return best[1:]


# ---------------------------------------------------------------- 分块

def fits(size, bed):
    (a, b, c), (x, y, z) = size, bed
    return c <= z + 1e-6 and (a <= x + 1e-6 and b <= y + 1e-6 or a <= y + 1e-6 and b <= x + 1e-6)


def plan(spec, size, hu, hl, rib, bed, umax=np.inf, lmax=np.inf):
    """返回 (nx, ny, 上壳层数, 下壳层数)。size 为含法兰的平面尺寸。"""
    def piece(nx, ny, nu, nl):
        extra = rib if nx * ny > 1 else 0      # 竖向拼缝的法兰会高出壳顶
        return size[0] / nx, size[1] / ny, max(min(hu + extra, umax) / nu, min(hl + extra, lmax) / nl)

    spec = str(spec).strip().lower()
    if "x" in spec:
        try:
            g = tuple(int(v) for v in spec.split("x"))
        except ValueError:
            g = ()
        if len(g) != 4 or min(g) < 1:
            raise UserError("手动分块的格式是 XxYx上壳层数x下壳层数，例如 2x1x1x1")
        p = piece(*g)
        if not fits(p, bed):
            raise UserError(f"按 {spec} 切，每块约 {p[0]:.0f}x{p[1]:.0f}x{p[2]:.0f} mm，"
                            f"超过可用成型尺寸 {bed[0]:.0f}x{bed[1]:.0f}x{bed[2]:.0f} mm。\n"
                            f"请增加份数，或用 --pieces auto。")
        return g
    options = {}
    for nx in range(1, 13):
        for ny in range(1, 13):
            for nu in range(1, 9):
                for nl in range(1, 9):
                    p = piece(nx, ny, nu, nl)
                    if fits(p, bed):
                        n = nx * ny * (nu + nl)
                        key = (max(p), abs(nu - nl))
                        if n not in options or key < options[n][0]:
                            options[n] = (key, (nx, ny, nu, nl))
    if not options:
        raise UserError("这台打印机的成型尺寸太小，切到上限仍放不下")
    if spec == "auto":
        return options[min(options)][1]
    if not spec.isdigit():
        raise UserError("pieces 只能是 auto、总块数（如 8）或 2x1x1x1 这种格式")
    if int(spec) not in options:
        near = sorted(sorted(options), key=lambda n: abs(n - int(spec)))[:4]
        raise UserError(f"切不成 {spec} 块（上下至少各 1 块，且每块要放得进打印机）。\n"
                        f"最少 {min(options)} 块；接近的可行块数：{', '.join(map(str, sorted(near)))}")
    return options[int(spec)][1]


def hole_points(section, dist, spacing, blocked):
    """沿法兰中线排孔，避开 blocked 的位置，每个连续段至少一个孔。"""
    pts = []
    for poly in section.offset(dist, JoinType.Round).to_polygons():
        q = np.vstack([poly, poly[:1]])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if s[-1] < 25:
            continue
        t = np.arange(0, s[-1], 1.0)
        line = np.stack([np.interp(t, s, q[:, i]) for i in (0, 1)], 1)
        ok = np.array([not blocked(p) for p in line])
        if ok.all():
            n = max(2, round(len(t) / spacing))
            pts += [line[int(i * len(t) / n)] for i in range(n)]
            continue
        start = int(np.argmin(ok))                       # 从一个被挡住的点开始绕一圈
        line, ok = np.roll(line, -start, 0), np.roll(ok, -start)
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for a, b in edges.reshape(-1, 2):
            if b - a >= 6:
                n = max(1, round((b - a) / spacing))
                pts += [line[int(a + (b - a) * (i + 0.5) / n)] for i in range(n)]
    kept = []
    for p in pts:
        if all(np.hypot(*(p - k)) > 9 for k in kept):
            kept.append(p)
    return kept


def axis_matrix(axis):
    """局部 (u, v, w) -> 世界坐标，w 对应 axis。"""
    m = np.zeros((3, 4))
    for col, row in enumerate(((axis + 1) % 3, (axis + 2) % 3, axis)):
        m[row, col] = 1
    return m


def seam_cuts(halves, span, n, axis, size, fragile):
    """x 或 y 方向的切口位置：避开突出件和垫块，走截面小的地方，并让各块大小均匀。"""
    if n == 1:
        return np.zeros(0)
    a, b = span
    length = int(round(b - a))
    at = a + np.arange(length + 1) * (b - a) / length
    g = halves[0].grid
    i = np.round((at - g.lo[axis]) / g.res).astype(int).clip(0, g.n[axis] - 1)
    H = [np.moveaxis(np.where(h.outer_map > 0, h.outer_map, 0), axis, 0) for h in halves]
    edge = sum(2 * np.abs(np.diff(h, axis=1)).sum(1) + 2 * (h > 0).sum(1) * g.res for h in H)[i]   # 法兰要绕的长度
    cost = 1.0 * edge / max(edge.max(), 1)
    pad = sum(np.moveaxis(h.pad_mask, axis, 0).any(1) for h in halves)[i] > 0
    cost = cost + 0.15 * pad
    if fragile and len(fragile.points):
        near = np.zeros(length + 1)
        q = np.round((fragile.points[:, axis] - a) * length / (b - a)).astype(int)
        np.add.at(near, q[(q >= 0) & (q <= length)], 1.0)
        near = np.convolve(near > 0, np.ones(13), "same") > 0         # 突出件前后 6 mm
        cost = cost + 1.5 * near
    got = split.best_cuts(cost, size * length / (b - a) - 0.5, n, 1.0, mass=edge[:-1], sliver=1.5)
    return at[got[1]] if got else np.linspace(a, b, n + 1)[1:-1]


def merge_scraps(result, usable):
    """把很小的碎块并到相邻的块里（并完仍放得进打印机时）。"""
    result = list(result)
    typical = np.median([m.volume() for *_, m in result])
    for item in sorted(result, key=lambda r: r[2].volume()):
        name, half, m = item
        if m.volume() > 0.2 * typical:
            break
        a = np.array(m.bounding_box())
        best = None
        for k, (_, h2, other) in enumerate(result):
            if h2 is not half or other is m:
                continue
            b = np.array(other.bounding_box())
            share = np.minimum(a[3:], b[3:]) - np.maximum(a[:3], b[:3])
            lo, hi = np.minimum(a[:3], b[:3]), np.maximum(a[3:], b[3:])
            if share.min() < -0.01 or (share > 3).sum() < 2 or not fits(hi - lo, usable):
                continue
            both = m + other
            if len(both.decompose()) <= len(other.decompose()) and (best is None or share.max() > best[0]):
                best = (share.max(), k, both)
        if best:
            result[best[1]] = (result[best[1]][0], half, best[2])
            result = [r for r in result if r[2] is not m]
    return result


def make_shell(halves, grid_n, cfg, limits, fragile, z, usable=None):
    """limits: 局部坐标里 (x, y, z) 的包裹范围，无限制时为 ±inf。"""
    j, L = cfg["joint"], cfg["lighten"]
    fw, ft, hr = j["flange_width"], j["flange_thickness"], j["hole_diameter"] / 2
    wall, extra = cfg["shell"]["wall"], L["extra_wall"] if L["reinforce"] else 0
    nx, ny, nu, nl = grid_n
    for h in halves:
        h.build()
    face = halves[0].outer.slice(0.01) + halves[1].outer.slice(0.01)
    plate = face.offset(fw, JoinType.Round)
    ring = plate - face.offset(-2.0, JoinType.Round)
    b = plate.bounds()
    span = [(max(b[k], limits[k][0]), min(b[k + 2], limits[k][1])) for k in (0, 1)]
    lim_xy = None
    if usable is not None and nx * ny > 1:                 # 打印时允许转 90 度，选放得下的朝向
        need = [(q - p) / k for (p, q), k in zip(span, (nx, ny))]
        lim_xy = min(((usable[0], usable[1]), (usable[1], usable[0])),
                     key=lambda u: max(need[0] / u[0], need[1] / u[1]))
    cuts = [seam_cuts(halves, span[k], m, k, lim_xy[k], fragile) if lim_xy else np.linspace(*span[k], m + 1)[1:-1]
            for k, m in enumerate((nx, ny))]
    keep = ft + hr + 3.5                                  # 孔到其它拼缝的最小距离

    def drill(points, lo, hi):
        rods = [Manifold.cylinder(hi - lo, hr, hr, 24).translate((p[0], p[1], lo))
                for p in points]
        return Manifold.batch_boolean(rods, OpType.Add) if rods else Manifold()

    result, count, bolts = [], 0, 0
    for half, layers, name, sign in zip(halves, (nu, nl), ("upper", "lower"), (1, -1)):
        zl = limits[2] if sign > 0 else (-limits[2][1], -limits[2][0])
        lim = [limits[0], limits[1], (-np.inf, zl[1])]
        top = min(half.height + extra + (fw if nx * ny > 1 else 0), zl[1])
        zc = np.linspace(0, top, layers + 1)[1:-1]
        all_cuts = [cuts[0], cuts[1], zc]

        def near(ax, v):
            return v < lim[ax][0] + keep or v > lim[ax][1] - keep or \
                any(abs(v - p) < keep for p in all_cuts[ax])

        # 分型面两侧的孔必须一致，所以只按 x、y 判断
        seam = hole_points(face, fw / 2, j["hole_spacing"], lambda p: near(0, p[0]) or near(1, p[1]))
        tips, groups = fragile.local(z, sign) if fragile else (np.zeros((0, 3)), [])
        if layers > 1 and usable is not None and np.isfinite(top):     # 层间切口也避开突出件
            length = int(top)
            cost = np.zeros(length + 1)
            q = np.round(tips[:, 2]).astype(int) if len(tips) else np.zeros(0, int)
            np.add.at(cost, q[(q >= 0) & (q <= length)], 1.0)
            got = split.best_cuts(1.5 * (np.convolve(cost > 0, np.ones(13), "same") > 0), usable[2] - 1, layers, 1.0)
            if got:
                zc = np.array(got[1], float) * top / length
                all_cuts[2] = zc
        holes = drill(seam, -1, ft + 1)
        bolts += len(seam) if sign > 0 else 0
        body, solid = half.outer, half.outer
        reach = cfg["shell"]["clearance"] + wall + 3.0
        if groups and extra > 0:
            body = solid = half.outer + (half.thick(wall + extra) ^ lighten.zones(groups, reach + extra))
        if L["pattern"] == "voronoi":
            perf, k = lighten.perforate(half, lim, tips, cfg, reach + extra + L["strut"])
            body, count = body - perf, count + k
        body += ring.extrude(ft)
        for ax in range(3):
            M = axis_matrix(ax)
            inv = np.hstack([M[:, :3].T, np.zeros((3, 1))])
            turned = solid.transform(inv)
            u, v = (ax + 1) % 3, (ax + 2) % 3
            for c in all_cuts[ax]:
                sec = turned.slice(float(c))
                if sec.is_empty():
                    continue

                def blocked(p, u=u, v=v):
                    q = {u: p[0], v: p[1]}
                    return any(near(a, q[a]) for a in q) or 2 in q and q[2] < keep
                pts = hole_points(sec, fw / 2, j["hole_spacing"], blocked)
                bolts += len(pts)
                body += sec.offset(fw, JoinType.Round).extrude(2 * ft) \
                    .translate((0, 0, float(c) - ft)).transform(M)
                holes += drill(pts, c - ft - 0.5, c + ft + 0.5).transform(M)
            for side, c in enumerate(lim[ax]):            # 框选切开的口子加一圈加强边
                if np.isfinite(c):
                    sec = turned.slice(float(c) + (0.01 if side == 0 else -0.01))
                    if not sec.is_empty():
                        body += sec.offset(fw / 2, JoinType.Round).extrude(ft) \
                            .translate((0, 0, float(c) - (ft if side else 0))).transform(M)
        shell = (body - half.inner - holes).trim_by_plane((0, 0, 1), 0)
        for ax, (a, b) in enumerate(lim):
            n = [float(ax == k) for k in range(3)]
            if np.isfinite(a):
                shell = shell.trim_by_plane(n, float(a))
            if np.isfinite(b):
                shell = shell.trim_by_plane([-k for k in n], -float(b))
        shell = shell.simplify(0.03)
        for ix, sx in enumerate(slabs(shell, 0, cuts[0])):
            for iy, sy in enumerate(slabs(sx, 1, cuts[1])):
                for iz, p in enumerate(slabs(sy, 2, zc)):
                    bits = [q for q in p.decompose() if q.volume() > 50]   # 丢掉碎屑
                    if bits:
                        result.append((f"{name}_x{ix + 1}y{iy + 1}z{iz + 1}", half,
                                       Manifold.batch_boolean(bits, OpType.Add)))
    return (merge_scraps(result, usable) if usable is not None and len(result) > 2 else result), count, bolts


def slabs(m, axis, cuts):
    n = [0, 0, 0]
    n[axis] = 1
    out = []
    for c in cuts:
        rest, low = m.split_by_plane(n, float(c))
        out.append(low)
        m = rest
    return out + [m]


# ---------------------------------------------------------------- 输出

def to_trimesh(m):
    g = m.to_mesh()
    return trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=False)


def check_clearance(pts, halves):
    """每个积木表面点都必须在内腔里。返回最小竖直余量，负数表示会碰撞。"""
    g, worst = halves[0].grid, np.inf
    f = (pts[:, :2] - g.lo) / g.res
    i = np.floor(f).astype(int)
    for half, h in zip(halves, (pts[:, 2], -pts[:, 2])):
        sel = h > 0
        H = np.where(half.inner_map < 0, OUT, half.inner_map)
        a, b = i[sel].T
        low = np.minimum.reduce([H[a, b], H[a + 1, b], H[a, b + 1], H[a + 1, b + 1]])
        if sel.any():
            worst = min(worst, float((low - h[sel]).min()))
    return worst


PIECE_COLOURS = [(90, 150, 210), (240, 170, 80), (120, 190, 130), (210, 110, 110), (160, 130, 200), (120, 120, 120)]


def view_data(title, view, shells=(), axes=(0, 1, 2), z=0, grams=0, gap=0, fragile=None, hot=None,
              colours=None):
    """整理成网页预览用的数据：坐标量化到 16 位，还原成原来的朝向。"""
    back = np.argsort(axes)
    tris, rgb = view
    if hot is None:
        hot = fragile.contains(tris.mean(1)[:, axes]) if fragile else np.zeros(len(tris), bool)
    model = [(t, int(c), h) for h in (False, True) for c in np.unique(rgb)
             if len(t := tris[(rgb == c) & (hot == h)].reshape(-1, 3))]
    zero = np.array([0, 0, z])
    every = [(m.vertices + zero)[:, back] for *_, m, _, _ in shells]
    lo = np.min([v.min(0) for v in every] + [v.min(0) for v, *_ in model], axis=0)
    hi = np.max([v.max(0) for v in every] + [v.max(0) for v, *_ in model], axis=0)
    step = float((hi - lo).max() / 65000)

    def pack(v, idx=None):
        q = np.round((v - lo) / step).astype(np.uint16)
        if idx is None:
            q, idx = np.unique(q, axis=0, return_inverse=True)
            idx = idx.reshape(-1, 3)
            idx = idx[(idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])]
        q = np.hstack([q, np.zeros((len(q), 1), np.uint16)]).astype("<u2")
        return dict(pos=base64.b64encode(q.tobytes()).decode(),
                    idx=base64.b64encode(np.asarray(idx).astype("<u4").tobytes()).decode())

    parts = []
    for k, ((name, side, mesh, g, off), v) in enumerate(zip(shells, every)):
        parts.append(dict(name=name, side=side, color=(colours or PIECE_COLOURS)[k % len(colours or PIECE_COLOURS)], grams=round(g),
                          size=[round(e) for e in mesh.extents], offset=[float(o) for o in off[back]],
                          **pack(v, mesh.faces)))
    r = [v.tolist() for v in (lo, hi)]
    flat = tris.reshape(-1, 3)
    return dict(title=title, grams=round(grams), gap=round(gap, 1), qlo=r[0], qs=step, lo=r[0], hi=r[1], parts=parts,
                mlo=flat.min(0).tolist(), mhi=flat.max(0).tolist(),
                model=[dict(color=[c >> 16, c >> 8 & 255, c & 255], hot=h, **pack(v)) for v, c, h in model])


def viewer_page(data=None, app=None, decor=None):
    page = (Path(__file__).parent / "viewer.html").read_text("utf-8")
    for tag, value in (("APP", app), ("DATA", data), ("DECOR", decor)):
        text = json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")
        page = page.replace(f"/*{tag}*/null/*END*/", text, 1)
    return page


def min_gap(pts, shells):
    """积木到壳的实际最小距离（抽样）。"""
    surface = np.concatenate([trimesh.sample.sample_surface(m, 40000, seed=0)[0] for *_, m, _, _ in shells])
    some = pts[np.random.default_rng(0).permutation(len(pts))[:150000]]
    return float(cKDTree(surface).query(some, distance_upper_bound=50)[0].min())


def lay_flat(mesh, mirrored):
    """分型面朝下放到原点。下壳的局部坐标是镜像的，沿 Y 再镜像一次就是真实形状翻面后的样子。"""
    flat = mesh.copy()
    if mirrored:
        flat.vertices[:, 1] *= -1
        flat.invert()
    flat.apply_translation(-np.r_[flat.bounds.mean(0)[:2], flat.bounds[0, 2]])
    return flat


def write_fit_test(out, halves, cfg, limits, z, usable):
    """试配件：间隙量规，以及从真实壳上截取的一段试装环。返回 [(文件名, 说明)]。"""
    (out / "fit_test").mkdir(exist_ok=True)
    j = cfg["joint"]
    files = [("gauge.stl", "间隙量规。拿一块 2x2 积木试四个坑，每边间隙依次为 0.2、0.4、0.6、0.8 mm（圆点数即第几档）；"
                           "三个孔为 3.2、3.4、3.6 mm，用来试 M3 螺丝。")]
    to_trimesh(order.gauge(j["flange_thickness"])).export(out / "fit_test" / "gauge.stl")
    area = order.ring_limits(halves, limits, usable, j["flange_width"])
    if area is not None:
        plain = dict(cfg, lighten=dict(cfg["lighten"], pattern="none", reinforce=False))
        ring, _, _ = make_shell(halves, (1, 1, 1, 1), plain, area, None, z)
        for name, half, m in ring:
            mesh = lay_flat(to_trimesh(m), half is halves[1])
            if fits(mesh.extents, usable):
                n = f"ring_{name[:5]}.stl"
                mesh.export(out / "fit_test" / n)
                files.append((n, f"试装环的{'上' if name[0] == 'u' else '下'}半，从壳上截取的 24 mm 宽一段，"
                                 f"约 {mesh.volume / 1000:.0f} cm³，用来试间隙、垫块和法兰对孔。"))
    return files


def load(cfg):
    """读取模型，返回 (路径, 采样点, 预览三角形)。"""
    path = find_model(cfg)
    print(f"模型    {path.name}")
    pts, view = load_points(path, cfg, cfg["shell"]["resolution"] / 2)
    return (path, *keep_main_body(pts, view, cfg["model"]["main_body_only"]))


def wrap_range(cfg, pts):
    """[wrap] box 的比例换算成毫米；0 和 1 表示那一侧不限制。"""
    box = [float(v) for v in cfg["wrap"]["box"]]
    if len(box) != 6 or not all(0 <= a < b <= 1 for a, b in zip(box[::2], box[1::2])):
        raise UserError("包裹范围要写成 6 个 0~1 的数：x起,x止,y起,y止,z起,z止，且起小于止")
    lo, size = pts.min(0), np.ptp(pts, axis=0)
    return np.array([[lo[k] + a * size[k] if a > 0 else -np.inf, lo[k] + b * size[k] if b < 1 else np.inf]
                     for k, (a, b) in enumerate(zip(box[::2], box[1::2]))])


def printable_size(cfg):
    raw = str(cfg["printer"]["use"])
    if raw in cfg["printers"]:
        bed = cfg["printers"][raw]
    else:
        try:
            bed = [float(v) for v in raw.lower().split("x")]
        except ValueError:
            bed = []
    if len(bed) != 3:
        raise UserError(f"不认识打印机 {raw!r}。可用：{', '.join(cfg['printers'])}，或写成 220x220x250")
    mg = cfg["printer"]["margin"]
    usable = (bed[0] - 2 * mg, bed[1] - 2 * mg, bed[2] - mg)
    if min(usable) <= 0:
        raise UserError("成型尺寸减去 margin 后没有剩余空间")
    return bed, usable


def run(cfg, dry=False, loaded=None):
    bed, usable = printable_size(cfg)
    if cfg["mode"] == "stand":
        return stand.run(cfg, sys.modules[__name__], usable, loaded)
    if cfg["mode"] != "shell":
        raise UserError("mode 只能是 stand（展示底座）或 shell（保护壳）")
    s, j = cfg["shell"], cfg["joint"]
    if s["open_axis"] not in AXES:
        raise UserError("shell.open_axis 只能是 x、y 或 z")
    if min(s["wall"], s["clearance"], s["resolution"], j["flange_thickness"]) <= 0:
        raise UserError("壁厚、间隙、网格和法兰厚度都必须大于 0")
    if not j["hole_diameter"] + 4 <= j["flange_width"] <= 25:
        raise UserError("flange_width 至少要比孔径大 4 mm，且不超过 25 mm")

    L = cfg["lighten"]
    if L["pattern"] not in ("voronoi", "none"):
        raise UserError("lighten.pattern 只能是 voronoi 或 none")
    if L["pattern"] == "voronoi" and not (L["strut"] >= 0.8 and L["strut"] + 5 <= L["cell_size"] <= 40):
        raise UserError("筋宽至少 0.8 mm，孔距至少比筋宽大 5 mm 且不超过 40 mm")
    if not 0 <= L["extra_wall"] <= 5:
        raise UserError("加固区额外壁厚要在 0 到 5 mm 之间")

    path, pts, view = loaded or load(cfg)
    res = s["resolution"]
    limits = wrap_range(cfg, pts)
    axes = AXES[s["open_axis"]]
    pts, limits = pts[:, axes], limits[list(axes)]
    size = np.ptp(pts, axis=0)
    print(f"        {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm（第三个数是开合方向）")

    pad = s["clearance"] + s["wall"] + 6 * res
    # 框选范围以外的积木只留一圈；开合方向不能裁，否则壳会被外面的积木卡住
    ok = np.ones(len(pts), bool)
    for k in (0, 1):
        ok &= (pts[:, k] > limits[k][0] - pad - 10) & (pts[:, k] < limits[k][1] + pad + 10)
    core = ok.copy()
    for k in range(3):
        core &= (pts[:, k] >= limits[k][0]) & (pts[:, k] <= limits[k][1])
    if core.sum() < 100:
        raise UserError("选中的范围里几乎没有积木")
    zr = pts[core, 2].min(), pts[core, 2].max()
    pts = pts[ok]
    boxed = np.isfinite(limits).any()
    if boxed:
        print("范围    只包裹选中的部分，切开处留敞口")
    grid = Grid(pts, res, pad)
    z, frac, up, low = choose_plane(grid, *zr, cfg)
    halves = (up, low)
    mask = (up.outer_map >= 0) | (low.outer_map >= 0)
    for h in halves:
        h.add_cover(mask, s["wall"])
    limits = limits - np.array([[0], [0], [z]])
    fragile = lighten.Fragile(pts, L["fragile_thickness"], L["fragile_reach"]) if L["reinforce"] else None
    if fragile:
        print(f"突出件  识别到 {len(fragile.groups)} 处")
    on = np.argwhere(mask)
    fw, extra = j["flange_width"], L["extra_wall"] if L["reinforce"] else 0
    a = np.maximum(grid.lo + (on.min(0) - 1) * res - fw, limits[:2, 0])
    b = np.minimum(grid.lo + (on.max(0) + 1) * res + fw, limits[:2, 1])
    g = plan(cfg["pieces"]["split"], b - a, up.height + extra, low.height + extra, fw, usable,
             limits[2, 1], -limits[2, 0])
    print(f"打印机  {bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm")
    print(f"分型面  高度 {frac:.0%} 处")
    print(f"分块    X {g[0]} 份, Y {g[1]} 份, 上壳 {g[2]} 层, 下壳 {g[3]} 层"
          f"，最多 {g[0] * g[1] * (g[2] + g[3])} 块")
    if dry:
        return None

    margin = check_clearance(pts - np.array([0, 0, z]), halves)
    if margin < 0:
        raise RuntimeError("内部错误：内腔与积木相交")
    pad = (0, 0)
    if cfg["pads"]["enable"]:
        if not 0 <= cfg["pads"]["gap"] < s["clearance"]:
            raise UserError("垫块间隙要小于壳的间隙")
        pad = pads.add_pads(halves, grid, limits, fragile.points[:, :2] if fragile else np.zeros((0, 2)), cfg)
        print(f"垫块    顶底面 {pad[0]} 个，侧面竖筋 {pad[1]} 条")
        if check_clearance(pts - np.array([0, 0, z]), halves) < 0:
            raise RuntimeError("内部错误：垫块与积木相交")
    play = pads.free_play(pts - np.array([0, 0, z]), halves) if not boxed else None
    if play:
        # 换回模型原来的 X、Y、Z，取两侧之和的一半，即居中时每边的余量
        side = [(play[2 * k] + play[2 * k + 1]) / 2 for k in np.argsort(axes)]
        print("晃动    居中时每边余量约 X {:.1f}、Y {:.1f}、Z {:.1f} mm".format(*side))
    parts, holes, bolts = make_shell(halves, g, cfg, limits, fragile, z, usable)
    if not parts:
        raise UserError("选中的范围太小，生成不出壳")
    tag = re.sub(r"[^\w-]+", "_", path.name.split(".")[0])
    out = Path(cfg["output"]["dir"]) / tag
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("*upper_x*y*z*.stl"), *out.glob("*lower_x*y*z*.stl"), *out.glob("fit_test/*.stl")]:
        old.unlink()                                       # 换分块方式后不留旧文件
    scene, total, pieces, shells = trimesh.Scene(), 0.0, [], []
    centre = np.r_[grid.lo + (grid.n - 1) * res / 2, 0]
    if L["pattern"] == "voronoi":
        print(f"镂空    {holes} 个孔")
    print()
    rows, blown = [], []
    for k, (name, half, m) in enumerate(parts):
        name = f"{k + 1:02d}_{name}"
        mesh = to_trimesh(m)
        ext = mesh.extents
        if not mesh.is_watertight:
            raise RuntimeError(f"{name} 不是封闭网格")
        if not fits(ext, usable):
            raise RuntimeError(f"{name} 尺寸 {ext.round(1)} 超出打印机")
        flat = lay_flat(mesh, half is low)
        if half is low:                                    # 局部坐标是镜像的，还原成真实形状
            mesh.vertices[:, 2] *= -1
            mesh.invert()
        flat.export(out / f"{name}.stl")
        shift = (mesh.bounds.mean(0) - centre) * 0.35
        # 预览里的“拆开”：先沿开合方向让出整个高度，再向四周散开
        away = np.r_[shift[:2] * 2, (up.height + low.height) * (0.7 if half is up else -0.7) + shift[2]]
        shells.append([name, name[3:8], mesh.copy(), 0.0, away])
        mesh.apply_translation(shift)
        mesh.visual.face_colors = [*PIECE_COLOURS[k % 6], 255]
        scene.add_geometry(mesh, node_name=name, geom_name=name)
        far = shells[-1][2].copy()
        far.apply_translation(away * 0.6)
        far.vertices = far.vertices[:, np.argsort(axes)]
        blown.append(far)
        rows.append(dict(no=k + 1, file=f"{name}.stl", x=ext[0], y=ext[1], z=ext[2], cm3=flat.volume / 1000))
        grams = flat.volume / 1000 * cfg["output"]["density"]
        total += grams
        shells[-1][3] = grams
        pieces.append((name, flat))
        bodies = len([b for b in m.decompose() if b.volume() > 50])
        note = f"  （含 {bodies} 个分离的小件）" if bodies > 1 else ""
        print(f"  {name:16s} {ext[0]:4.0f} x {ext[1]:4.0f} x {ext[2]:4.0f} mm  {grams:5.0f} g{note}")
    scene.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, (1, 0, 0)))
    scene.export(out / "preview.glb")
    print(f"\n共 {len(parts)} 个 STL，实心约 {total:.0f} g（不含支撑）")
    local = pts - np.array([0, 0, z])
    data = view_data(tag, view, shells, axes, z, total, min_gap(local, shells), fragile)
    data["pads"] = sum(pad) > 0
    (out / "preview.html").write_text(viewer_page(data), "utf-8")
    info = dict(cm3=sum(r["cm3"] for r in rows), bolts=bolts, pads=sum(pad) > 0,
                fit=write_fit_test(out, halves, cfg, limits, z, usable))
    order.package(out, tag, rows, blown, [PIECE_COLOURS[k % 6] for k in range(len(rows))], info, cfg)
    print(f"试配件  {len(info['fit'])} 件，建议先打；螺丝约 {bolts} 套")
    print(f"已写入 {out}/：preview.html 看包裹效果，order.zip 发给代打商家")
    return dict(view=data, points=pts - np.array([0, 0, z]), halves=halves, parts=parts, pieces=pieces,
                usable=usable, grid=g, out=out, grams=total)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(description="为乐高成品生成可 3D 打印的展示底座或保护壳")
    a.add_argument("--config", default="config.toml", help="配置文件")
    a.add_argument("--mode", choices=["stand", "shell"], help="stand 展示底座，shell 保护壳")
    a.add_argument("--pitch", type=float, help="底座：抬头角度")
    a.add_argument("--roll", type=float, help="底座：侧倾角度")
    a.add_argument("--yaw", type=float, help="底座：模型朝向")
    a.add_argument("--lift", type=float, help="底座：模型最低处离底板的高度（毫米）")
    a.add_argument("--text", help="底座：铭牌文字")
    a.add_argument("--theme", help="底座：场景主题 plain/apron/carrier/spaceport/road/moon/sea")
    a.add_argument("--support", help="底座：支撑方式 auto/parked/saddle/branch/posts")
    a.add_argument("--margin", type=float, help="底座：四周加宽（毫米）")
    a.add_argument("--decor", help="底座：装饰布置文件（界面里保存的 .json）")
    a.add_argument("--decor-theme", help="底座：装饰主题 auto/garden/plaza/castle/base/space/harbor/street/farm/winter/zen")
    a.add_argument("--decor-mount", choices=["fixed", "plug"], help="底座：摆件和底板一体，或单独打印后插装")
    a.add_argument("--tiles", help="底座：底板拼接 auto / off / 3x2")
    a.add_argument("--embed", type=float, help="底座：嵌入深度（毫米），0 为自动")
    a.add_argument("--set", help="套装编号，如 7140-1")
    a.add_argument("--file", help="直接指定模型文件")
    a.add_argument("--real-size", type=float, help="实物最长边（毫米），FBX/GLB 等模型按它缩放")
    a.add_argument("--printer", help="打印机预设名，或 220x220x250")
    a.add_argument("--pieces", help="auto / 总块数 / XxYx上层x下层")
    a.add_argument("--pattern", choices=["voronoi", "none"], help="镂空图案，none 为实心壳")
    a.add_argument("--no-pads", action="store_true", help="不要内部防晃垫块")
    a.add_argument("--box", help="包裹范围，6 个 0~1 的比例，如 0,0.5,0,1,0,1 表示只包 X 方向前一半")
    a.add_argument("--allow-missing", action="store_true", help="跳过找不到的零件")
    a.add_argument("--dry-run", action="store_true", help="只看分块方案，不生成 STL")
    o = a.parse_args()
    try:
        try:
            cfg = tomllib.loads(Path(o.config).read_text("utf-8-sig"))
        except FileNotFoundError:
            raise UserError(f"找不到配置文件 {o.config}")
        except tomllib.TOMLDecodeError as e:
            raise UserError(f"配置文件格式错误：{e}")
        if o.mode:
            cfg["mode"] = o.mode
        for k in ("pitch", "roll", "yaw", "lift", "text", "theme", "embed", "tiles", "margin"):
            if getattr(o, k) is not None:
                cfg["stand"][k] = getattr(o, k)
        if o.decor:
            import decor
            try:
                extra, cfg["stand"]["decor"] = decor.unpack(json.loads(Path(o.decor).read_text("utf-8-sig")))
                cfg["stand"].update(extra)
            except (OSError, ValueError) as e:
                raise UserError(f"读不了装饰布置 {o.decor}：{e}")
        for k in ("decor_theme", "decor_mount"):
            if getattr(o, k):
                cfg["stand"][k] = getattr(o, k)
        if o.support:
            cfg["stand"]["style"] = o.support
        if o.set:
            cfg["model"].update(set=o.set, file="")
        if o.file:
            cfg["model"]["file"] = o.file
        if o.real_size:
            cfg["model"]["real_size"] = o.real_size
        if o.printer:
            cfg["printer"]["use"] = o.printer
        if o.pieces:
            cfg["pieces"]["split"] = o.pieces
        if o.pattern:
            cfg["lighten"]["pattern"] = o.pattern
        if o.allow_missing:
            cfg["model"]["allow_missing"] = True
        if o.no_pads:
            cfg["pads"]["enable"] = False
        if o.box:
            try:
                cfg["wrap"]["box"] = [float(v) for v in o.box.split(",")]
            except ValueError:
                raise UserError("--box 里只能写数字，用逗号隔开")
        run(cfg, o.dry_run)
    except UserError as e:
        sys.exit(f"错误：{e}")


if __name__ == "__main__":
    main()
