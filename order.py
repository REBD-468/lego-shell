"""给代打商家的资料：试配件、装配图、件数清单、生产要求。"""
import base64
import csv
import html
import io
import struct
import zipfile
import zlib

import numpy as np
import trimesh
from manifold3d import Manifold, OpType


def gauge(ft):
    """间隙量规：四个方坑，比 2x2 积木（15.8 mm）每边大 0.2 / 0.4 / 0.6 / 0.8 mm，坑边圆点数表示第几档；
    右侧三个孔是 3.2 / 3.4 / 3.6 mm。"""
    size, pitch = 15.8, 21.0
    plate = Manifold.cube((pitch * 4 + 13, 27, 8))
    cut = []
    for i in range(4):
        w = size + 0.4 * (i + 1)
        cx = 1.5 + pitch * (i + 0.5)
        cut.append(Manifold.cube((w, w, 10)).translate((cx - w / 2, 15 - w / 2, 1.6)))
        cut += [Manifold.cylinder(3, 0.8, 0.8, 16).translate((cx + 3 * (k - i / 2), 2.6, 7.2)) for k in range(i + 1)]
    for k, d in enumerate((3.2, 3.4, 3.6)):
        cut.append(Manifold.cylinder(12, d / 2, d / 2, 32).translate((pitch * 4 + 7.5, 5 + 8.5 * k, -1)))
    # 孔所在的一侧削到两层法兰的厚度，正好试螺丝长度
    cut.append(Manifold.cube((20, 40, 20)).translate((pitch * 4 + 3, -5, 2 * ft)))
    return plate - Manifold.batch_boolean(cut, OpType.Add)


def ring_limits(halves, limits, usable, fw, width=24.0):
    """挑一段 24 mm 宽的壳做试装环：放得进打印机、截面最小、两半都碰得到积木。"""
    grid, best = halves[0].grid, None
    H = [np.where(h.outer_map > 0, h.outer_map, 0) for h in halves]
    body = np.isfinite(halves[0].H)
    for ax in (0, 1):
        on = np.flatnonzero(body.any(1 - ax))
        lo = max(grid.lo[ax] + on[0] * grid.res, limits[ax][0])
        hi = min(grid.lo[ax] + on[-1] * grid.res, limits[ax][1])
        if hi - lo < width + 10:
            continue
        for a in np.linspace(lo + 5, hi - width - 5, 12):
            i = slice(int((a - grid.lo[ax]) / grid.res), int((a + width - grid.lo[ax]) / grid.res) + 1)
            cut = [np.take(h, range(i.start, i.stop), ax) for h in H]
            solid = np.take(body, range(i.start, i.stop), ax)
            pads = sum(np.take(h.pad_mask, range(i.start, i.stop), ax).any() for h in halves)
            cols = np.flatnonzero((cut[0] + cut[1]).any(ax))
            if solid.mean(ax).max() < 0.8 or len(cols) == 0:
                continue
            across = np.ptp(cols) * grid.res + 2 * fw
            if across > max(usable[:2]) or max(c.max() for c in cut) + fw / 2 > usable[2]:
                continue
            cost = (across + sum(c.max() for c in cut)) * (1.0 if pads else 1.6)
            if best is None or cost < best[0]:
                best = (cost, ax, a)
    if best is None:
        return None
    out = np.array(limits, float)
    out[best[1]] = best[2], best[2] + width
    return out


def png(rgb):
    h, w = rgb.shape[:2]
    raw = np.hstack([np.zeros((h, 1), np.uint8), rgb.reshape(h, -1)]).tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def render(meshes, colours, W=1100, H=760):
    """简单的点渲染爆炸图。返回 (PNG, 每件标签的像素位置)。"""
    az, el = np.radians([-55, 28])
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    x = np.array([-np.sin(az), np.cos(az), 0])
    y = np.cross(d, x)
    v = np.concatenate([m.vertices for m in meshes])
    u = np.stack([v @ x, v @ y], 1)
    s = min((W - 60) / np.ptp(u[:, 0]), (H - 60) / np.ptp(u[:, 1]))
    mid = (u.max(0) + u.min(0)) / 2
    buf, depth, marks = np.full((H, W, 3), 255, np.uint8), np.full(H * W, -np.inf), []

    def pixel(p):
        return ((p @ x - mid[0]) * s + W / 2).astype(int), (H / 2 - (p @ y - mid[1]) * s).astype(int)
    flat = buf.reshape(-1, 3)
    for m, c in zip(meshes, colours):
        n = int(min(1_500_000, m.area * s * s * 5))
        p, f = trimesh.sample.sample_surface(m, n, seed=0)
        i, j = pixel(p)
        k = j * W + i
        z = p @ d
        order = np.argsort(z)
        k, z, f = k[order], z[order], f[order]
        ok = z > depth[k]
        k, z, f = k[ok], z[ok], f[ok]
        light = 0.5 + 0.5 * np.abs(m.face_normals[f] @ (d * 0.6 + y * 0.6 + x * 0.4)).clip(0, 1)
        flat[k] = (np.array(c) * light[:, None]).clip(0, 255)
        depth[k] = z
        a, b = pixel(p[[np.argmin(np.linalg.norm(p - m.bounds.mean(0), axis=1))]])
        a, b = int(a[0]), int(b[0])
        while any(np.hypot(a - c, b - e) < 34 for c, e in marks):     # 标签别叠在一起
            b += 12
        marks.append((a, b))
    return png(buf), marks


def sheet(title, rows, image, marks, info, cfg, W=1100, H=760):
    s, L, j = cfg["shell"], cfg["lighten"], cfg["joint"]
    lattice = L["pattern"] == "voronoi"
    labels = "".join(f'<b style="left:{100 * a / W:.2f}%;top:{100 * b / H:.2f}%">{k + 1}</b>'
                     for k, (a, b) in enumerate(marks))
    body = "".join(f"<tr><td>{r['no']}<td>{html.escape(r['file'])}<td>{r['x']:.1f} × {r['y']:.1f} × {r['z']:.1f}"
                   f"<td>{r['cm3']:.1f}<td>1</tr>" for r in rows)
    fit = "".join(f"<li>{html.escape(n)}：{t}</li>" for n, t in info["fit"])
    bolt = 2 * j["flange_thickness"] + 4
    return f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>{html.escape(title)} 打印订单说明</title>
<style>body{{font:14px/1.65 system-ui,"Microsoft YaHei",sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1d2329;background:#fff}}
h1{{font-size:22px}}h2{{font-size:16px;margin-top:26px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #cfd5da;padding:5px 8px;text-align:left}}
.pic{{position:relative}}.pic img{{width:100%;display:block}}.pic b{{position:absolute;transform:translate(-50%,-50%);background:#1d2329;color:#fff;border-radius:50%;min-width:24px;height:24px;line-height:24px;text-align:center;font-size:13px}}
tr{{break-inside:avoid}}.pic{{break-inside:avoid}}</style>
<h1>{html.escape(title)} 保护壳：打印订单说明</h1>
<p>共 <b>{len(rows)}</b> 件，每件 1 个，总体积约 <b>{info['cm3']:.0f} cm³</b>（不含支撑）。单位<b>毫米</b>，1:1 打印，<b>不要缩放</b>。</p>
<h2>装配图</h2><div class="pic"><img src="data:image/png;base64,{base64.b64encode(image).decode()}" alt="爆炸图">{labels}</div>
<p>编号与文件名开头的数字一致。请按编号贴标签或分袋。可旋转的立体预览见 preview.html。</p>
<h2>件数清单</h2><table><tr><th>编号<th>文件<th>外形尺寸 mm（可用来核对比例）<th>体积 cm³<th>数量</tr>{body}</table>
<h2>生产要求</h2><ul>
<li>FDM：PETG 或 PLA，壁厚 {s['wall']:g} mm，请全部用外壁打实，不要留空心填充。</li>
<li>也可用尼龙 SLS / MJF，不需要支撑{'，更适合这种镂空件' if lattice else ''}。请分别报价。</li>
{f'<li>筋的设计宽度 {L["strut"]:g} mm，折角处最窄约 1.2 mm，请先确认能否打印。</li>' if lattice else ''}
<li>文件已按分型面朝下摆好。FDM 内腔需要支撑，请清除干净，内侧不能有尖刺。</li>
<li>圆孔直径 {j['hole_diameter']:g} mm，用于穿 M3 螺丝，请保持通畅。</li>
<li>法兰面要平整，翘曲请控制在 0.5 mm 以内。</li></ul>
<h2>试配件（建议先单独下单）</h2><ul>{fit}</ul>
<h2>买家自备</h2><p>M3×{bolt:.0f} 螺丝和螺母各约 {info['bolts']} 套，或同等数量的细扎带。
{'侧面竖筋上可贴 1 mm 薄海绵，进一步消除晃动。' if info['pads'] else ''}</p>
<p>说明：本设计只做过电脑几何检查，未经实物验证，请先打试配件。</p></html>"""


def package(out, title, rows, meshes, colours, info, cfg):
    image, marks = render(meshes, colours)
    (out / "order_sheet.html").write_text(sheet(title, rows, image, marks, info, cfg), "utf-8")
    text = io.StringIO()
    w = csv.writer(text)
    w.writerow(["编号", "文件", "X mm", "Y mm", "Z mm", "体积 cm3", "数量"])
    for r in rows:
        w.writerow([r["no"], r["file"], round(r["x"], 1), round(r["y"], 1), round(r["z"], 1), round(r["cm3"], 1), 1])
    (out / "parts.csv").write_text(text.getvalue(), "utf-8-sig", newline="")
    with zipfile.ZipFile(out / "order.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for n in ("order_sheet.html", "parts.csv", "preview.html"):
            z.write(out / n, n)
        for r in rows:
            z.write(out / r["file"], "parts/" + r["file"])
        for n, _ in info["fit"]:
            z.write(out / "fit_test" / n, "fit_test/" + n)
    with zipfile.ZipFile(out / "fit_test.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for n, t in info["fit"]:
            z.write(out / "fit_test" / n, n)
        z.writestr("readme.txt", "\ufeff单位毫米，1:1 打印，不要缩放，每件 1 个。\r\n"
                   + "\r\n".join(f"{n}：{t}" for n, t in info["fit"]))
