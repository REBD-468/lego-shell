#!/usr/bin/env python3
"""本地界面：导入模型、生成保护壳、看包裹效果、下载 STL。运行 python app.py 即可。"""
import base64
import contextlib
import copy
import hashlib
import io
import json
import re
import sys
import tempfile
import threading
import tomllib
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import decor
import lego_shell as ls

HERE = Path(__file__).parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
MAX_UPLOAD = 500 * 1024 * 1024
BASE = tomllib.loads((HERE / "config.toml").read_text("utf-8-sig"))
BUSY = threading.Lock()
ZIPS = {}
LOADED = {}      # 最近一次读入的模型，框选后生成时不用再读一遍


def number(q, key, name):
    try:
        return float(q[key] or 0)
    except ValueError:
        raise ls.UserError(f"{name}要填数字")


def settings(q):
    cfg = copy.deepcopy(BASE)
    cfg["printer"]["use"] = "x".join(str(number(q, k, "成型尺寸")) for k in ("px", "py", "pz"))
    cfg["pieces"]["split"] = q["split"].strip() or "auto"
    cfg["shell"].update(wall=number(q, "wall", "壁厚"), clearance=number(q, "clearance", "间隙"),
                        open_axis=q["open_axis"])
    cfg["model"].update(real_size=number(q, "real_size", "实物最长边"),
                        ldraw_library=q["ldraw_library"].strip().strip('"'),
                        main_body_only=bool(q["main_body_only"]), allow_missing=bool(q["allow_missing"]))
    cfg["lighten"].update(pattern="voronoi" if q["lighten"] else "none", reinforce=bool(q["reinforce"]),
                          cell_size=number(q, "cell_size", "孔距"), strut=number(q, "strut", "筋宽"),
                          extra_wall=number(q, "extra_wall", "加厚"))
    cfg["pads"].update(enable=bool(q["pads"]), gap=number(q, "gap", "垫块间隙"))
    cfg["mode"] = q["mode"]
    st = cfg["stand"]
    st.update({k: number(q, k, n) for k, n in (("pitch", "抬头角度"), ("roll", "侧倾角度"), ("yaw", "朝向"),
                                               ("lift", "离台高度"), ("embed", "嵌入深度"),
                                               ("stable_angle", "目标倾斜角"), ("friction", "摩擦系数"))},
              text=q["text"], shape=q["shape"], style=q["style"], theme=q["theme"], tiles=q["tiles"].strip() or "auto", strap_slots=bool(q["strap_slots"]), margin=number(q, "margin", "四周加宽"), decor=q["decor"],
              decor_theme=q["decor_theme"], decor_mount=q["decor_mount"])
    cfg["wrap"]["box"] = q["box"]
    cfg["output"]["dir"] = str(HERE / "output")
    return cfg


def load(cfg, q, body):
    """读入上传的模型；文件和读取选项都没变时用缓存。"""
    key = hashlib.sha1(body + repr((q["name"], sorted(cfg["model"].items()))).encode()).hexdigest()
    if key not in LOADED:
        name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", Path(q["name"]).name)
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(body)
            cfg["model"]["file"] = str(path)
            with contextlib.redirect_stdout(log):
                got = ls.load(cfg)
        LOADED.clear()
        LOADED[key] = got, log.getvalue()
    return LOADED[key]


def preview(q, body):
    (path, _, view), log = load(settings(q), q, body)
    return {"log": log.strip(), "data": ls.view_data(path.name.split(".")[0], view)}


def generate(q, body):
    cfg = settings(q)
    loaded, first = load(cfg, q, body)
    log = io.StringIO(first)
    log.seek(0, 2)
    with contextlib.redirect_stdout(log):
        r = ls.run(cfg, loaded=loaded)
    ZIPS.clear()
    name = r["out"].name
    for kind in ("order", "fit_test"):
        ZIPS[f"{name}-{kind}.zip"] = (r["out"] / f"{kind}.zip").read_bytes()
    head = [l for l in log.getvalue().splitlines() if l.strip() and not re.match(r"  \d+_", l)]
    return {"log": "\n".join(head), "data": r["view"], 
            "zip": "/zip/" + urllib.parse.quote(f"{name}-order.zip"),
            "fit": "/zip/" + urllib.parse.quote(f"{name}-fit_test.zip")}


def decorate(q, body):
    """编辑器用：每件装饰的网格和占地轮廓，不做布尔运算，所以很快。"""
    try:
        want = json.loads(body)
        top, out = float(want["top"]), []
        look = decor.theme_of(want.get("theme", "auto"), want.get("scene", "plain"))["colours"]
        for d in decor.parse(want["items"]):
            m = decor.make(d).trim_by_plane((0, 0, 1), 0).translate((0, 0, top))
            g = m.to_mesh()
            v = np.asarray(g.vert_properties)[:, :3]
            lo, step = v.min(0), float(np.ptp(v, axis=0).max() / 65000)
            p = np.hstack([np.round((v - lo) / step), np.zeros((len(v), 1))]).astype("<u2")
            hull = m.project().hull().simplify(0.3).to_polygons()[0] if d["type"] != "fence" else []
            out.append(dict(pos=base64.b64encode(p.tobytes()).decode(), qlo=lo.tolist(), qs=step,
                            idx=base64.b64encode(np.asarray(g.tri_verts).astype("<u4").tobytes()).decode(),
                            color=look[decor.group(d)], high=float(v[:, 2].max() - top),
                            hull=np.round(hull, 1).tolist()))
    except decor.DecorError as e:
        raise ls.UserError(str(e))
    except (KeyError, TypeError, ValueError):
        raise ls.UserError("装饰布置的格式不对")
    return {"items": out}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body, kind, extra=()):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """只接受本机页面发来的请求。"""
        ok = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in ok and (not origin or origin.removeprefix("http://") in ok):
            return True
        self.reply(403, b"forbidden", "text/plain")
        return False

    def do_GET(self):
        if not self.local():
            return
        if self.path == "/":
            bed = BASE["printers"].get(str(BASE["printer"]["use"]), [256, 256, 256])
            m, s, t = BASE["model"], BASE["shell"], BASE["lighten"]
            init = dict(px=bed[0], py=bed[1], pz=bed[2], split=str(BASE["pieces"]["split"]),
                        wall=s["wall"], clearance=s["clearance"], open_axis=s["open_axis"],
                        real_size=m["real_size"] or "", ldraw_library=m["ldraw_library"],
                        main_body_only=m["main_body_only"], allow_missing=m["allow_missing"],
                        lighten=t["pattern"] == "voronoi", reinforce=t["reinforce"],
                        cell_size=t["cell_size"], strut=t["strut"], extra_wall=t["extra_wall"],
                        pads=BASE["pads"]["enable"], gap=BASE["pads"]["gap"], mode=BASE["mode"],
                        **{k: BASE["stand"][k] for k in ("pitch", "roll", "yaw", "lift", "text", "shape", "theme",
                                                         "style", "strap_slots", "margin", "decor_theme", "decor_mount", "tiles", "embed", "stable_angle", "friction")})
            self.reply(200, ls.viewer_page(app=init, decor=decor.catalogue()).encode(), "text/html; charset=utf-8")
        elif self.path.startswith("/zip/") and urllib.parse.unquote(self.path[5:]) in ZIPS:
            self.reply(200, ZIPS[urllib.parse.unquote(self.path[5:])], "application/zip",
                       [("Content-Disposition",
                         f"attachment; filename*=UTF-8''{self.path[5:]}")])
        else:
            self.reply(404, b"not found", "text/plain")

    def do_POST(self):
        if not self.local():
            return
        size = int(self.headers.get("Content-Length") or 0)
        work = {"/generate": generate, "/preview": preview, "/decor": decorate}.get(self.path)
        if not work or size > MAX_UPLOAD:
            self.close_connection = True
            return self.reply(413 if size > MAX_UPLOAD else 404, b"{}", "application/json")
        body = self.rfile.read(size)
        try:
            q = json.loads(urllib.parse.unquote(self.headers.get("X-Options") or "{}"))
            with BUSY:
                out = work(q, body)
        except ls.UserError as e:
            out = {"error": str(e)}
        except Exception as e:
            traceback.print_exc()
            out = {"error": f"程序内部错误：{e}"}
        self.reply(200, json.dumps(out, ensure_ascii=False).encode(), "application/json; charset=utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"已启动：http://127.0.0.1:{PORT}  （按 Ctrl+C 退出）")
    webbrowser.open(f"http://127.0.0.1:{PORT}")
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
