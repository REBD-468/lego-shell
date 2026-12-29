# lego-shell

读取乐高套装的数字模型，生成可拆分、可 3D 打印的保护壳。需要 Python 3.11 以上。

```
pip install -r requirements.txt
python lego_shell.py
```

默认用自带的示例 889-1 雷达车。结果在 `output/`：每块一个 STL，`preview.glb` 是爆炸图。

## 常用命令

```
python lego_shell.py --set 7140-1                       # 换型号
python lego_shell.py --set 7140-1 --printer 220x220x250 # 换打印机
python lego_shell.py --set 7140-1 --pieces 12           # 指定总块数
python lego_shell.py --set 7140-1 --pieces 3x2x1x1      # X 3 份, Y 2 份, 上壳 1 层, 下壳 1 层
python lego_shell.py --set 7140-1 --dry-run             # 只看方案，不生成文件
```

长期不变的设置写在 `config.toml`，每一项都有注释。

## 添加一个型号

1. 到 https://library.ldraw.org/omr/sets 找到套装并下载，放进 `models/`，文件名以套装编号开头。
   没有收录就在 BrickLink Studio 里搭好，导出为 LDraw。
2. 下载 LDraw 零件库 `complete.zip`，把路径填进 `config.toml` 的 `ldraw_library`，不用解压。
   只需要做一次。
3. 运行上面的命令。

## 用 Unity 或扫描得到的模型

```
python lego_shell.py --file 我的模型.fbx --real-size 320
```

- 支持 FBX、GLB / glTF、OBJ、STL、PLY、3MF。`--real-size` 是实物最长边的毫米数。
- `.prefab`、`.unity`、`.asset` 不能直接读。在 Unity 里装官方的 FBX Exporter 包，
  右键物体导出 FBX（格式选 Binary）；模型本来就是导入的 FBX / OBJ 时，直接用原文件。
- 带骨骼或动画的模型按 FBX 里的默认姿势计算。
- 游戏模型常有简化或比例失真，请先对照实物量几处尺寸。
- `output/` 里的 `preview.glb` 也可以导入 Unity 查看（需要 glTFast 包）。

## 打印与组装

- STL 已经摆成分型面朝下。内腔顶部需要支撑。
- 文件名 `upper_x1y2z1` 表示上壳、X 第 1 份、Y 第 2 份、离分型面最近的一层。
- 法兰孔穿 M3 螺丝或细扎带。
- 指定总块数时，落在空白处的块不会生成，实际文件可能更少。
- 先用小套装试打，确认间隙合适再打大件。
- 硬壳挡磕碰，不能阻止积木被震松；内侧请贴薄海绵，并把海绵厚度加进 `clearance`。

## 示例模型来源

`models/889-1-*.mpd` 来自 LDraw 官方零件库与模型库，作者信息保留在文件内，按 CC BY 2.0 分发，许可文本见 `models/CAreadme.txt`。
