# lego-shell

读取乐高套装的数字模型，生成可拆分、可 3D 打印的保护壳。需要 Python 3.11 以上。

```
pip install -r requirements.txt
python lego_shell.py
```

更方便的是图形界面，会自动打开浏览器，数据只在本机处理：

```
python app.py
```

导入模型、改参数、点“生成保护壳”，就能看到壳包在积木上的效果：调透明度、拆开、剖切，
左键旋转，右键平移，滚轮缩放。满意后下载全部 STL。

命令行默认用自带的示例 889-1 雷达车。结果在 `output/`：每块一个 STL，`preview.html` 用浏览器打开就能看包裹效果，
`preview.glb` 是可导入其它软件的爆炸图。

## 常用命令

```
python lego_shell.py --set 7140-1                       # 换型号
python lego_shell.py --set 7140-1 --printer 220x220x250 # 换打印机
python lego_shell.py --set 7140-1 --pieces 12           # 指定总块数
python lego_shell.py --set 7140-1 --pieces 3x2x1x1      # X 3 份, Y 2 份, 上壳 1 层, 下壳 1 层
python lego_shell.py --set 7140-1 --dry-run             # 只看方案，不生成文件
```

长期不变的设置写在 `config.toml`，每一项都有注释。

## 镂空、加固与包裹范围

- **镂空**：壳面做随风险变化的质心 Voronoi 剖分，平整处孔大，靠近突出件处孔小，折角和法兰处不开孔。
  `--pattern none` 可关掉。
- **加固**：比一个凸点（8 mm）细、伸出主体 6 mm 以上的零件会被识别为突出件，周围不开孔并加厚。
  在预览里勾选“标红识别出的突出件”可以核对。
- **只包一部分**：在界面里点俯视 / 正视 / 侧视，再拖出矩形；命令行用
  `--box 0,0.5,0,1,0,1`（x起,x止,y起,y止,z起,z止，占模型尺寸的比例）。切开处是带加强边的敞口。
- 参数都在 `config.toml` 的 `[lighten]` 和 `[wrap]`。过窄的筋会自动加宽，折角处局部仍可能比设定值窄；**没有做过受力仿真**。

## 添加一个型号

1. 到 https://library.ldraw.org/omr/sets 找到套装并下载，放进 `models/`，文件名以套装编号开头。
   没有收录就在 BrickLink Studio 里搭好，直接用 `.io` 文件。
   旧版 Studio 的 `.io` 有加密，读不了时改用 Export as LDraw 导出。
2. 下载 https://library.ldraw.org/library/updates/complete.zip ，不用解压，放成 `ldraw/complete.zip`，
   程序会自动使用。只需要做一次。仍缺零件时，把非官方零件包 `ldrawunf.zip` 也放进 `ldraw/`。
   这个文件夹不会提交到 Git，换电脑时要再放一次。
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

## 找人代打

每次生成都会得到两个压缩包，界面里可以直接下载：

- `fit_test.zip`：试配件，建议先单独打。包括间隙量规，和从真实壳上截取的一段 24 mm 宽的试装环。
- `order.zip`：发给商家的完整资料。包括全部 STL、装配图、件数清单、生产要求、试配件和立体预览。

先问商家的最大成型尺寸，填进打印机尺寸再生成。STL 不带单位，要说明是毫米、1:1。

## 防晃垫块

内壁会伸出垫块和竖筋，顶住积木又平又厚的位置，避开突出件，不影响直线拆壳。
程序会算出积木在壳里还能晃多少（只包一部分时不算）。`[pads]` 里可调间隙，`--no-pads` 可关掉。

## 打印与组装

- STL 已经摆成分型面朝下。内腔顶部需要支撑。
- 文件名 `02_upper_x1y2z1` 表示第 2 件、上壳、X 第 1 份、Y 第 2 份、离分型面最近的一层。
- 法兰孔穿 M3 螺丝或细扎带。
- 指定总块数时，落在空白处的块不会生成，实际文件可能更少。
- 先用小套装试打，确认间隙合适再打大件。
- 硬壳挡磕碰，不能阻止积木被震松；侧面竖筋上可再贴 1 mm 薄海绵。

## 示例模型来源

`models/889-1-*.mpd` 来自 LDraw 官方零件库与模型库，作者信息保留在文件内，按 CC BY 2.0 分发，许可文本见 `models/CAreadme.txt`。
