# lego-shell

读取乐高套装的数字模型，自动生成贴合的**展示底座**，也可以生成可拆分的**保护壳**。需要 Python 3.11 以上。

```
pip install -r requirements.txt
python lego_shell.py
```

更方便的是图形界面，会自动打开浏览器，数据只在本机处理：

```
python app.py
```

在“要做什么”里选展示底座或保护壳，导入模型、改参数、点“生成”就能看到效果。
左键旋转，右键平移，滚轮缩放。满意后下载 STL。

命令行默认用自带的示例 889-1 雷达车。结果在 `output/`：STL 用来打印，`preview.html` 用浏览器打开就能看效果。

## 常用命令

```
python lego_shell.py --set 7140-1                       # 换型号
python lego_shell.py --set 7140-1 --printer 220x220x250 # 换打印机
python lego_shell.py --set 7140-1 --mode shell --pieces 12       # 保护壳：指定总块数
python lego_shell.py --set 7140-1 --mode shell --pieces 3x2x1x1  # 保护壳：X 3 份, Y 2 份, 上壳 1 层, 下壳 1 层
python lego_shell.py --set 7140-1 --mode shell --dry-run         # 保护壳：只看方案，不生成文件
```

长期不变的设置写在 `config.toml`，每一项都有注释。

## 展示底座

```
python lego_shell.py --set 7140-1 --theme carrier --text "X-WING"             # 停在航母甲板上
python lego_shell.py --set 7140-1 --theme spaceport --pitch 15 --lift 60      # 抬头飞行
```

- **场景主题** `--theme`：`plain` 素面、`apron` 停机坪、`carrier` 航母甲板、`spaceport` 太空港平台、
  `road` 公路街道、`moon` 月面、`sea` 海面。新主题加在 `themes.py` 里。
- **支撑方式** `--support`：
  - `parked` 直接停放：轮子、起落架或船底陷进贴合的浅坑；高低不一时自动加小垫台。
  - `saddle` 鞍座：两道托板整条贴着底面，像船台。
  - `branch` 主干分枝、`posts` 独立立柱：三个托爪，适合倾斜姿态。
  - `auto`：平放时优先停放，其次鞍座；倾斜时用托爪。
- **嵌入** `--embed`：轮子、起落架或船底嵌进底座多深（毫米），默认由稳定性分析自动决定，最少 3.2 mm（一块薄板厚）。
- **稳定性分析**（`stability.py`）：对 24 个方向各解一个线性规划，求接触面在摩擦锥约束下能平衡的最大侧推力，
  换算成能承受的倾斜角，滑动和倾倒都算在内。保守值已把摩擦打 6 折、重心抬高 10% 并向不利方向偏移。
  目标角度和摩擦系数在 `[stand]` 的 `stable_angle`、`friction`。这是静力分析，不含积木松脱、支架变形和冲击。
- **拼接** `--tiles`：底板超出打印机时自动切块（`auto`），也可写 `3x2`（X 方向 3 块、Y 方向 2 块）或 `off`（缩到一块以内）。
  切缝用动态规划求最优位置，避开支撑、嵌入坑和铭牌，相邻两行错缝。底面用蝴蝶榫（`keys.stl`）连接，需要涂胶。
  每块底面刻有编号，和 `order_sheet.html` 的装配图一致。先打 `fit_test/joint.stl` 试松紧，间隙改 `key_gap`。
- **姿态**：`--pitch` 抬头、`--roll` 侧倾、`--yaw` 朝向、`--lift` 离台高度（停放时不用）。
- **双色**：标线和文字统一凸起 0.8 mm。单喷头打 `stand.stl`，到底板顶面高度换色；
  多色打印机用 `color_base.stl` 加 `color_marks.stl`。
- **重心**按零件表面积估算，没有做强度仿真。
- **先试配**：`fit_test.zip` 里是从底座截下的一处接触面，先打它试贴合。

以下各节是保护壳模式（`--mode shell`）的说明。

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
- 切口位置自动避开突出件，并让各块大小均匀；太小的碎块会并到邻块。
- 先用小套装试打，确认间隙合适再打大件。
- 硬壳挡磕碰，不能阻止积木被震松；侧面竖筋上可再贴 1 mm 薄海绵。

## 大型套装

零件很多时只对外露表面采样，并自动放宽间距。一万件、1.5 米高的测试塔架：底座约 40 秒、内存 2.6 GB；
保护壳约 3 分钟、内存 5.7 GB，建议电脑有 16 GB 内存。

## 示例模型来源

`models/889-1-*.mpd` 来自 LDraw 官方零件库与模型库，作者信息保留在文件内，按 CC BY 2.0 分发，许可文本见 `models/CAreadme.txt`。
