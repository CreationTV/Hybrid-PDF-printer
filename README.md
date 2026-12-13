# 🖋️ Hybrid PDF Plotter

**把 PDF / Word 变成手写体 G-code，直接驱动 GRBL 写字机器人落笔。**

开源、纯本地、断网可用：上传 → 清洗排版 → 单线手写体 → 仿真预览 → USB 串口直发，一条龙。

> 适合：想把讲义/报告/公式"手写"出来的人；用 GRBL / 写字机做展板、签到、文创的人；想研究 PDF → 笔画 → G-code 全链路的人。

---

## 📑 目录

- [✨ 亮点](#features)
- [🚀 三分钟上手](#quickstart)
- [🖥️ Web 工作台导览](#web)
- [⌨️ CLI 速查](#cli)
- [📄 Word（.docx）支持](#docx)
- [🖨️ 硬件与连接](#hardware)
- [❓ 常见问题](#faq)
- [🧪 开发与测试](#dev)
- [📁 目录结构](#tree)
- [🙏 致谢与许可](#license)

---

<a id="features"></a>
## ✨ 亮点

| | 能力 | 一句话说明 |
|---|---|---|
| 📄 | **PDF / DOCX 同一条流水线** | Word 先转 A4 PDF，之后清洗、手写、预览、串口全部通用 |
| ✍️ | **单线手写体引擎** | 375 个 `.tfont` 字库 + 缺字骨架化兜底，抖动 / 字距 / 最小步进可调 |
| ∑ | **公式原位单线化** | 分式、求和、积分、根号、矩阵按区域切片，不错位、不断笔 |
| 🧹 | **智能清洗** | 一键去掉虚线框、浅底纹、页眉页脚，保留表格线、流程图、坐标轴 |
| 🖐️ | **画布自由排版** | 框选拖动、四角等比缩放、批量多选、方向键微调、`Delete` 隐藏 |
| 🔍 | **G-code 级仿真** | 反解析真实刀路，出纸面图 / 叠合图 / 刀路图 / 离线回放 HTML |
| 🎮 | **设备控制台** | 点动对零、巡边、抬落笔、暂停继续急停、无级调速、实时写字进度 |
| 🖨️ | **原样直打** | 不换字体，直接按原文排版骨架化输出（公式/表格逻辑保持一致） |
| 🌗 | **深 / 浅色主题** | 一键切换，偏好自动记住 |
| 🔌 | **零硬件也能玩** | 内置 `mock:grbl` 仿真端口，全套流程无机器可跑 |

---

<a id="quickstart"></a>
## 🚀 三分钟上手

### 1️⃣ 准备环境（只需一次）

- Windows 10/11 + **Python 3.10（64 位）**
- 安装依赖：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> 没有 `.venv`？先创建：`python -m venv .venv`，再执行上面的安装命令。
> 首次生成会加载字库，可能慢几秒；之后走缓存。

### 2️⃣ 启动工作台

**双击 `启动工作台.bat`**，或者：

```powershell
.venv\Scripts\python.exe run_web.py            # 默认 http://127.0.0.1:8000
.venv\Scripts\python.exe run_web.py --port 8080 --reload
```

浏览器会自动打开；没打开就手动访问 <http://127.0.0.1:8000>。

### 3️⃣ 跑第一张（不想准备文件就点"加载内置示例 PDF"）

1. **上传** PDF / DOCX（或点示例）
2. **选字库**（搜索关键字，如"如果梦"）
3. **调参数**：字号、行距、字距、抖动、页边距
4. 点 **生成并仿真预览**
5. 右侧看纸面成稿图 → 切"交互式书写回放"看笔顺
6. 接机器：设备台选串口 → 连接 → 点动对零 → 发送当前页

> 没有机器？串口里选 **`mock:grbl`**，一样能完整演练。

---

<a id="web"></a>
## 🖥️ Web 工作台导览

顶部两枚按钮切换 **转换** / **设备**：

### 转换台
- 点击 **转换设置** 旁的「文档」「字库」「参数」等按钮，直接跳到对应设置。手动输入的文字在切换模式后仍会保留。
- 生成后，在预览区选择页码、切换视图，或直接下载当前页的 G-code、SVG 和统计 JSON。窄屏下点击「预览」可跳到结果。
- 用滚轮或 **预览 − / +** 查看细节。点击预览百分比或双击画布空白处恢复适合窗口的大小。**输出比例** 会改变实际书写尺寸并重算 G-code。
- 展开 **元素编辑** 可批量选择、缩放或隐藏文档元素。关闭框选后，可按住鼠标左键拖动画布。展开 **页面统计** 可查看耗时、抬笔次数和边界。
- 点击 **折叠** 收起预览栏，点击右侧 **展开预览** 恢复。生成成功后会自动展开。
- 🟦 进度提示是右上角小浮层，完成后自动消失

### 设备台
| 列 | 内容 |
|---|---|
| ① 串口 + 点动 | 端口、波特率、XY/Z 点动、抬落笔、对零 |
| ② 机器设置 | 原点角、参照基准、轴映射、速度预设 |
| ③ 发送控制 | 发送当前页 / 全部、暂停继续急停、命令输入、日志 |
| ④ 实时进度 | 笔尖位置、已写行数、实时倍率 |

- 🌗 右上角太阳/月亮切换主题
- 📊 底部状态栏：连接状态、点位数、速度、当前作业

---

<a id="cli"></a>
## ⌨️ CLI 速查

```powershell
.venv\Scripts\python.exe cli.py <命令> [参数]
```

| 命令 | 作用 | 例子 |
|---|---|---|
| `convert` | PDF/DOCX → SVG / G-code / 预览 | `cli.py convert 报告.pdf -o out --font 如果梦` |
| `preview` | G-code → 纸面 / 叠合 / 刀路 / HTML | `cli.py preview out --page 1` |
| `text` | 手动文字 → 手写 G-code | `cli.py text --text "你好" --out out` |
| `calibrate` | 生成 60×60mm Z 轴校准卡 | `cli.py calibrate -o out` |
| `fonts` | 列推荐字库 | `cli.py fonts --search 梦` |
| `ports` | 列串口（含 `mock:grbl`） | `cli.py ports` |
| `send` | 发送 .gcode / 页面目录 | `cli.py send out --port COM3 --yes` |

常用开关：`--direct-print`（原样直打）、`--backend builtin`（DOCX 纯 Python 渲染）、`--mock-delay 0.01`（仿真加速）。

---

<a id="docx"></a>
## 📄 Word（`.docx`）支持

上传 `.docx` 会自动转成 A4 PDF，再走同一条流程。转换后端按顺序尝试：

1. **LibreOffice**（检测到 `soffice` 即用，跨平台）
2. **Word / WPS COM**（Windows，超时保护、自动关闭）
3. **内置纯 Python 渲染器**（零外部依赖，任何机器可用）

强制只走内置：设置环境变量 `HYBRID_DOCX_BACKEND=builtin`。
旧版 `.doc` 请先在 Word/WPS 里另存为 `.docx` 或 `.pdf`。

---

<a id="hardware"></a>
## 🖨️ 硬件与连接

- **控制器**：GRBL（USB 串口，CH340 / CP210x / FTDI 自动置顶）
- **发送前**：默认 `G92 X0 Y0 Z0` 把当前位置设为原点（可在设备台关掉）
- **坐标映射**：四角原点 + 页面/字边界参照 + `flip_x` / `flip_y` / `swap_xy`，改完点动与 G-code 同步生效
- **安全**：暂停 / 继续 / 急停随时可用；多页换纸会停住等你确认
- **无硬件**：选 `mock:grbl`，按行等 `ok` 回执，行为与真机一致

---

<a id="faq"></a>
## ❓ 常见问题

<details>
<summary><b>生成很慢 / 一直转圈？</b></summary>

首次会加载字库和 PDF 渲染，3 页通常几秒到十几秒；公式密集页会更久。看右上角浮层的阶段文字判断卡在哪一步。
</details>

<details>
<summary><b>字库列表是空的？</b></summary>

确认 `fonts_tfont/` 目录存在且含 `.tfont` 文件；在"② 字库"里清空搜索词或点"推荐"。
</details>

<details>
<summary><b>串口里没有我的设备？</b></summary>

先关掉占用串口的其他软件（串口助手、Arduino IDE），再点刷新；驱动装好前设备不会出现。实在没有就先用 `mock:grbl`。
</details>

<details>
<summary><b>写出来位置偏 / 镜像了？</b></summary>

到设备台检查"原点角、参照基准、flip_x / flip_y / swap_xy"；点动方向也要与之一致。改完先空跑一页。
</details>

<details>
<summary><b>想保留原文字体，不换手写体？</b></summary>

用 **原样直打**：Web 顶栏按钮，或 CLI `--direct-print`，或配置 `handwriting.direct_print: true`。
</details>

<details>
<summary><b>能不用浏览器吗？</b></summary>

可以，全部能力都有 CLI（见上表）；Web 只是更好用的壳。
</details>

---

<a id="dev"></a>
## 🧪 开发与测试

```powershell
.venv\Scripts\python.exe -m pytest -q          # 全量
.venv\Scripts\python.exe -m pytest tests/test_m2_pipeline.py -q
```

可选的浏览器检查需要 Node.js 和 Edge。启动本地工作台后，在另一个 PowerShell 窗口运行以下命令。检查会生成示例文件，不连接写字机。

```powershell
$uiTools = Join-Path $env:TEMP 'hybrid-ui-tools'
npm install --prefix $uiTools --no-save playwright-core
$env:NODE_PATH = Join-Path $uiTools 'node_modules'
node scripts/check_web_ui.cjs http://127.0.0.1:8000/
```

- 入口：`src/web_app.py`（FastAPI + 单页前端）、`run_web.py`（启动器）、`cli.py`（命令行）
- 配置：`config/pipeline_config.yaml`、`config/machine_profile.yaml`（设备台保存的机器档案）
- 输出：`output/<作业名>/`（SVG、`page_XX.gcode`、预览 PNG、回放 HTML）
- 仓库根的 `python3.cmd` 是给 cmd 环境准备的 `python3` 转发，测试命令可直接用

---

<a id="tree"></a>
## 📁 目录结构

```
Hybrid-PDF-printer/
├─ run_web.py            # Web 工作台启动器
├─ cli.py                # 命令行入口
├─ src/                  # 转换、字库、G-code、设备、Web
├─ fonts_tfont/          # .tfont 单线手写字库
├─ fonts_fallback/       # 缺字符号兜底
├─ samples/              # 示例 PDF
├─ config/               # 流水线与机器配置
├─ tests/                # pytest 用例
├─ output/               # 生成结果（可清理）
├─ vendor/CNCDraw/       # 依赖的 CNC 绘图库
└─ 启动工作台.bat        # 双击启动
```

---

<a id="license"></a>
## 🙏 致谢与许可

- 字库来自社区作者，版权归各字库作者所有；请勿二次售卖字库。
- 依赖：[PyMuPDF](https://pymupdf.readthedocs.io/)、[FastAPI](https://fastapi.tiangolo.com/)、[CNCDraw](https://github.com/jiangmuran/CNCDraw) 等。
- 本仓库暂未附带 `LICENSE` 文件；商用或再分发前请先联系维护者。

---

<p align="center"><sub>Made for pen plotters · 让机器替你写字 ✍️</sub></p>
