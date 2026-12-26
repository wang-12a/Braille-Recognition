# 英文盲文单字符识别

基于 PaddlePaddle 的 A–Z 分类实验。仓库包含数据、模型定义、48 组训练结果和演示程序。

## 下载完整权重

下载源码并解压，打开 [v1.0.0 完整权重](https://github.com/wang-12a/Braille-Recognition/releases/tag/v1.0.0)，下载 weights-1.zip、weights-2.zip、weights-3.zip。三个文件分别解压到含 gui_demo.py 的项目根目录，共用 models 文件夹。保留其中原有的 JSON 文件。确认 models 下有 48 个 pdparams 文件。SHA256SUMS 提供压缩包校验值。

外部图片经过点阵提取和合法点位筛查，再交给模型分类。测试集成绩仅适用于当前数据划分。
## 队友首次使用
在 Windows 64 位电脑安装含 Tk 的 Python 3.11，解压到 D 盘，在项目根目录打开 PowerShell，联网执行以下命令。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir paddlepaddle==3.3.0 numpy Pillow scipy matplotlib
~~~

以后双击 run_gui_demo.bat。预测使用本地权重，无需重新训练。

## 课堂流程
按 F11 全屏。每人讲 160–180 秒，按以下顺序交接。

1. F5 介绍项目与数据。A 到 Z 共 26 类，每类 60 张，训练、验证、测试各 42、9、9 张，总计 1092、234、234 张。
2. F2 对照 E02 与 A08，展示卷积核、通道、池化和分类层。
3. F2 对照 S06 与 R10，解释残差连接和小图入口。
4. F3 选同系列不同编号，结合 F4 讲超参数、训练秒数和最佳轮。每系列 12 组，每组 50 轮，最佳轮可能早于最后一轮。
5. F4 展示四个代表的测试表现，F6 对照参数量和速度。E02 答对 232/234，A08、S06、R10 各答对 234/234。AlexNet 轻量版少约 98.7% 的参数，多答对两张。ResNet50 轻量版少约 74.9% 的参数，本次正确数相同。标准版使用 224 像素输入与预训练，轻量版使用 28 像素输入从头训练，差异反映整套方案。不能单独归因于网络结构。
6. F1 打开 data/test 任一字母目录的一张图，再选 ext_test_samples 下单字符图。整表需先裁剪。筛查依赖图像特征，可能误判。外部 E、T、M 用于调试，不计入测试成绩。

results/最终对比.csv 保存四组结果。results/speed.json 为演示电脑单线程 CPU 预热 5 次后逐张预测 234 张测试图的中位耗时，含读图和预处理，不含加载模型、输入筛查和界面绘制。其他电脑速度可能不同。

