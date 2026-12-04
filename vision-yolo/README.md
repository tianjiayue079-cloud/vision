# YOLO11 黄色玩具目标检测

## 1. 目标与视频采集

本实验识别画面里的黄色玩具，统一使用类别 `yellow_toy`。素材来自三段自己用手机拍摄的竖屏视频，拍摄地点为同一个桌面。拍摄时用手移动玩具，改变位置、距离和角度，部分帧出现贴边裁切或遮挡。项目使用了副本，保留源帧顺序，尺寸统一为 360 × 640，播放帧率为 30 fps。副本已去除音轨与原文件元数据。

| 视频 | 拍摄内容 | 长度 | 数据用途 |
| --- | --- | ---: | --- |
| [video01](recordings/video01.mp4) | 一次移动托盘里的四只黄色小玩具 | 4.87 秒 | 训练 |
| [video02](recordings/video02.mp4) | 移动单只圆形黄色玩具 | 5.50 秒 | 验证 |
| [video03](recordings/video03.mp4) | 移动一只叠层造型的黄色玩具 | 6.00 秒 | 独立测试和新视频推理 |

## 2. 抽帧、标注和分组

用 OpenCV 每隔 **6 帧**抽取一张图，约 **0.20 秒**一张。筛选比较当前帧与上一张保留帧的灰度像素差，同时查看画面是否可辨认和具有有效目标。三段视频有 83 张候选图，复核后均保留。文件名保留视频编号和从 0 开始的帧号，例如 `video03_000114.jpg`。[抽帧清单](dataset/frames.csv)

先用颜色范围辅助定位黄色区域，再逐帧核对外缘。四个玩具同框时，分别修正前后玩具重叠的边界。遮挡和画面裁切处按可见轮廓标注，每只可见的玩具各有一个框。[复核过的像素坐标](annotations/boxes.csv)

| 集合 | 视频来源 | 图片数 | 框数 |
| --- | --- | ---: | ---: |
| Train | video01 | 25 | 100 |
| Val | video02 | 28 | 28 |
| Test | video03 | 30 | 30 |
| **合计** | **3 段** | **83** | **158** |

同一视频始终只出现在一个集合中。图片和标签按主名对应。每行标签为 `class_id x_center y_center width height`，类别编号为 0。坐标按图像宽高分别归一化。[YOLO 配置](dataset/data.yaml)

![训练、验证和测试各一张标注示例](docs/annotations.jpg)

## 3. 环境和复现命令

环境是 Windows、Python 3.13.2、PyTorch 2.8.0+cpu、Ultralytics 8.3.204 和 OpenCV 5.1.0。以官方预训练 `yolo11n.pt` 微调，CPU 训练 **26 轮**，输入尺寸 **416**，批大小 **8**，优化器为 AdamW，初始学习率 0.002，随机种子 42。[实际训练参数](runs/train/args.yaml) · [官方模型权重](https://huggingface.co/Ultralytics/YOLO11/blob/main/yolo11n.pt)

以下命令在仓库项目目录中运行。Windows 可直接使用虚拟环境里的 Python。

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
& $python scripts/extract_split.py --interval 6 --dataset .local/rebuilt
& $python scripts/train.py --model yolo11n.pt --device cpu --epochs 26 --imgsz 416 --batch 8 --name train_repro
& $python scripts/evaluate.py --weights runs/train_repro/weights/best.pt --device cpu --imgsz 416 --name test_repro
& $python scripts/predict_video.py --weights runs/train_repro/weights/best.pt --source recordings/video03.mp4 --device cpu --imgsz 416 --conf 0.067 --output runs/predict_repro
```

源视频副本、复核过的标签和权重都已保存在仓库中。复查现有结果时，可直接使用 [best.pt](runs/train/weights/best.pt) 来评估和推理。复训用的官方预训练文件可自动下载，也可将下载的本地路径传给 `--model`。

## 4. 训练曲线与独立评估

训练只使用 video01，按 video02 的验证表现保存最优权重。用该权重独立评估 video03 的 30 张测试图片。

| Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: |
| 0.4382 | 0.3124 | 0.3095 | 0.0434 |

最终权重在验证集上的 mAP50 是 0.995，mAP50-95 是 0.923。叠层玩具的测试指标明显下降，说明同一桌面上更换玩具造型也会影响检测与定位。[训练记录](runs/train/results.csv) · [验证矩阵](runs/train/confusion_matrix.png) · [独立测试指标](runs/test/metrics.json) · [测试矩阵](runs/test/confusion_matrix.png)

![训练损失和验证指标曲线](runs/train/results.png)

## 5. 新视频推理与误差分析

对预留的 video03 完整推理，输出 **180 帧、6 秒**的标注视频。每个输出框包含类别名和置信度。展示阈值 0.067 来自 [验证集 F1 曲线](runs/train/BoxF1_curve.png)。[推理视频](runs/predict/video03_pred.mp4) · [逐帧记录](runs/predict/frame_results.csv)

![识别成功、遮挡漏检与只框到头部的对比](runs/predict/examples.jpg)

在 0.067 的展示阈值下，30 张测试图有 **9 张**与标注的 IoU 达到 0.50，15 张没有输出框，6 张有框但 IoU 低于 0.50。第 114 帧（3.8 秒）出现贴边和手部遮挡，模型漏检。第 18 帧（0.6 秒）只框到玩具的头部，IoU 为 0.28。训练片段集中在圆形小玩具，下次优先补拍不同角度的叠层玩具和部分遮挡片段，再用另一段新视频独立测试。

## Bash 注释练习

[查看命令逐条注释](bash/train.sh)。其中包括删除文件与终止进程的示例，训练通过上文的 Python 命令运行。

## 参考与许可

[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [训练文档](https://docs.ultralytics.com/modes/train/) · [验证文档](https://docs.ultralytics.com/modes/val/) · [AGPL-3.0 许可](LICENSE)
