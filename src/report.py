"""根据实际运行的 JSON 生成 README，未拍摄时明确显示缺项。"""
import json
from common import ROOT,OUT

def main():
    cal = json.loads((OUT/'calibration_report.json').read_text(encoding='utf-8'))
    info_path = OUT/'image_info.json'
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding='utf-8'))
        photo = f'''![摄像头原图](data/photo.jpg)

图像 shape 为 `{info['shape']}`，dtype 为 `{info['dtype']}`；高 {info['height']}、宽 {info['width']}、通道数 {info['channels']}。
选取 `(u,v)={info['pixel_uv']}`，`img[v,u]` 的 BGR 值为 `{info['pixel_bgr']}`。
裁剪范围 `(x1,y1,x2,y2)={info['crop_xyxy']}`；改红区域为 `{info['red_xyxy']}`，右端与下端不包含。

![裁剪区域](results/crop.png)
![原图、改色、B、G、R、灰度对比](results/channels_comparison.jpg)

三个单通道保留结果仍为 `{info['shape']}` 的彩色数组，分别呈蓝、绿、红色；灰度图形状为 `{info['gray_shape']}`，只有亮度信息。
'''
        filtering = f'''![滤波对比](results/filter_comparison.jpg)
![同一区域放大](results/filter_zoom.png)

放大区域 `(x1,y1,x2,y2)={info['zoom_xyxy']}`，使用最近邻插值以观察像素。固定种子 42，从全部像素中无放回抽取 {info['noise_selected']} 个位置（{info['noise_fraction']:.2%}），一半设黑、一半设白。原本已为黑白的像素可能数值不变，因此实际发生数值变化的比例可能略小于 5%。
'''
    else:
        photo = '**待完成实拍：** 当前尚无 `data/photo.jpg`。运行拍照程序后执行处理与报告命令，即可自动补入照片、通道对比、坐标及像素记录。\n'
        filtering = '**待实拍照片生成滤波结果。**\n'
    matrix = '\n'.join('  '.join(f'{v:.6f}' for v in row) for row in cal['camera_matrix'])
    text = f'''# 视觉第二次作业：NumPy 与 OpenCV

## 环境与运行

Windows，Python 3.13.2，uv 独立 `.venv` 环境，NumPy 2.5.4，OpenCV 5.0.0。
选择 uv 是因为本次仅需 Python 包，创建独立环境和安装依赖较直接；Miniconda 还可管理非 Python 二进制依赖，但本次无需额外配置 Conda 环境。

在项目根目录运行（首次安装 uv：`python -m pip install uv`）：

```powershell
uv venv --python 3.13
uv pip install -r requirements.txt
.\\.venv\\Scripts\\python.exe src/capture.py
.\\.venv\\Scripts\\python.exe src/process.py
.\\.venv\\Scripts\\python.exe src/download_calibration.py
.\\.venv\\Scripts\\python.exe src/calibrate.py
.\\.venv\\Scripts\\python.exe src/report.py
```

编辑器的 Python 解释器选择 `.venv/Scripts/python.exe`。所有脚本依据自身位置定位项目，运行时不覆盖原图。

## 1. 摄像头拍照

`capture.py` 用 `VideoCapture` 打开摄像头并预览，按 **s** 保存 `data/photo.jpg`，按 **q** 退出；可用 `--camera 1` 切换设备。打开或读取失败时提示，并在 finally 中释放摄像头、关闭窗口。

本次使用用户提供的实拍照片；自动运行时摄像头未能打开，因此未声称通过本程序完成拍摄。拍照程序保留供本机运行。

## 2. 数组与通道操作

{photo}
**简答：** OpenCV 彩色图像按 **B、G、R（蓝、绿、红）** 排列；数组索引为 `[v,u]`，即先行后列。纯红色写为 `(0,0,255)`。

## 3. 椒盐噪声与中值滤波

在灰度图副本上添加约 **5%** 椒盐噪声，固定随机种子 **42**；比较 **3×3** 与 **9×9** 中值滤波。

{filtering}
**简答：** 从局部放大图可以看到，3×3 已去掉大部分黑白噪点，保留了更多毛绒纹理；9×9 的区域更平滑，但细小纹理明显减少，边缘也更模糊。

## 4. 棋盘相机标定

数据来自 [OpenCV 官方 samples/data](https://github.com/opencv/opencv/tree/4.x/samples/data)，仅使用 `left*.jpg`，下载来源与文件 SHA 记录在 `data/calibration/sources.json`。
棋盘为 **10 列×7 行方格**，对应 **9 列×6 行内角点**，共 54 个。
共读取 {len(cal['success'])+len(cal['failed'])} 张图片，成功 {cal['success_count']} 张；未通过：{', '.join(cal['failed'])}。仅成功图片参与标定，分辨率为 **{cal['image_size'][0]}×{cal['image_size'][1]}**，传入顺序为 `(宽,高)`。

检测后用 `cornerSubPix` 进行亚像素优化。三维点按与二维角点一致的顺序生成，Z=0，相邻角点间距为 1 棋盘单位。

![角点1](results/corners_left01.jpg)
![角点2](results/corners_left02.jpg)
![角点3](results/corners_left03.jpg)

内参矩阵 K：

```text
{matrix}
```

畸变系数 `(k1,k2,p1,p2,k3)`：

```text
{', '.join(f'{v:.9f}' for v in cal['dist_coeffs'])}
```

`calibrateCamera` 返回的 **RMS 重投影误差：{cal['rms']:.6f} 像素**。
参数保存在 `results/camera_params.npz`，键为 `camera_matrix`、`dist_coeffs`、`image_size`、`rms`、`pattern_size`。详细成功列表及逐图 RMS 见 `results/calibration_report.json`。

![去畸变前后对比](results/undistort_comparison.jpg)

使用成功检测的第一张图片 `left01.jpg`，调用 `undistort`，输出保留原分辨率并沿用 K。

**简答：** `fx、fy` 是水平和垂直方向以像素表示的焦距；`cx、cy` 是主点在图像中的横、纵坐标。
本参数属于官方数据集的相机，不能直接用于电脑摄像头的准确校正，也不用于推算米制距离。

## 参考

- [OpenCV 摄像头采集](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html)
- [NumPy 索引](https://numpy.org/doc/stable/user/basics.indexing.html)
- [OpenCV 相机标定](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    print('README.md updated')

if __name__ == '__main__':
    main()
