"""摄像头预览：s 保存，q 退出。"""
import argparse
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError('无法打开摄像头，请检查权限、设备编号或其他程序占用。')
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('摄像头读取画面失败。')
            cv2.imshow('Camera: S save / Q quit', frame)
            key = cv2.waitKey(1) & 0xff
            if key == ord('s'):
                path = ROOT / 'data/photo.jpg'
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), frame):
                    raise RuntimeError('照片保存失败。')
                print(f'Saved: {path}', flush=True)
            elif key == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
