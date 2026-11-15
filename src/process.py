"""数组、通道和椒盐噪声实验，所有坐标采用 (u=x, v=y)。"""
import json
import cv2
import numpy as np
from common import ROOT, OUT, save, panel

def main():
    img = cv2.imread(str(ROOT / 'data/photo.jpg'))
    if img is None:
        raise FileNotFoundError('请先运行 src/capture.py 拍摄 data/photo.jpg。')
    h,w,c = img.shape
    u,v = w//2,h//2
    crop_box = [w//4,h//4,3*w//4,3*h//4]
    x1,y1,x2,y2 = crop_box
    crop = img[y1:y2,x1:x2].copy()
    modified = img.copy()
    red_box = [w//10,h//10,max(w//10+1,3*w//10),max(h//10+1,3*h//10)]
    a,b,d,e = red_box
    modified[b:e,a:d] = (0,0,255)
    channels = []
    for i, name in enumerate(('blue','green','red')):
        layer = np.zeros_like(img)
        layer[:,:,i] = img[:,:,i]
        save(f'only_{name}.png',layer)
        channels.append(layer)
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    save('crop.png',crop)
    save('modified.png',modified)
    save('gray.png',gray)
    save('channels_comparison.jpg',panel(list(zip(['Original','Red patch','B only','G only','R only','Grayscale'],[img,modified,*channels,gray])),3))
    rng = np.random.default_rng(42)
    count = round(gray.size*.05)
    indices = rng.choice(gray.size,count,replace=False)
    noisy = gray.copy()
    noisy.flat[indices[:count//2]] = 0
    noisy.flat[indices[count//2:]] = 255
    m3,m9 = cv2.medianBlur(noisy,3),cv2.medianBlur(noisy,9)
    items = [('Gray',gray),('Salt & pepper 5%',noisy),('Median 3x3',m3),('Median 9x9',m9)]
    for name,arr in [('noisy.png',noisy),('median_3.png',m3),('median_9.png',m9)]:
        save(name,arr)
    save('filter_comparison.jpg',panel(items,2))
    # 相同坐标区域以最近邻插值放大，便于直接观察像素、边缘和纹理。
    zx,zy = max(0,w//2-40),max(0,h//2-40)
    zoom = [(name,cv2.resize(arr[zy:min(h,zy+80),zx:min(w,zx+80)],(320,320),interpolation=cv2.INTER_NEAREST)) for name,arr in items]
    save('filter_zoom.png',panel(zoom,2,(320,320)))
    stats = dict(shape=list(img.shape),dtype=str(img.dtype),height=h,width=w,channels=c,pixel_uv=[u,v],pixel_bgr=img[v,u].tolist(),crop_xyxy=crop_box,red_xyxy=red_box,gray_shape=list(gray.shape),zoom_xyxy=[zx,zy,min(w,zx+80),min(h,zy+80)],seed=42,noise_selected=count,noise_fraction=count/gray.size)
    (OUT/'image_info.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
