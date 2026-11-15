"""官方 left 棋盘数据：10×7 方格，9×6 内角点。"""
import json
import cv2
import numpy as np
from common import ROOT,OUT,save,panel

def main():
    pattern = (9,6)
    obj = np.zeros((pattern[0]*pattern[1],3),np.float32)
    obj[:,:2] = np.mgrid[0:pattern[0],0:pattern[1]].T.reshape(-1,2)
    objects,images,success,failed = [],[],[],[]
    size = None
    criteria = (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.001)
    for path in sorted((ROOT/'data/calibration').glob('left*.jpg')):
        img = cv2.imread(str(path))
        if img is None:
            failed.append(path.name)
            continue
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        current_size = gray.shape[::-1]
        ok,corners = cv2.findChessboardCorners(gray,pattern)
        if not ok:
            failed.append(path.name)
            continue
        if size is None:
            size = current_size
        if size != current_size:
            failed.append(path.name + ' (resolution mismatch)')
            continue
        refined = cv2.cornerSubPix(gray,corners,(11,11),(-1,-1),criteria)
        objects.append(obj.copy())
        images.append(refined)
        success.append(path.name)
        cv2.drawChessboardCorners(img,pattern,refined,ok)
        save(f'corners_{path.stem}.jpg',img)
    if len(success)<3:
        raise RuntimeError(f'仅 {len(success)} 张检测成功，请检查棋盘尺寸及数据。')
    rms,K,dist,rvecs,tvecs = cv2.calibrateCamera(objects,images,size,None,None)
    np.savez(OUT/'camera_params.npz',camera_matrix=K,dist_coeffs=dist,image_size=np.array(size),rms=rms,pattern_size=np.array(pattern))
    per_view = []
    for xyz,uv,r,t in zip(objects,images,rvecs,tvecs):
        projected,_ = cv2.projectPoints(xyz,r,t,K,dist)
        error = uv.reshape(-1,2)-projected.reshape(-1,2)
        per_view.append(float(np.sqrt(np.mean(np.sum(error**2,axis=1)))))
    original = cv2.imread(str(ROOT/'data/calibration'/success[0]))
    corrected = cv2.undistort(original,K,dist,None,K)
    save('undistorted.png',corrected)
    save('undistort_comparison.jpg',panel([('Original '+success[0],original),('Undistorted',corrected)],2,(640,480)))
    report = dict(pattern=list(pattern),image_size=list(size),success_count=len(success),success=success,failed=failed,camera_matrix=K.tolist(),dist_coeffs=dist.ravel().tolist(),rms=float(rms),per_view_rms=dict(zip(success,per_view)))
    (OUT/'calibration_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
