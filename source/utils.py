import numpy as np
#Hàm xác định mức độ chồng lấn 2 box
def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA + 1)
    interH = max(0, yB - yA + 1)
    interArea = interW * interH
    if interArea == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    areaB = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    return interArea / float(areaA + areaB - interArea)
#Hàm tính tâm của 1 box
def centroid(box):
    return (box[0] + box[2]) * 0.5 , (box[1] + box[3]) * 0.5
#Hàm tính khoảng cách chuẩn hóa giữa 2 điểm
def norm_dist(a,b,diag):
    return np.hypot(a[0]-b[0], a[1]-b[1]) / (diag + 1e-6)
#Hàm tính độ tương đồng consin giữa 2 vector a và b
def cosine_sim(a,b):
    a = a/(np.linalg.norm(a) + 1e-6)
    b = b/(np.linalg.norm(b) + 1e-6)
    return float(np.dot(a,b))