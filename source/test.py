import os #Hỗ trợ làm việc với file, thư mục
import cv2 # xử lý ảnh, video, vẽ khung, đọc camera
import time # thời gian thực
import numpy as np ##xử lý mảng dữ liệu ảnh
from ultralytics import YOLO # load YOLOv8 để phát hiện đối tượng
from face_wrap import FaceID #module tự viết
from reid_wrap import ReID # module tự viết
from identity import IdentityManager
from config import *
from source.main import chairs_state

# ===== 1. Đăng ký khuôn mặt từ thư mục face =====
face = FaceID(model_pack="buffalo_l") # tạo đối tượng FACEID dùng model buffalo_l

faces_dir = "../faces"  # Thư mục chứa ảnh khuôn mặt
if not os.path.exists(faces_dir):
    print(f"❌ Không tìm thấy thư mục '{faces_dir}'")
    exit()
for file in os.listdir(faces_dir):
    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
        emp_id = os.path.splitext(file)[0] # Lấy tên file làm id cho nv
        file_path = os.path.join(faces_dir, file) # ghép đường dẫn thư mục face/...jpg
        # Đọc ảnh Unicode-safe
        img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR) #np.fromfile đọc dữ liệu thô và imdecode chuyển về lại thành ảnh
        if img is None:
            print(f"⚠ Không đọc được ảnh {file}")
            continue
        try:
            face.register(emp_id, img) # đăng ký khuôn mặt, face chứa nhiều khuôn mặt
            print(f"✅ Đăng ký {emp_id} thành công")
        except ValueError as e:
            print(f"❌ {emp_id}: {e}")

# ===== 2. Khởi tạo ReID =====
reid = ReID(model_name="osnet_x1_0")
iden = IdentityManager(face,reid,reid_thr=REID_MATCH_THR, face_thr=FACE_MATCH_THR)
# ===== 3. Load YOLOv8 segmentation model =====
model = YOLO("../yolov8m/yolov8m-seg.pt")  # Đường dẫn model

# ===== 4. Mở camera hoặc video =====
video_path = "../video&output/video.mp4" # hoặc 0 để dùng webcam
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Không mở được video/camera")
    exit()

# ===== 5. Cấu hình output =====
width, height = 450, 800
fps = cap.get(cv2.CAP_PROP_FPS) or 30
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('../video&output/output.mp4', fourcc, fps, (width, height))

# ===== 6. Biến lưu thông tin =====
PERSON_ID = 0
CHAIR_ID = 56
chair_timers = {} # lưu thời điểm bắt đầu ghế trống
chair_elapsed = {} # lưu thời gian ghế trống
track_features = {}  # lưu vector ReID
face_gallery = {}    # lưu tên nhân viên đã nhận diện
known_names={}
chairs_state = {}
# ===== 7. Hàm tính IoU =====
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

# ===== 8. Vòng lặp xử lý video =====
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (width, height))
    results = model.track(frame, persist=True, tracker="bytetrack.yaml")#dùng yolov8 tracking để phát hiện và gán ID đối tượng
    # Đối với yolov5 thì results là class yolov5.utils.general.Dectections. thuộc tính results.xyxy[]
    # Đối với yolov8 thì results là list các đối tượng ultralytics.engine.results.Results tương ứng với từng frame
    r = results[0]
    persons, chairs = {}, {}  # key = track_id, value = bbox
    # Boxes chứa các thông tin đối tượng được tìm thấy

    for box in r.boxes:
        conf = float(box.conf[0])
        if conf < 0.4 or box.id is None:
            continue
        cls_id = int(box.cls[0])
        coords = list(map(int, box.xyxy[0]))
        track_id = int(box.id[0])

        if cls_id == PERSON_ID:
            persons[track_id] = coords
        elif cls_id == CHAIR_ID:
            chairs[track_id] = coords

    # Kiểm tra ghế trống
    chair_has_person = {cid: False for cid in chairs}
    for c_id, c_box in chairs.items():
        for p_box in persons.values():
            if compute_iou(c_box, p_box) > 0.07:
                chair_has_person[c_id] = True
                break

    # Xử lý thời gian rời ghế
    for c_id, c_box in chairs.items():
        if chair_has_person[c_id]:
            chair_timers[c_id] = None
            chair_elapsed[c_id] = 0
        else:
            if chair_timers.get(c_id) is None:
                chair_timers[c_id] = time.time()
            chair_elapsed[c_id] = time.time() - chair_timers[c_id]

        color = (0, 255, 0) if chair_has_person[c_id] else (0, 0, 255)
        label = f"Chair #{c_id}"
        if not chair_has_person[c_id]:
            label += f" | Away: {int(chair_elapsed[c_id])}s"

        cv2.rectangle(frame, (c_box[0], c_box[1]), (c_box[2], c_box[3]), color, 2)
        cv2.putText(frame, label, (c_box[0], c_box[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Nhận diện người
    for p_id, p_box in persons.items():
        name = iden.recognize(frame, p_id, p_box)

        cv2.rectangle(frame, (p_box[0], p_box[1]), (p_box[2], p_box[3]), (0, 255, 255), 2)
        cv2.putText(frame, f"{name} #{p_id}", (p_box[0], p_box[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow('Tracking', frame)
    out.write(frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()

