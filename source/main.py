import os  # Hỗ trợ làm việc với file, thư mục
import cv2  # xử lý ảnh, video, vẽ khung, đọc camera
import time  # thời gian thực
import numpy as np  # xử lý mảng dữ liệu ảnh
from ultralytics import YOLO  # load YOLOv8 để phát hiện đối tượng

from face_wrap import FaceID  # module tự viết
from reid_wrap import ReID     # module tự viết
from identity import IdentityManager
from config import *
from utils import compute_iou

# =========================
# TÙY CHỌN DEBUG
# =========================
SHOW_RAW_CHAIRS = False  # Vẽ khung ghế thô từ YOLO (trước khi ổn định)
PRINT_DET_COUNTS = False  # In số lượng người/ghế phát hiện mỗi frame

# ===== 1. Đăng ký khuôn mặt từ thư mục face =====
face = FaceID(model_pack="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])  # tạo đối tượng FACEID dùng model buffalo_l
faces_dir = "../faces"  # Thư mục chứa ảnh khuôn mặt
if not os.path.exists(faces_dir):
    print(f"❌ Không tìm thấy thư mục '{faces_dir}'")
    exit()

for file in os.listdir(faces_dir):
    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
        emp_id = os.path.splitext(file)[0]  # Lấy tên file làm id cho nv
        file_path = os.path.join(faces_dir, file)  # ghép đường dẫn thư mục face/...jpg
        # Đọc ảnh Unicode-safe
        img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"⚠ Không đọc được ảnh {file}")
            continue
        try:
            face.register(emp_id, img)  # đăng ký khuôn mặt, face chứa nhiều khuôn mặt
            print(f"✅ Đăng ký {emp_id} thành công")
        except ValueError as e:
            print(f"❌ {emp_id}: {e}")

# ===== 2. Khởi tạo ReID =====
reid = ReID(model_name="osnet_x1_0", device="cuda")

# ===== 3. Khởi tạo IdentityManager ====
iden = IdentityManager(face, reid, reid_thr=REID_MATCH_THR, face_thr=FACE_MATCH_THR)

# ===== 4. Load YOLOv8 segmentation model =====
model = YOLO("../yolov8m/yolov8m-seg.pt").to("cuda")  # Đường dẫn model
model.fuse()

# ===== 5. Mở camera hoặc video =====
video_path = "../video&output/video1.mp4"  # hoặc 0 để dùng webcam
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Không mở được video/camera")
    exit()

# ===== 6. Cấu hình output =====
fps = cap.get(cv2.CAP_PROP_FPS) or 30
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('../video&output/output.mp4', fourcc, fps, (width, height))

# ===== 7. Biến lưu thông tin =====
chairs_state = {}  # stable_id -> state dict
from stable_chair import StableChair_Manager  # <-- module quản lý ghế ổn định
from seat_fsm import update_chair_fsm        # <-- file chứa hàm FSM

# Khởi tạo StableChair_Manager (coi "person" là vật che khuất)
mgr = StableChair_Manager(
    gate_pos=0.30,
    gate_iou_min=0.02,
    miss_frames=120,
    enter_frames=2,
    chair_class_id=CHAIR_ID,
    occluder_classes=(PERSON_ID,),  # người có thể che ghế
    cover_thr=0.20,
    comfirm_frames=3,
    clear_frames=2
)

# ===== 8. Vòng lặp xử lý video =====
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (width, height))

    # --- YOLOv8 tracking ---
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        device=0,
        half=True
    )
    r = results[0]

    persons, chairs = {}, {}                 # persons: {track_id: bbox}; chairs: chỉ cần bbox
    det_boxes_all, det_classes_all = [], []  # cho occlusion của ghế

    # Lấy boxes + ids (CHỈ yêu cầu track_id cho người; GHẾ không bắt buộc track_id)
    for box in r.boxes:
        conf = float(box.conf[0])
        if conf < CONF_THR:
            continue

        cls_id = int(box.cls[0])
        coords = list(map(int, box.xyxy[0]))

        if cls_id == PERSON_ID:
            if box.id is None:
                # Người không có track_id thì bỏ qua (ReID/Face cần track_id ổn định)
                continue
            track_id = int(box.id[0])
            persons[track_id] = coords

        elif cls_id == CHAIR_ID:
            # GHẾ: KHÔNG cần track_id. Đưa bbox vào để StableChair_Manager ổn định.
            chairs[len(chairs)] = coords

        # Lưu toàn bộ detection (phục vụ occlusion)
        det_boxes_all.append(coords)
        det_classes_all.append(cls_id)

    if PRINT_DET_COUNTS:
        print(f"[DET] persons={len(persons)} chairs={len(chairs)}")

    # (Tùy chọn) Vẽ khung ghế thô để kiểm tra YOLO có thấy ghế không
    if SHOW_RAW_CHAIRS:
        for c in chairs.values():
            cv2.rectangle(frame, (c[0], c[1]), (c[2], c[3]), (255, 0, 0), 2)
            cv2.putText(frame, "CHAIR(det)", (c[0], c[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # ===== 8.1. NHẬN DIỆN NGƯỜI (cập nhật tên ngay) =====
    for p_id, p_box in persons.items():
        name = iden.recognize(frame, p_id, p_box)   # cập nhật known_names & track_boxes
        # vẽ người (tuỳ thích)
        cv2.rectangle(frame, (p_box[0], p_box[1]), (p_box[2], p_box[3]), (0, 255, 255), 2)
        cv2.putText(frame, f"{name} #{p_id}", (p_box[0], p_box[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # ===== 8.2. ỔN ĐỊNH GHẾ + OCCLUSION =====
    det_chair_boxes = list(chairs.values())  # chỉ cần bbox của ghế cho matching
    mgr.update(frame, det_chair_boxes, det_boxes_all, det_classes_all)

    # Dọn state cho ghế đã biến mất (nếu có)
    for sid in getattr(mgr, "just_removed", []):
        chairs_state.pop(sid, None)

    # ===== 8.3. CẬP NHẬT FSM GHẾ & VẼ OVERLAY =====
    # GỌI FSM TRƯỚC để đảm bảo chairs_state[sid] được khởi tạo đầy đủ
    for sid, tr in mgr.db.items():
        c_box = tr.box
        update_chair_fsm(frame, sid, c_box, persons, chairs_state, iden)

    # SAU ĐÓ mới inject thông tin occlusion (nếu muốn label có OCC ở frame kế tiếp)
    for sid, tr in mgr.db.items():
        st = chairs_state.get(sid, {})
        st["occluded"] = bool(tr.occluded)
        st["occ_cover"] = float(tr.occ_cover)
        st["occ_by"] = tr.occ_by
        chairs_state[sid] = st

    # ===== 8.4. GHI & HIỂN THỊ =====
    out.write(frame)
    cv2.imshow('Tracking', frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()
