<h1 align="center" style="font-size:48px;">STAFF TRACKING</h1>

<p align="center">
  <a href="video&output/output.mp4">
    <img src="screenshot.png" width="650"><br/>
    <i>Click để xem video demo</i>
  </a>
</p>


## Introduction
Đây là một dự án cuối khóa **Python & ML 2025** của nhóm **14_BKAS** bao gồm các thành viên:  
- Nguyễn Trần Đức Hoàng  
- Đặng Khánh Linh  
- Trần Nguyễn Đức Hưng  

Cùng với sự hỗ trợ của TA **Nguyễn Duy Tân**.

Trong bối cảnh hiện nay, nhu cầu **giám sát nhân sự và tối ưu quản lý không gian làm việc** ngày càng trở nên quan trọng. Các tổ chức, doanh nghiệp và trường học không chỉ cần đảm bảo **an ninh – an toàn**, mà còn mong muốn nâng cao hiệu quả quản lý, theo dõi sự hiện diện và hành vi của từng cá nhân trong môi trường chung.  

Xuất phát từ yêu cầu đó, nhóm **14_BKAS** đã phát triển dự án **Staff Tracking** – một hệ thống giám sát thông minh kết hợp các công nghệ tiên tiến trong lĩnh vực **Computer Vision** và **Deep Learning**, bao gồm:  

- **YOLOv8**: mô hình phát hiện đối tượng mạnh mẽ, dùng để xác định **người và ghế** trong không gian.  
- **ByteTrack**: thuật toán theo dõi nhiều đối tượng (multi-object tracking), giúp duy trì ID ổn định cho từng cá nhân.  
- **ReID (OSNet)**: tái nhận diện đối tượng ngay cả khi mất dấu, bảo đảm sự liên tục trong giám sát.  
- **FaceID (InsightFace)**: nhận diện khuôn mặt nhân viên với độ chính xác cao, giảm thiểu nhầm lẫn.  
- **Finite State Machine (FSM)**: quản lý trạng thái ghế một cách logic và chặt chẽ, phân biệt:  
  - `EMPTY`: ghế đang trống.  
  - `OCCUPIED`: ghế do **chủ sở hữu hợp lệ** ngồi.  
  - `AWAY`: ghế có chủ nhưng chủ tạm rời đi; nếu có người khác ngồi vào → hệ thống tự động cảnh báo **vi phạm**.  

### 💡 Điểm nổi bật
- Kết hợp đồng thời **theo dõi (tracking)** và **nhận diện (recognition)** để đảm bảo vừa biết *ai* đang ngồi, vừa biết *ghế nào* đang được sử dụng.  
- Hệ thống có khả năng xử lý **real-time** trên cả CPU và GPU, dễ dàng triển khai trong môi trường thực tế.  
- Thiết kế **mô-đun**: mỗi thành phần (YOLO, ReID, FaceID, FSM) đều được đóng gói tách biệt, thuận tiện cho việc mở rộng và bảo trì.  

### 🎯 Ứng dụng tiềm năng
- **Doanh nghiệp**: Quản lý nhân viên, theo dõi sự hiện diện, hỗ trợ chấm công.  
- **Trường học**: Giám sát chỗ ngồi, đảm bảo học sinh đúng vị trí.  
- **Thư viện, phòng lab**: Theo dõi việc sử dụng tài nguyên, phát hiện chiếm chỗ bất hợp pháp.  
- **An ninh – giám sát**: Hỗ trợ phát hiện hành vi bất thường, tăng cường an toàn không gian chung.  

---

Dự án không chỉ là một **bài tập cuối khóa Python & Machine Learning 2025** mà còn là một sản phẩm có tiềm năng ứng dụng thực tế, minh chứng cho việc kết hợp **lý thuyết học thuật** với **giải pháp công nghệ thực tiễn**.  

## Cấu trúc dự án
```
Staff-Tracking/
├── .git/ # Git metadata
├── .idea/ # Cấu hình project (IDE)
├── .venv/ # Virtual environment
├── faces/ # Ảnh khuôn mặt (FaceID)
├── source/ # Code nguồn chính
│ ├── config.py # Tham số cấu hình YOLO, ReID, FaceID, FSM, video
│ ├── face_wrap.py # Module FaceID (InsightFace)
│ ├── reid_wrap.py # Module ReID (TorchReID + FAISS)
│ ├── identity.py # IdentityManager (Face + ReID)
│ ├── stable_chair.py # Quản lý ghế ổn định + occlusion
│ ├── seat_fsm.py # FSM quản lý trạng thái ghế
│ ├── utils.py # Hàm tiện ích (IoU, centroid,…)
│ ├── main.py # Pipeline chính (YOLO + Tracking + FaceID + ReID + FSM)
│ └── test.py # Demo rút gọn
├── test_setting_lib/ # Thư viện thử nghiệm
├── video&output/ # Video input & output
├── yolov8m/ # Model YOLOv8 (vd: yolov8m-seg.pt)
├── README.md # Tài liệu dự án
├── requirements.txt # Danh sách thư viện cần cài
└── screenshot.png # Ảnh minh họa
 ```
## Requirements

Python 3.10 - 3.11 tránh 3.12 vì torchreid và insightface chưa hỗ trợ ổn định.
```
Các thư viện chính :
PyTorch cài theo môi trường (CPU/GPU)
ultralytics          # YOLOv8 + tracking
insightface          # FaceID
onnx, onnxruntime    # hoặc onnxruntime-gpu nếu dùng GPU
torchreid            # Person Re-ID
faiss-cpu            # hoặc faiss-gpu nếu dùng GPU
scikit-learn
opencv-python, opencv-contrib-python
numpy, pandas, scipy, tqdm, pyyaml, matplotlib, seaborn
gdown, tensorboard
```

## Cách cài đặt môi trường cho dự án
### CPU-only (Window/Linux) không khuyến khích dùng 
Run `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu` in terminal

Nếu bạn chỉ sử dụng CPU thì trong main bạn cần phải thay đổi tham số đầu vào của đối tượng face, reid, model thành CPU.

### GPU (CUDA 11.8, Linux/Colab/Ubuntu server)
Run `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118` in terminal

### GPU (CUDA 12.x → dùng build cu121, chạy tốt cả driver CUDA 12.8)
Run` pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121` in terminal

Trong trường hợp bạn sử dụng GPU thì có thể chạy thử file testcaidat.py nằm trong thư mục test_setting_lib

## 📚 References

- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com) – Framework phát hiện đối tượng YOLOv8.  
- [YOLOv5 GitHub Repository](https://github.com/ultralytics/yolov5) – Dự án YOLOv5 tham khảo.  
- [torchreid](https://kaiyangzhou.github.io/deep-person-reid/) – Thư viện Re-ID (Person Re-Identification).  
- [InsightFace](https://github.com/deepinsight/insightface) – Thư viện nhận diện khuôn mặt.  
- [ByteTrack](https://github.com/ifzhang/ByteTrack) – Thuật toán multi-object tracking (MOT).  
- [FAISS](https://github.com/facebookresearch/faiss) – Thư viện tìm kiếm vector hiệu quả.  
- [OpenCV](https://docs.opencv.org) – Thư viện xử lý ảnh/video.  
- [PyTorch](https://pytorch.org) – Nền tảng Deep Learning sử dụng trong dự án.  

## Những hạn chế mà nhóm chưa giải quyết được

Mặc dù hệ thống hoạt động ổn định trong nhiều tình huống, dự án vẫn còn một số hạn chế cần được cải thiện:

1. **Hiệu năng real-time phụ thuộc phần cứng**  
   - Trên CPU, tốc độ xử lý khung hình còn thấp.  
   - Yêu cầu GPU (CUDA) để đạt real-time mượt mà.  

2. **Độ chính xác FaceID & ReID**  
   - Khi điều kiện ánh sáng kém, góc mặt lệch nhiều hoặc khuôn mặt bị che một phần, độ chính xác nhận diện giảm.  
   - Dataset huấn luyện (faces/) còn hạn chế về số lượng ảnh/nhân viên.  

3. **Occlusion (che khuất)**  
   - Dù đã xử lý bằng `StableChair_Manager`, nhưng trong trường hợp ghế bị che quá nhiều (ví dụ bởi nhiều người đứng che), hệ thống có thể nhận nhầm trạng thái ghế.  

4. **Quản lý trạng thái ghế (FSM)**  
   - FSM hiện chỉ có ba trạng thái chính (`EMPTY`, `OCCUPIED`, `AWAY`).    

5. **Nhận diện ghế trùng lặp**  
   - Trong một số trường hợp, YOLO có thể phát hiện **một ghế thành nhiều box khác nhau** (do NMS chưa loại hết).  
   - Điều này có thể gây ra tình trạng một ghế được quản lý thành nhiều ID ảo.  
   - Giải pháp: siết tham số `conf/iou` của YOLO hoặc bổ sung bước NMS hậu xử lý riêng cho lớp “ghế”.  

6. **Khả năng mở rộng**  
   - Chưa tích hợp API hoặc giao diện web/app để dễ dàng triển khai ngoài môi trường nghiên cứu.  
   - Chưa có cơ chế lưu trữ log và báo cáo thống kê dài hạn.  

7. **Tính ổn định cross-platform**  
   - Dự án chạy tốt trên Windows + GPU NVIDIA.  
   - Cần kiểm chứng thêm trên Linux server và macOS.  






