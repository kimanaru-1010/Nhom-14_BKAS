PERSON_ID = 0
CHAIR_ID = 56
# Ngưỡng và tham số liên quan ghế và người
CONF_THR = 0.4      # Ngưỡng tin cậy lọc kết quả từ YOLO
IOU_ON  = 0.15      # vào ghế
IOU_OFF = 0.07      # rời ghế
ENTER_FRAMES = 5     # số frame xác nhận "đã ngồi"
LEAVE_FRAMES = 5    # số frame xác nhận "đã rời"
#Thông số nhận diện danh tính
REID_MATCH_THR = 0.60
FACE_MATCH_THR = 0.30
# Video
width, height = 450, 800
OWNERSHIP_SECONDS = 4
AWAY_TIMEOUT = 1e8