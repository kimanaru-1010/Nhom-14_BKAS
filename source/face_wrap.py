import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

class FaceID:
    def __init__(self, model_pack="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"]):
        self.app = FaceAnalysis(name=model_pack, providers=providers)
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        self.gallery = {}  # Lưu {emp_id: embedding}

    def register(self, emp_id, img):
        """Đăng ký 1 khuôn mặt"""
        faces = self.app.get(img)
        if len(faces) == 0:
            raise ValueError("Không tìm thấy khuôn mặt trong ảnh")
        emb = faces[0].normed_embedding
        self.gallery[emp_id] = emb
        print(f"✅ Đăng ký {emp_id} thành công")

    def register_from_folder(self, folder_path):
        """Đăng ký tất cả ảnh trong thư mục"""
        for file in os.listdir(folder_path):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                emp_id = os.path.splitext(file)[0]
                img_path = os.path.join(folder_path, file)
                img = cv2.imread(img_path)
                if img is None:
                    print(f"❌ Lỗi đọc file: {img_path}")
                    continue
                try:
                    self.register(emp_id, img)
                except ValueError as e:
                    print(f"❌ {emp_id}: {e}")

    def search(self, img, threshold=0.35, return_score=False):
        """Tìm người giống nhất trong gallery, có thể trả cả score nếu cần"""
        faces = self.app.get(img)
        if len(faces) == 0:
            if return_score:
                return None, 0.0
            return None

        query_emb = faces[0].normed_embedding.reshape(1, -1)

        best_id = None
        best_score = -1
        for emp_id, emb in self.gallery.items():
            score = cosine_similarity(query_emb, emb.reshape(1, -1))[0][0]
            if score > best_score:
                best_score = score
                best_id = emp_id

        if best_score >= threshold:
            if return_score:
                return best_id, best_score
            return best_id

        if return_score:
            return None, best_score
        return None

