import torch
import torchreid
import faiss
import numpy as np
import cv2
from torchvision import transforms
from sklearn.metrics.pairwise import cosine_similarity



class ReID:
    def __init__(self, model_name="osnet_x1_0", device="cuda"):
        # Khởi tạo model re-ID
        self.model = torchreid.models.build_model(
            name=model_name,
            num_classes=1,
            pretrained=True
        )
        self.model.eval()
        self.model.to(device)
        self.device = device

        # Chuẩn bị preprocess
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # FAISS index
        self.index = faiss.IndexFlatIP(512)  # OSNet output dim
        self.gallery_ids = []  # emp_id list song song với index

    def embed(self, img_bgr):
        """Tính vector đặc trưng từ ảnh thân người"""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(tensor)
        feat = torch.nn.functional.normalize(feat, dim=1)
        return feat.cpu().numpy().flatten()

    def add_to_gallery(self, emp_id, vec):
        """Thêm vector vào gallery"""
        self.index.add(vec[np.newaxis, :])
        self.gallery_ids.append(emp_id)

    def match_gallery(self, vec, threshold=0.55):
        """Tìm emp_id gần nhất trong gallery"""
        if self.index.ntotal == 0:
            return None, 0.0
        D, I = self.index.search(vec[np.newaxis, :], 1)
        if D[0][0] >= threshold:
            return self.gallery_ids[I[0][0]], float(D[0][0])
        return None, float(D[0][0])

    def extract_feat(self, img):
        """Nhận ảnh BGR numpy, trả về feature vector"""
        if img is None:
            return None
        # Resize và chuẩn hóa ảnh
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(img_tensor)
        return feat.cpu().numpy().flatten()

    def compare_feats(self, feat1, feat2):
        """So sánh 2 vector đặc trưng ReID, trả về độ giống (0-1)"""
        if isinstance(feat1, np.ndarray) and isinstance(feat2, np.ndarray):
            return float(cosine_similarity(feat1.reshape(1, -1), feat2.reshape(1, -1))[0][0])
        else:
            raise TypeError("Feature phải là numpy.ndarray")