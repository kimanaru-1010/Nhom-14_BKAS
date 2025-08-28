import cv2

class IdentityManager:
    def __init__(self,face,reid,reid_thr = 0.60, face_thr = 0.3):
        self.face = face
        self.reid = reid
        self.reid_thr = reid_thr
        self.face_thr = face_thr
        self.known_names = {}
        self.track_features = {}
        self.track_boxes  = {}
    def recognize(self,frame,p_id,p_box):
        self.track_boxes[p_id] = p_box
        person_crop = frame[p_box[1]:p_box[3],p_box[0]:p_box[2]]
        name = "Unknown"
        face_result, face_score = self.face.search(person_crop, threshold = self.face_thr,return_score = True)
        if face_result and face_score >= self.face_thr:
            name = face_result
            feat = self.reid.extract_feat(person_crop)
            #Loại bỏ đặc trưng cũ cùng tên
            # (1) Duyệt qua known_names cùng tên -> loại đặc trưng cũ
            for old_id, old_name in list(self.known_names.items()):
                if old_name == name and old_id != p_id:
                    self.known_names.pop(old_id,None)
                    self.track_features.pop(old_id,None)
                    self.track_boxes.pop(p_id,None)
            #Cập nhập lại tên người đặc trưng với p_id mới
            self.known_names[p_id] = name
            self.track_features[p_id] = feat
        #Không nhận diện được mặt hoặc dưới mức threshold thì dùng reid
        else:
            feat = self.reid.extract_feat(person_crop)
            if not self.track_features:
                name = self.known_names.get(p_id,f"ID_{p_id}")
                self.known_names[p_id] = name
                self.track_features[p_id] = feat
            else:
                best_id, best_score = None, -1.0

                for pid_ref, feat_ref in self.track_features.items():
                    score = self.reid.compare_feats(feat_ref, feat)
                    if score > best_score:
                        best_score = score
                        best_id = pid_ref

                if best_id is not None and best_score >= self.reid_thr:
                    name = self.known_names.get(best_id,f"ID_{best_id}")
                    self.known_names[p_id] = name
                    self.track_features[p_id] = feat
                    if best_id != p_id:
                        self.known_names.pop(best_id,None)
                        self.track_features.pop(best_id,None)
                        self.track_boxes.pop(best_id,None)
                else:
                    #Không đủ giống ai ->đặt tên tạm theo p_id và lưu đặc trưng
                    name = self.known_names.get(p_id,f"ID_{p_id}")
                    self.known_names[p_id] = name
                    self.track_features[p_id] = feat
        return name