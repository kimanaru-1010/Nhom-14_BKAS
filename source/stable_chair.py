import numpy as np
import cv2
from utils import compute_iou, centroid, norm_dist
class ChairTrack:
    def __init__(self, sid, box):
        self.sid   = sid
        self.box   = box
        self.hits  = 1
        self.miss  = 0
        self.visible = True
        # Occlusion temporal state
        self.occluded   = False
        self.occ_hits   = 0
        self.clear_hits = 0
        self.occ_cover  = 0.0
        self.occ_by     = (-1, -1)  # (det_idx, class_id)

    def update_box(self, box):
        self.box = box
        self.hits += 1
        self.miss = 0
        self.visible = True

class StableChair_Manager:
    def __init__(self, gate_pos = 0.30, gate_iou_min = 0.02,
                 miss_frames  = 20, enter_frames = 2,
                 #------ occlusion params(có thể tùy chỉnh tùy môi trường)--------
                 chair_class_id= 56,
                 occluder_classes = (0,),
                 cover_thr = 0.20,
                 comfirm_frames = 3,
                 clear_frames = 2):
        self.db = {} #sid ->ChairTrack
        self.next_sid = 1
        #matching
        self.gate_pos = gate_pos
        self.gate_iou_min = gate_iou_min
        self.miss_frames = miss_frames
        self.enter_frames = enter_frames
        self.spawn_hits = {} # det_idx->hits
        #occlusion
        self.chair_class_id = chair_class_id
        self.occluder_classes = occluder_classes
        self.cover_thr = cover_thr
        self.comfirm_frames = comfirm_frames
        self.clear_frames = clear_frames

    def _match_greedy(self, det_boxes, frame):
        """Ghép det_boxes (ghế mới) với tracks hiện có (vị trí + IoU).
           KHÔNG tăng miss ở đây. Chỉ ghi lại matched/unmatched."""
        H, W = frame.shape[:2]
        diag = float(np.hypot(H, W))

        # reset báo cáo cho frame này
        self.just_matched = set()
        self.unmatched_sids = set()
        self.just_removed = []  # sẽ dùng ở _update_occlusion khi xoá hẳn

        tracks_items = list(self.db.items())
        sids = [sid for sid, _ in tracks_items]
        tracks = [tr for _, tr in tracks_items]
        T = len(tracks)
        D = len(det_boxes)

        if D == 0 :
            # không có detection hoặc không có track: mọi track hiện có coi như unmatched
            for sid in sids:
                self.unmatched_sids.add(sid)
            # KHÔNG tăng miss tại đây
            return

        cost = np.full((D, T), 1e6, dtype=np.float32)
        for i, b in enumerate(det_boxes):
            c_det = centroid(b)
            for j, tr in enumerate(tracks):
                c_tr = centroid(tr.box)
                dc = norm_dist(c_det, c_tr, diag)  # 0..1
                iou = compute_iou(b, tr.box)
                if dc > self.gate_pos or iou < self.gate_iou_min:
                    continue
                cost[i, j] = 0.7 * dc + 0.3 * (1.0 - iou)

        matches, used_i, used_j = [], set(), set()
        for _ in range(min(D, T)):
            i, j = np.unravel_index(cost.argmin(), cost.shape)
            if cost[i, j] >= 1e5:
                break
            matches.append((i, j))
            cost[i, :], cost[:, j] = 1e6, 1e6
            used_i.add(i); used_j.add(j)

        # cập nhật matched (update_box tự reset miss & set visible=True)
        for i, j in matches:
            tracks[j].update_box(det_boxes[i])
            self.just_matched.add(sids[j])

        # các track không ghép -> đưa vào unmatched_sids (KHÔNG tăng miss ở đây)
        for j, sid in enumerate(sids):
            if j not in used_j:
                self.unmatched_sids.add(sid)

        # detections không ghép -> xử lý spawn như cũ (tuỳ cách bạn đang làm)
        # (không ảnh hưởng logic miss)
        for i in range(D):
            if i in used_i:
                self.spawn_hits.pop(i, None)
                continue
            self.spawn_hits[i] = self.spawn_hits.get(i, 0) + 1
            if self.spawn_hits[i] >= self.enter_frames:
                sid_new = self.next_sid
                self.next_sid += 1
                self.db[sid_new] = ChairTrack(sid_new, det_boxes[i])
                self.spawn_hits.pop(i, None)

    def _update_occlusion(self, det_boxes_all, det_classes_all):
        """
        Cập nhật occlusion và CHỈ TĂNG miss nếu:
          - track KHÔNG match ở _match_greedy (sid ∈ self.unmatched_sids)
          - và KHÔNG bị che (occluded=False).
        """
        if not self.db:
            return

        N = len(det_boxes_all)
        occ_classes = set(self.occluder_classes)

        for sid, tr in list(self.db.items()):
            # tính cover tối đa bởi các lớp occluder
            max_cover = 0.0
            culprit = (-1, -1)
            for idx in range(N):
                cls = det_classes_all[idx]
                if cls in occ_classes:
                    cov = compute_iou(tr.box, det_boxes_all[idx])
                    if cov > max_cover:
                        max_cover = cov
                        culprit = (idx, int(cls))

            # hysteresis xác nhận/bỏ xác nhận occlusion
            if max_cover >= self.cover_thr:
                tr.occ_hits = min(tr.occ_hits + 1, self.comfirm_frames)
                tr.clear_hits = 0
                tr.occ_cover = max_cover
                tr.occ_by = culprit
                if tr.occ_hits >= self.comfirm_frames:
                    tr.occluded = True
            else:
                tr.clear_hits = min(tr.clear_hits + 1, self.clear_frames)
                tr.occ_hits = max(0, tr.occ_hits - 1)
                tr.occ_cover = max_cover
                if tr.clear_hits >= self.clear_frames:
                    tr.occluded = False
                    tr.occ_by = (-1, -1)

            # --- QUYẾT ĐỊNH MISS & VISIBLE  ---
            matched = sid in getattr(self, "just_matched", set())
            unmatched = sid in getattr(self, "unmatched_sids", set())

            if matched:
                # update_box đã reset miss; giữ visible=True
                tr.visible = True
            elif unmatched:
                # chỉ tăng miss khi KHÔNG bị che
                if not tr.occluded:
                    tr.miss += 1
                    tr.visible = False
                else:
                    # bị che thì giữ visible=True để overlay không nhấp nháy
                    tr.visible = True
            else:
                # trường hợp hiếm: không rõ match/unmatch (an toàn: không đổi miss)
                pass

            # prune nếu quá hạn
            if tr.miss > self.miss_frames:
                self.just_removed.append(sid)
                del self.db[sid]

    def update(self, frame, det_chair_boxes, det_boxes_all=None, det_classes_all=None):
        # 1) ghép ghế mới với tracks (KHÔNG tăng miss ở đây)
        self._match_greedy(det_chair_boxes, frame)
        # 2) có full detections -> cập nhật occlusion & miss
        if det_boxes_all is not None and det_classes_all is not None:
            self._update_occlusion(det_boxes_all, det_classes_all)
        return self.db









