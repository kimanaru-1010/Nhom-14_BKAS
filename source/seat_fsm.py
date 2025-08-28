import time
import cv2
from config import IOU_ON, IOU_OFF, ENTER_FRAMES, LEAVE_FRAMES, OWNERSHIP_SECONDS, AWAY_TIMEOUT, REID_MATCH_THR
from utils import compute_iou

# ======================== HELPER ========================

def center_in(p_box, c_box, margin=0):
    """
    Trả về True nếu tâm của bbox người (p_box) nằm trong bbox ghế (c_box).
    margin: cho phép sai số nhỏ.
    """
    px1, py1, px2, py2 = p_box
    cx1, cy1, cx2, cy2 = c_box
    cx, cy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
    return (cx1 - margin) <= cx <= (cx2 + margin) and (cy1 - margin) <= cy <= (cy2 + margin)

def best_person_for_chair(persons, c_box):
    """
    Chọn người có IoU lớn nhất với ghế (c_box) trong dict persons: {pid: p_box}.
    Trả về (pid, iou_max) hoặc (None, 0.0) nếu không có ai.
    """
    best_pid, best_iou = None, 0.0
    for pid, p_box in persons.items():
        iou = compute_iou(p_box, c_box)
        if iou > best_iou:
            best_iou, best_pid = iou, pid
    return best_pid, best_iou

# ======================== FSM CHÍNH ========================

def update_chair_fsm(frame, sid, c_box, persons, chairs_state, identity_mgr):
    """
    Quản lý trạng thái ghế theo 3 state:
      - EMPTY: chưa có chủ; có thể có 'ứng viên' ngồi (debounce) nhưng CHƯA phải chủ.
      - OCCUPIED: CHỦ đang ngồi.
      - AWAY: CHỦ rời; ai khác ngồi là VI PHẠM, không đổi chủ.

    Tham số:
      - frame: khung hình để vẽ overlay.
      - sid: id ghế.
      - c_box: bbox ghế (x1,y1,x2,y2).
      - persons: dict {pid: p_box} các người đang track ở frame hiện tại.
      - chairs_state: dict lưu state của tất cả ghế (sẽ được cập nhật tại đây).
      - identity_mgr: bộ quản lý định danh, cần có:
            .known_names: dict {pid: name}
            .try_reattach_pid(old_pid, persons, c_box, iou_thr, reid_thr) -> pid_mới hoặc None
    """
    now = time.time()

    # Lấy/mặc định trạng thái ghế
    st = chairs_state.get(sid)
    if st is None or "state" not in st:
        # Tạo trạng thái mặc định
        occluded_flag = False
        occ_cover_val = 0.0
        occ_by_val = (-1, -1)
        if st:  # Nếu có dict (do inject occlusion trước) thì lấy giá trị đó
            occluded_flag = st.get("occluded", False)
            occ_cover_val = st.get("occ_cover", 0.0)
            occ_by_val = st.get("occ_by", (-1, -1))
        # Khởi tạo state mặc định
        st = {
            "state": "EMPTY",
            "occupant_pid": None, "occupant_name": None,
            "enter_hits": 0, "leave_hits": 0, "since_ts": 0.0,
            "owner": None, "owner_since": None, "last_seen_owner": None,
            "candidate_pid": None, "candidate_hits": 0, "candidate_since": None,
            "occluded": occluded_flag, "occ_cover": occ_cover_val, "occ_by": occ_by_val,
            "violations": 0
        }

    # Helper tên
    def name_of(pid):
        return identity_mgr.known_names.get(pid, "Unknown")

    # Gọn tay
    is_occluded = bool(st.get("occluded", False))

    # =================== STATE: EMPTY ===================
    if st["state"] == "EMPTY":
        # Reset occupant hiển thị
        st["occupant_pid"] = None
        st["occupant_name"] = None

        # Tìm người có IoU cao nhất với ghế
        cand_pid, cand_iou = best_person_for_chair(persons, c_box)

        # Có ai "dường như ngồi"?
        if cand_pid is not None and cand_iou >= IOU_ON:
            p_box = persons.get(cand_pid)
            if p_box is not None and center_in(p_box, c_box):
                # Debounce ENTER_FRAMES cho cùng một ứng viên
                if st["candidate_pid"] == cand_pid:
                    st["candidate_hits"] = min(st["candidate_hits"] + 1, ENTER_FRAMES)
                else:
                    st["candidate_pid"] = cand_pid
                    st["candidate_hits"] = 1
                    st["candidate_since"] = now

                # Đã đủ ENTER_FRAMES → ghi nhận là đang ngồi
                if st["candidate_hits"] >= ENTER_FRAMES:
                    st["occupant_pid"] = cand_pid
                    st["occupant_name"] = name_of(cand_pid)

                    # Nếu chưa có chủ, và tên != Unknown → xét thời gian ngồi để xác lập chủ
                    if st["owner"] is None and st["occupant_name"] != "Unknown":
                        dwell = now - (st["candidate_since"] or now)
                        if dwell >= OWNERSHIP_SECONDS:
                            # Xác lập CHỦ và chuyển sang OCCUPIED
                            st["owner"] = st["occupant_name"]
                            st["owner_since"] = now
                            st["last_seen_owner"] = now
                            st["state"] = "OCCUPIED"

                            # Reset bộ đếm vào/ra khi chuyển state
                            st["enter_hits"] = 0
                            st["leave_hits"] = 0
                            st["since_ts"] = now
            else:
                # Tâm không nằm trong ghế → bỏ ứng viên
                st["candidate_pid"] = None
                st["candidate_hits"] = 0
                st["candidate_since"] = None
        else:
            # Không có ai ngồi đáng tin
            st["candidate_pid"] = None
            st["candidate_hits"] = 0
            st["candidate_since"] = None

    # =================== STATE: OCCUPIED ===================
    elif st["state"] == "OCCUPIED":
        owner_name = st["owner"]

        # Tìm pid (nếu có) trùng tên owner và còn gần ghế (>= IOU_OFF)
        pid_owner = None
        for pid, pbox in persons.items():
            if name_of(pid) == owner_name and compute_iou(pbox, c_box) >= IOU_OFF:
                pid_owner = pid
                break

        if pid_owner is not None:
            # Chủ vẫn đang ngồi/ở trên ghế
            st["occupant_pid"] = pid_owner
            st["occupant_name"] = owner_name
            st["last_seen_owner"] = now
            st["leave_hits"] = 0
        else:
            #YOLO ko còn tìm thấy chủ ( có thể chủ bị che khuất)
            obox = None
            for k, nm in identity_mgr.known_names.items():
                if nm == owner_name and hasattr(identity_mgr, "track_boxes"):
                    obox = identity_mgr.track_boxes.get(k)
                    break

            if obox is not None and compute_iou(obox, c_box) >= IOU_OFF:
                cover_person = 0.0
                for pid, pbox in persons.items():
                    if name_of(pid) == owner_name:
                        continue
                    cover_person = max(cover_person, compute_iou(obox, pbox))

                cover_chair = compute_iou(obox, c_box)
                if cover_person >= 0.25 or cover_chair >= 0.8:
                    # Chủ có thể vẫn ở đó nhưng bị che -> không tăng leave
                    st["leave_hits"] = max(0, st["leave_hits"] - 1)
                else:
                    st["leave_hits"] = min(st["leave_hits"] + 1, LEAVE_FRAMES)
            else:
                st["leave_hits"] = min(st["leave_hits"] + 1, LEAVE_FRAMES)

            if st["leave_hits"] >= LEAVE_FRAMES:
                st["state"] = "AWAY"
                st["occupant_pid"] = None
                st["occupant_name"] = None
                st["candidate_pid"] = None
                st["candidate_hits"] = 0
                st["candidate_since"] = None
                st["since_ts"] = now


    # =================== STATE: AWAY ===================
    elif st["state"] == "AWAY":
        owner_name = st["owner"]

        # Tìm người đang "ngồi" hiện tại
        cand_pid, cand_iou = best_person_for_chair(persons, c_box)
        if cand_pid is not None and cand_iou >= IOU_ON:
            p_box = persons.get(cand_pid)
            if p_box is not None and center_in(p_box, c_box):
                cand_name = name_of(cand_pid)
                print(cand_name, "HIHIHI")
                if cand_name == owner_name:
                    # Chủ quay lại → chuyển lại OCCUPIED
                    st["occupant_pid"] = cand_pid
                    st["occupant_name"] = cand_name
                    st["state"] = "OCCUPIED"
                    st["since_ts"] = now
                    st["leave_hits"] = 0
                    st["last_seen_owner"] = now
                else:
                    # Người lạ đang ngồi → vi phạm (không đổi chủ)
                    st["occupant_pid"] = cand_pid
                    st["occupant_name"] = cand_name
                    st["violations"] = st.get("violations", 0) + 1
            else:
                st["occupant_pid"] = None
                st["occupant_name"] = None
        else:
            st["occupant_pid"] = None
            st["occupant_name"] = None

        # Tuỳ chọn: auto unlock sau AWAY_TIMEOUT (nếu không muốn, set = inf)
        if (AWAY_TIMEOUT != float("inf")
            and st.get("last_seen_owner") is not None
            and (now - st["last_seen_owner"]) >= AWAY_TIMEOUT):
            # Chỉ mở khoá nếu không có người lạ đang chiếm
            if st["occupant_name"] in (None, owner_name):
                st["owner"] = None
                st["owner_since"] = None
                st["state"] = "EMPTY"
                st["since_ts"] = now

    # =================== VẼ OVERLAY ===================
    # =================== VẼ OVERLAY ===================
    color = (0, 255, 0)  # xanh: bình thường
    label = f"Chair {sid}"
    if st["owner"] is not None:
        label += f" | Owner: {st['owner']}"
    if st["state"] == "OCCUPIED":
        label += f" | Occ: {st['occupant_name']}"
    if st["state"] == "AWAY":
        color = (255,255,0)
    if st["state"] == "AWAY" and st.get("occupant_name"):
        color = (0, 0, 255)  # đỏ: có vi phạm
        label += f" | VI PHAM: {st['occupant_name']}"
    if st.get("occluded", False):
        label += f" | OCC {st.get('occ_cover', 0.0):.2f}"

    # >>> THÊM 4 DÒNG NÀY <<<
    if st["state"] == "AWAY":
        away_elapsed = now - (st.get("since_ts") or now)
        label += f" | Away: {away_elapsed:.1f}s"
        if AWAY_TIMEOUT != float("inf") and st.get("last_seen_owner") is not None:
            remaining = max(0.0, AWAY_TIMEOUT - (now - st["last_seen_owner"]))
            label += f" | Còn: {remaining:.1f}s"

    x1, y1, x2, y2 = c_box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # Ghi lại state
    chairs_state[sid] = st
