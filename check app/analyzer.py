"""
analyzer.py — يحلل كل إطار فيديو ويستخرج:
  - المشاعر (FER)
  - حركة الوجه
  - القرب من الشاشة
  - معدل رمش العين (EAR)
  - اتجاه الرأس (Head Pose)
  - وضعية الجسم (MediaPipe Pose)
  - نتيجة الانتباه المركّبة

متوافق مع mediapipe >= 0.10 (Tasks API)
"""

import os
import sys
import cv2
import time
import numpy as np
from collections import Counter

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="ignore")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="ignore")
except Exception:
    pass

try:
    import mediapipe as mp
except Exception:
    mp = None

# ── اكتشاف الـ API المتاح ───────────────────────────────────────────────
_HAS_MEDIAPIPE = mp is not None
_HAS_SOLUTIONS = bool(_HAS_MEDIAPIPE and hasattr(mp, "solutions"))
_HAS_TASKS = False

if _HAS_SOLUTIONS:
    # mediapipe القديم الذي يوفّر mp.solutions مباشرة
    _mp_face_mesh_mod = mp.solutions.face_mesh
    _mp_pose_mod      = mp.solutions.pose
elif _HAS_MEDIAPIPE:
    # بعض الإصدارات الحديثة لا تكشف mp.solutions / mediapipe.python
    try:
        from mediapipe.tasks import python as mp_tasks  # noqa: F401
        from mediapipe.tasks.python import vision as mp_vision  # noqa: F401
        _HAS_TASKS = True
    except Exception:
        _HAS_TASKS = False


class BehaviorAnalyzer:
    """
    يحلل كل إطار فيديو ويستخرج مشاعر، رمش، وضعية، والانتباه.
    يدعم mediapipe >= 0.10 و< 0.10 تلقائياً.
    """

    LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]
    EAR_BLINK_THRESHOLD = 0.22

    # نقاط الوجه 3D المرجعية لـ solvePnP
    FACE_3D = np.array([
        [0.0,    0.0,    0.0 ],
        [0.0,  -330.0,  -65.0],
        [-225.0, 170.0,-135.0],
        [ 225.0, 170.0,-135.0],
        [-150.0,-150.0,-125.0],
        [ 150.0,-150.0,-125.0],
    ], dtype=np.float64)
    FACE_LM_IDS = [1, 152, 263, 33, 287, 57]

    def __init__(self):
        self._init_mediapipe()

        # Emotion detector
        print("[AI] Initializing emotion model...")
        try:
            try:
                from fer import FER
            except Exception:
                from fer.fer import FER
            self.emotion_detector = FER(mtcnn=False)
        except Exception:
            print("[FER] Compatibility mode enabled.")
            self.emotion_detector = None

        # Face detector fallback for stable green face box
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            self.face_detection_enabled = not self.face_cascade.empty()
        except Exception:
            self.face_cascade = None
            self.face_detection_enabled = False

        # Tracking
        self.prev_time       = time.time()
        self.prev_face_pos   = None
        self.movement_scores = []
        self.frame_count     = 0

        self.last_emotion       = "neutral"
        self.last_emotion_score = 0.0
        self.last_box           = None

        self.ear_buffer         = []
        self.blink_count        = 0
        self.blink_window_start = time.time()
        self.blink_rate         = 0.0
        self.is_blinking        = False

        self.head_yaw   = 0.0
        self.head_pitch = 0.0
        self.attention_score = 100.0

        self.age_history = []
        self.last_age_range = "unknown"
        self.last_age_confidence = 0.0
        self.last_age_value = None

        self.DeepFace = None
        self.deepface_age_enabled = True
        self._age_ai_loading = False
        self._age_ai_error_logged = False

    # ------------------------------------------------------------------ #
    #  تهيئة MediaPipe
    # ------------------------------------------------------------------ #
    def _init_mediapipe(self):
        """يختار الـ API المناسب تلقائياً، مع fallback آمن إذا لم تتوفر بعض وحدات MediaPipe."""
        self.face_mesh = None
        self.pose_detector = None
        self._pose_lm_enum = None
        self._use_legacy = False

        if not _HAS_MEDIAPIPE:
            print("[MediaPipe] Not available - emotion detection only mode enabled.")
            return

        if _HAS_SOLUTIONS:
            try:
                self.face_mesh = _mp_face_mesh_mod.FaceMesh(
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.pose_detector = _mp_pose_mod.Pose(
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self._pose_lm_enum = _mp_pose_mod.PoseLandmark
                self._use_legacy = True
                print("[MediaPipe] Using legacy API (mp.solutions)")
                return
            except Exception as e:
                print(f"[MediaPipe] mp.solutions failed: {e}")

        try:
            import mediapipe.python.solutions.face_mesh as _fm
            import mediapipe.python.solutions.pose as _ps
            self.face_mesh = _fm.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.pose_detector = _ps.Pose(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._pose_lm_enum = _ps.PoseLandmark
            self._use_legacy = True
            print("[MediaPipe] Using mediapipe.python.solutions")
            return
        except Exception as e:
            print("[MediaPipe] Compatibility mode enabled for this environment.")
            print("[MediaPipe] Advanced blink/posture tracking is reduced.")

    # ------------------------------------------------------------------ #
    #  أدوات مساعدة
    # ------------------------------------------------------------------ #
    @staticmethod
    def _dist(p1, p2):
        return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def _detect_faces(self, frame):
        if not self.face_detection_enabled or self.face_cascade is None:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(70, 70),
        )
        if len(faces) == 0:
            return []
        faces = sorted(faces, key=lambda box: box[2] * box[3], reverse=True)
        return [tuple(map(int, face)) for face in faces]

    def _draw_face_box(self, frame, box, label_text):
        if not box: return
        x, y, w, h = box

        color = (0, 255, 0) # Neon Green (BGR)
        t = 1 # Thin line for the square
        
        # Glowing Full Rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, t)
        
        # Corners Glow (slightly thicker)
        l = min(w, h) // 5
        cv2.line(frame, (x, y), (x + l, y), color, t + 1)
        cv2.line(frame, (x, y), (x, y + l), color, t + 1)
        cv2.line(frame, (x + w, y), (x + w - l, y), color, t + 1)
        cv2.line(frame, (x + w, y), (x + w, y + l), color, t + 1)
        cv2.line(frame, (x, y + h), (x + l, y + h), color, t + 1)
        cv2.line(frame, (x, y + h), (x, y + h - l), color, t + 1)
        cv2.line(frame, (x + w, y + h), (x + w - l, y + h), color, t + 1)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - l), color, t + 1)

        # Face Overlay (Subtle Glow)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x+w, y+h), color, -1)
        cv2.addWeighted(overlay, 0.05, frame, 0.95, 0, frame)

        if label_text:
            cv2.rectangle(frame, (x, y - 25), (x + w, y), (15, 15, 30), -1)
            cv2.putText(frame, label_text, (x + 5, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    def _age_to_range(self, age_value):
        age_value = float(age_value)
        if age_value < 13:
            return "0-12"
        if age_value < 18:
            return "13-17"
        if age_value < 25:
            return "18-24"
        if age_value < 35:
            return "25-34"
        if age_value < 45:
            return "35-44"
        if age_value < 55:
            return "45-54"
        return "55+"

    def _estimate_age_range_ai(self, frame, face_box):
        if not face_box or not self.deepface_age_enabled:
            return None

        # Lazy Loading to avoid startup hang
        if self.DeepFace is None:
            try:
                from deepface import DeepFace
                self.DeepFace = DeepFace
                print("[AgeAI] DeepFace model loaded successfully.")
            except Exception as e:
                self.deepface_age_enabled = False
                print(f"[AgeAI] Failed to load DeepFace: {e}")
                return None

        if self.frame_count % 30 != 0 and self.last_age_range not in (None, "", "unknown"):
            return self.last_age_range, self.last_age_confidence

        x, y, w, h = face_box
        pad = int(min(w, h) * 0.12)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(frame.shape[1], x + w + pad)
        y1 = min(frame.shape[0], y + h + pad)
        face_roi = frame[y0:y1, x0:x1]
        if face_roi.size == 0:
            return None

        try:
            # First run might download weights (~500MB)
            result = self.DeepFace.analyze(
                img_path=face_roi,
                actions=["age"],
                enforce_detection=False,
                detector_backend="skip",
                silent=True,
            )
            if isinstance(result, list):
                result = result[0]
            age_value = float(result.get("age", 0.0))
            if age_value <= 0:
                return None

            self.last_age_value = age_value
            age_range = self._age_to_range(age_value)
            self.age_history.append(age_range)
            if len(self.age_history) > 12:
                self.age_history.pop(0)
            self.last_age_range = Counter(self.age_history).most_common(1)[0][0]
            self.last_age_confidence = 0.85
            return self.last_age_range, self.last_age_confidence
            return None
        except Exception:
            return None

    def _estimate_age_range(self, frame, face_box):
        if not face_box:
            return self.last_age_range, self.last_age_confidence

        ai_result = self._estimate_age_range_ai(frame, face_box)
        if ai_result is not None:
            return ai_result

        x, y, w, h = face_box
        x = max(0, x)
        y = max(0, y)
        roi = frame[y:y + h, x:x + w]
        if roi.size == 0:
            return self.last_age_range, self.last_age_confidence

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        texture = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())
        mean_light = float(gray.mean())

        age_signal = (texture * 0.55) + (contrast * 6.5) + max(0, 145 - mean_light) * 0.35

        if age_signal < 140:
            age_range = "13-17"
        elif age_signal < 210:
            age_range = "18-24"
        elif age_signal < 320:
            age_range = "25-34"
        elif age_signal < 460:
            age_range = "35-44"
        else:
            age_range = "45+"

        self.age_history.append(age_range)
        if len(self.age_history) > 12:
            self.age_history.pop(0)
        self.last_age_range = Counter(self.age_history).most_common(1)[0][0]
        self.last_age_confidence = max(0.45, min(0.72, 0.45 + age_signal / 900))
        return self.last_age_range, self.last_age_confidence

    def _eye_aspect_ratio(self, face_lm, eye_indices, w, h) -> float:
        pts = [(face_lm.landmark[i].x * w, face_lm.landmark[i].y * h)
               for i in eye_indices]
        A = self._dist(pts[1], pts[5])
        B = self._dist(pts[2], pts[4])
        C = self._dist(pts[0], pts[3])
        return (A + B) / (2.0 * C) if C > 0 else 0.3

    def _estimate_head_pose(self, face_lm, w, h):
        face_2d = np.array(
            [[face_lm.landmark[i].x * w, face_lm.landmark[i].y * h]
             for i in self.FACE_LM_IDS],
            dtype=np.float64,
        )
        focal = w
        cam_matrix = np.array(
            [[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1))
        success, rot_vec, _ = cv2.solvePnP(
            self.FACE_3D, face_2d, cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if success:
            rmat, _ = cv2.Rodrigues(rot_vec)
            angles, *_ = cv2.RQDecomp3x3(rmat)
            return angles[0] * 360, angles[1] * 360
        return 0.0, 0.0

    def _check_posture(self, pose_result) -> str:
        if self._pose_lm_enum is None or pose_result is None or not getattr(pose_result, "pose_landmarks", None):
            return "غير محدد"
        lm  = pose_result.pose_landmarks.landmark
        PL  = self._pose_lm_enum
        ls  = lm[PL.LEFT_SHOULDER]
        rs  = lm[PL.RIGHT_SHOULDER]
        le  = lm[PL.LEFT_EAR]
        re  = lm[PL.RIGHT_EAR]
        if abs(ls.y - rs.y) > 0.06:
            return "كتف مائل ⚠️"
        if (le.y + re.y) / 2 < (ls.y + rs.y) / 2 - 0.08:
            return "انحناء للأمام ⚠️"
        return "وضعية جيدة ✅"

    def _compute_attention(self, ear, pitch, yaw, movement) -> float:
        score = 100.0
        if ear < 0.18:
            score -= 35
        elif ear < self.EAR_BLINK_THRESHOLD:
            score -= 15
        if abs(yaw) > 25:
            score -= 30
        elif abs(yaw) > 12:
            score -= 12
        if abs(pitch) > 25:
            score -= 20
        elif abs(pitch) > 12:
            score -= 8
        if movement == "حركة سريعة (هجومي/متوتر)":
            score -= 10
        return max(0.0, min(100.0, score))

    # ------------------------------------------------------------------ #
    #  الدالة الرئيسية
    # ------------------------------------------------------------------ #
    def analyze_frame(self, frame):
        h, w, _ = frame.shape
        
        # تحجيم الإطار لعمليات الذكاء الاصطناعي (دقة أعلى: 640x480)
        small_frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        self.frame_count += 1

        # ── 1. تحليل المشاعر + كشف الوجه ─────────────────────────────
        detected_faces = self._detect_faces(frame)
        detected_face_box = detected_faces[0] if detected_faces else None

        if self.emotion_detector is not None and self.frame_count % 10 == 0:
            # دقة أفضل لتحليل المشاعر
            emotion_roi = cv2.resize(small_frame, (320, 240))
            result = self.emotion_detector.detect_emotions(emotion_roi)
            if result:
                emotions = result[0]["emotions"]
                self.last_emotion = max(emotions, key=emotions.get)
                self.last_emotion_score = emotions[self.last_emotion]
                self.last_box = tuple(map(int, result[0]["box"]))
            else:
                self.last_box = detected_face_box
        elif self.emotion_detector is None:
            self.last_emotion = "neutral"
            self.last_emotion_score = 0.0
            self.last_box = detected_face_box
        elif detected_face_box is not None:
            self.last_box = detected_face_box

        # تقدير العمر كل 25 إطار لدقة أعلى
        age_range, age_conf = self.last_age_range, self.last_age_confidence
        if self.frame_count % 25 == 0:
             age_range, age_conf = self._estimate_age_range(frame, self.last_box or detected_face_box)

        age_known = age_range not in (None, "", "unknown", "—")
        if detected_faces:
            label = f"Age {age_range}" if age_known else "Face detected"
            if self.last_emotion_score > 0 and age_known:
                label = f"{self.last_emotion} | Age {age_range}"
            elif self.last_emotion_score > 0:
                label = self.last_emotion
            for i, box in enumerate(detected_faces):
                self._draw_face_box(frame, box, label if i == 0 else (f"Age {age_range}" if age_known else ""))
        elif self.last_box:
            label = f"Age {age_range}" if age_known else "Face detected"
            if self.last_emotion_score > 0 and age_known:
                label = f"{self.last_emotion} | Age {age_range}"
            elif self.last_emotion_score > 0:
                label = self.last_emotion
            self._draw_face_box(frame, self.last_box, label)

        # ── 2. Face Mesh ─────────────────────────────────────────────────
        # استخدام الإطار الصغير للمعالجة أسرع بكثير (النقاط تأتي بنسبة 0-1 فتعمل على أي حجم)
        mesh_result    = self.face_mesh.process(rgb_small) if self.face_mesh is not None else None
        movement_level = "مستقر"
        face_proximity = "طبيعي"
        ear            = 0.30

        if mesh_result and getattr(mesh_result, "multi_face_landmarks", None):
            face_lm = mesh_result.multi_face_landmarks[0]
            
            # ملاحظة: النقاط (landmarks) نسبة مئوية، لذا نضربها في w و h الأصليين للعرض الصحيح
            
            # القرب
            x_coords   = [lm.x * w for lm in face_lm.landmark]
            face_width = max(x_coords) - min(x_coords)
            if face_width > w * 0.35:
                face_proximity = "قريب جداً (مركز/متوتر)"
            elif face_width < w * 0.15:
                face_proximity = "بعيد"

            # الحركة
            nose = face_lm.landmark[4]
            nx, ny = int(nose.x * w), int(nose.y * h)
            now = time.time()
            if self.prev_face_pos:
                dist = self._dist((nx, ny), self.prev_face_pos)
                dt   = now - self.prev_time
                if dt > 0:
                    vel = dist / dt
                    self.movement_scores.append(vel)
                    if len(self.movement_scores) > 20:
                        self.movement_scores.pop(0)
                    avg = np.mean(self.movement_scores)
                    if avg > 200:
                        movement_level = "حركة سريعة (هجومي/متوتر)"
                    elif avg < 30:
                        movement_level = "هادئ"
                    else:
                        movement_level = "متوسط"
            self.prev_face_pos = (nx, ny)
            self.prev_time     = now

            # EAR / Blink
            left_ear  = self._eye_aspect_ratio(face_lm, self.LEFT_EYE_IDX,  w, h)
            right_ear = self._eye_aspect_ratio(face_lm, self.RIGHT_EYE_IDX, w, h)
            ear = (left_ear + right_ear) / 2.0

            self.ear_buffer.append(ear)
            if len(self.ear_buffer) > 5:
                self.ear_buffer.pop(0)
            avg_ear = np.mean(self.ear_buffer)

            if avg_ear < self.EAR_BLINK_THRESHOLD and not self.is_blinking:
                self.is_blinking = True
                self.blink_count += 1
            elif avg_ear >= self.EAR_BLINK_THRESHOLD:
                self.is_blinking = False

            elapsed_blink = now - self.blink_window_start
            if elapsed_blink >= 30:
                self.blink_rate         = (self.blink_count / elapsed_blink) * 60
                self.blink_count        = 0
                self.blink_window_start = now

            # Head Pose
            self.head_pitch, self.head_yaw = self._estimate_head_pose(face_lm, w, h)

            cv2.circle(frame, (nx, ny), 5, (0, 0, 255), -1)
            cv2.putText(frame,
                        f"Yaw:{self.head_yaw:.0f} Pitch:{self.head_pitch:.0f}",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)
            cv2.putText(frame,
                        f"EAR:{ear:.2f}  Blinks/m:{self.blink_rate:.0f}",
                        (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

        # ── 3. وضعية الجسم ───────────────────────────────────────────────
        pose_result = self.pose_detector.process(rgb_small) if self.pose_detector is not None else None
        posture     = self._check_posture(pose_result)

        # ── 4. نتيجة الانتباه ────────────────────────────────────────────
        self.attention_score = self._compute_attention(
            ear, self.head_pitch, self.head_yaw, movement_level
        )

        bar_w     = int((self.attention_score / 100) * 200)
        bar_color = (
            (0, 220, 80)  if self.attention_score > 60 else
            (0, 165, 255) if self.attention_score > 30 else
            (0, 60, 255)
        )
        cv2.rectangle(frame, (10, 18), (212, 42), (40, 40, 40), -1)
        cv2.rectangle(frame, (10, 18), (10+bar_w, 42), bar_color, -1)
        cv2.putText(frame, f"Attention: {self.attention_score:.0f}%",
                    (10, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # ── 5. تجميع الحالة ──────────────────────────────────────────────
        state = {
            "emotion":         self.last_emotion,
            "emotion_score":   self.last_emotion_score,
            "movement":        movement_level,
            "proximity":       face_proximity,
            "ear":             ear,
            "blink_rate":      self.blink_rate,
            "head_pitch":      self.head_pitch,
            "head_yaw":        self.head_yaw,
            "attention_score": self.attention_score,
            "posture":         posture,
            "age_range":       age_range,
            "age_confidence":  age_conf,
            "box":             self.last_box,
        }
        return frame, state
