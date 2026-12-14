import csv
import time
from collections import Counter


class SessionLogger:
    """
    يسجل بيانات كل إطار أثناء الجلسة ويوفر ملخصاً وتصديراً.
    """

    def __init__(self):
        self.log = []
        self.start_time = time.time()

    def reset(self):
        """إعادة تعيين الجلسة لبدء تسجيل جديد."""
        self.log = []
        self.start_time = time.time()

    def record(self, state: dict):
        """تسجيل state واحد مع الطابع الزمني."""
        entry = {
            "timestamp": round(time.time() - self.start_time, 2),
            "emotion": state.get("emotion", "neutral"),
            "emotion_score": round(state.get("emotion_score", 0.0), 3),
            "movement": state.get("movement", "مستقر"),
            "proximity": state.get("proximity", "طبيعي"),
            "attention_score": round(state.get("attention_score", 100.0), 1),
            "blink_rate": round(state.get("blink_rate", 0.0), 1),
            "head_yaw": round(state.get("head_yaw", 0.0), 1),
            "head_pitch": round(state.get("head_pitch", 0.0), 1),
            "posture": state.get("posture", "غير محدد"),
            "age_range": state.get("age_range", "unknown"),
        }
        self.log.append(entry)

    # ------------------------------------------------------------------ #
    #  إحصائيات
    # ------------------------------------------------------------------ #

    def get_duration(self) -> float:
        """مدة الجلسة بالثواني."""
        return time.time() - self.start_time

    def get_emotion_counts(self) -> Counter:
        """عدد مرات ظهور كل مشاعر خلال الجلسة."""
        emotions = [e["emotion"] for e in self.log]
        return Counter(emotions)

    def get_dominant_emotion(self) -> str:
        """أكثر مشاعر تكراراً خلال الجلسة."""
        counts = self.get_emotion_counts()
        return counts.most_common(1)[0][0] if counts else "neutral"

    def get_avg_attention(self) -> float:
        """متوسط نتيجة الانتباه خلال الجلسة."""
        scores = [e["attention_score"] for e in self.log]
        return sum(scores) / len(scores) if scores else 100.0

    def get_avg_blink_rate(self) -> float:
        """متوسط معدل الرمش خلال الجلسة."""
        rates = [e["blink_rate"] for e in self.log if e["blink_rate"] > 0]
        return sum(rates) / len(rates) if rates else 0.0

    def get_age_counts(self) -> Counter:
        """عدد مرات ظهور كل فئة عمرية تقريبية."""
        ages = [e["age_range"] for e in self.log if e.get("age_range") not in (None, "", "—", "unknown")]
        return Counter(ages)

    def get_dominant_age_range(self) -> str:
        """أكثر فئة عمرية تقريبية ظهرت أثناء الجلسة."""
        counts = self.get_age_counts()
        return counts.most_common(1)[0][0] if counts else "—"

    def get_summary(self) -> dict:
        """
        يُرجع ملخصاً شاملاً للجلسة.
        """
        duration = self.get_duration()
        minutes = int(duration // 60)
        seconds = int(duration % 60)
        hours = int(duration // 3600)

        return {
            "duration": f"{hours:02d}:{minutes % 60:02d}:{seconds:02d}",
            "duration_seconds": duration,
            "emotion_counts": dict(self.get_emotion_counts()),
            "dominant_emotion": self.get_dominant_emotion(),
            "dominant_age_range": self.get_dominant_age_range(),
            "avg_attention": self.get_avg_attention(),
            "avg_blink_rate": self.get_avg_blink_rate(),
            "total_frames": len(self.log),
        }

    # ------------------------------------------------------------------ #
    #  تصدير
    # ------------------------------------------------------------------ #

    def export_csv(self, filepath: str) -> bool:
        """
        تصدير سجل الجلسة كاملاً إلى ملف CSV.
        يُرجع True عند النجاح و False عند الفشل.
        """
        if not self.log:
            return False

        fieldnames = list(self.log[0].keys())
        try:
            with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.log)
            return True
        except Exception as e:
            print(f"[SessionLogger] Export failed: {e}")
            return False
