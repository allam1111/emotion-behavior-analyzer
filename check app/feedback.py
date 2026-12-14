import pyttsx3
import threading
import time
import random


class FeedbackSystem:
    """
    يُولّد نصائح نصية وصوتية بناءً على state المُحلَّلة.
    """

    # -------------------------------------------------------- #
    #  قاعدة الرسائل المتنوعة
    # -------------------------------------------------------- #
    _MSGS = {
        "angry": [
            "أنت تبدو غاضباً. خذ نَفَساً عميقاً وأعد التركيز.",
            "الغضب لا يساعدك. هدّئ أعصابك وعد للعبة بذهن صافٍ.",
            "تبدو منزعجاً. توقف لثوانٍ واستعد هدوءك.",
        ],
        "disgust": [
            "تبدو مستاءً من شيء ما. حاول تجاهله والتركيز على هدفك.",
            "لا تدع الأمور تُزعجك. ركّز على ما يمكنك التحكم فيه.",
        ],
        "fear": [
            "يبدو أنك متوتر أو قلق. تنفس بعمق وثق بنفسك.",
            "الخوف طبيعي، لكن لا تدعه يوقفك. واصل بثقة!",
        ],
        "sad": [
            "تبدو محبطاً. لا تستسلم — يمكنك الفوز!",
            "الإحباط جزء من اللعبة. تعلم منه وواصل.",
            "أنت أفضل مما تعتقد. ركّز وحاول مجدداً!",
        ],
        "happy": [
            "أنت في حالة رائعة! استمر في هذا الأداء.",
            "مزاجك ممتاز — الوقت المثالي للفوز!",
            "طاقتك إيجابية جداً، وجّهها نحو التركيز والدقة.",
        ],
        "surprise": [
            "يبدو أنك تفاجأت! حافظ على هدوئك وواصل.",
            "مفاجأة؟ تكيّف سريعاً واستمر!",
        ],
        "neutral_focused": [
            "أنت قريب جداً من الشاشة. أبعد كرسيك قليلاً وأرح عينيك.",
            "تركيز شديد جيد، لكن تذكر أن تريح ظهرك وعينيك.",
        ],
        "neutral_ok": [
            "حالتك مستقرة — استمتع بوقتك!",
            "كل شيء على ما يرام. واصل بثبات.",
        ],
        "fast_movement": [
            "حركتك سريعة جداً — تأكد من الدقة مع السرعة!",
            "نمطك هجومي. جيد، لكن لا تفقد التحكم.",
        ],
        "low_attention": [
            "⚠️ انتباهك منخفض! ركّز واعد نظرك للشاشة.",
            "⚠️ يبدو أنك مشتت. أغلق المشتِّتات وركّز معي.",
        ],
        "medium_attention": [
            "انتباهك متوسط. حاول التركيز أكثر.",
        ],
        "fatigue_blink_high": [
            "معدل رمشك مرتفع — ربما أنت متعب. خذ استراحة قصيرة.",
            "عيناك تعيبتان! استرح 5 دقائق قبل المتابعة.",
        ],
        "fatigue_blink_low": [
            "أنت تحدق بشدة! لا تنسَ الرمش بشكل طبيعي لحماية عينيك.",
        ],
        "head_turned": [
            "نظرت بعيداً عن الشاشة! أعد تركيزك.",
        ],
        "posture_bad": [
            "صحّح جلستك لتجنب آلام الظهر والرقبة.",
        ],
        "default_ok": [
            "كل شيء يسير بشكل جيد. استمتع!",
        ],
    }

    def __init__(self):
        self.is_speaking = False
        self.last_advice_time = 0.0
        self.advice_cooldown = 15  # ثانية بين كل نصيحة صوتية

    # -------------------------------------------------------- #
    #  الصوت
    # -------------------------------------------------------- #

    def _speak(self, text: str):
        self.is_speaking = True
        try:
            engine = pyttsx3.init()
            voices = engine.getProperty("voices")
            for v in voices:
                if "ar" in v.languages or "arabic" in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break
            engine.setProperty("rate", 170)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"[Speech] Error: {e}")
        finally:
            self.is_speaking = False

    def speak_async(self, text: str):
        if not self.is_speaking:
            t = threading.Thread(target=self._speak, args=(text,), daemon=True)
            t.start()

    # -------------------------------------------------------- #
    #  توليد الردود
    # -------------------------------------------------------- #

    @staticmethod
    def _pick(key: str, msgs: dict) -> str:
        return random.choice(msgs.get(key, msgs["default_ok"]))

    def generate_feedback(self, state: dict):
        """
        يُرجع (advice_text, play_style).
        """
        emotion    = state.get("emotion", "neutral")
        movement   = state.get("movement", "مستقر")
        proximity  = state.get("proximity", "طبيعي")
        attention  = state.get("attention_score", 100.0)
        blink_rate = state.get("blink_rate", 0.0)
        head_yaw   = state.get("head_yaw", 0.0)
        posture    = state.get("posture", "غير محدد")

        advice_lines = []
        speech_text  = ""
        play_style   = "متوازن"

        # ── المشاعر ────────────────────────────────────────────
        if emotion in ("angry", "disgust"):
            advice_lines.append(self._pick(emotion, self._MSGS))
            speech_text = "اهدأ قليلاً وركز"
            play_style  = "متوتر / عشوائي"

        elif emotion == "fear":
            advice_lines.append(self._pick("fear", self._MSGS))
            speech_text = "ثق بنفسك وركّز"
            play_style  = "دفاعي / قلق"

        elif emotion == "sad":
            advice_lines.append(self._pick("sad", self._MSGS))
            speech_text = "لا تستسلم وتابع التركيز"
            play_style  = "دفاعي / محبط"

        elif emotion == "happy":
            advice_lines.append(self._pick("happy", self._MSGS))
            speech_text = "أداء ممتاز — استمر!"
            play_style  = "واثق ومستقر"

        elif emotion == "surprise":
            advice_lines.append(self._pick("surprise", self._MSGS))
            play_style  = "تفاعلي"

        elif emotion == "neutral":
            if proximity == "قريب جداً (مركز/متوتر)":
                advice_lines.append(self._pick("neutral_focused", self._MSGS))
                speech_text = "أرح عينيك وابتعد قليلاً عن الشاشة"
                play_style  = "استراتيجي / مركّز"
            else:
                advice_lines.append(self._pick("neutral_ok", self._MSGS))
                play_style  = "طبيعي"

        # ── الحركة السريعة ─────────────────────────────────────
        if movement == "حركة سريعة (هجومي/متوتر)":
            advice_lines.append(self._pick("fast_movement", self._MSGS))
            play_style = "هجومي سريع"
            if not speech_text:
                speech_text = "حافظ على دقتك مع سرعة حركتك"

        # ── الانتباه ───────────────────────────────────────────
        if attention < 40:
            advice_lines.append(
                f"⚠️ انتباهك منخفض ({attention:.0f}%). "
                + self._pick("low_attention", self._MSGS)
            )
            if not speech_text:
                speech_text = "انتبه أكثر وركّز على الشاشة"
        elif attention < 65:
            advice_lines.append(
                f"انتباهك {attention:.0f}%. " + self._pick("medium_attention", self._MSGS)
            )

        # ── التعب (رمش عالٍ) ───────────────────────────────────
        if blink_rate > 25:
            advice_lines.append(self._pick("fatigue_blink_high", self._MSGS))
            if not speech_text:
                speech_text = "خذ استراحة قصيرة — عيناك تعبتا"
        elif 0 < blink_rate < 5:
            advice_lines.append(self._pick("fatigue_blink_low", self._MSGS))

        # ── تحوّل الرأس ────────────────────────────────────────
        if abs(head_yaw) > 22:
            advice_lines.append(self._pick("head_turned", self._MSGS))

        # ── وضعية الجسم ────────────────────────────────────────
        if "⚠️" in posture:
            advice_lines.append(f"وضعيتك: {posture} — " + self._pick("posture_bad", self._MSGS))

        # ── الرسالة النهائية ───────────────────────────────────
        if not advice_lines:
            advice_lines.append(self._pick("default_ok", self._MSGS))

        advice = "\n\n".join(advice_lines)

        # ── الصوت ──────────────────────────────────────────────
        now = time.time()
        if speech_text and (now - self.last_advice_time) > self.advice_cooldown:
            self.speak_async(speech_text)
            self.last_advice_time = now

        return advice, play_style
