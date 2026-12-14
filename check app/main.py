"""
منصة الذكاء الاصطناعي لتحليل المشاعر والتصرفات
================================================
  main.py  —  واجهة احترافية بـ Tkinter + Matplotlib
"""

import tkinter as tk
from tkinter import messagebox, filedialog, ttk
from PIL import Image, ImageTk, ImageDraw, ImageFilter
import cv2
import threading
import queue
import time
import math
import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from analyzer import BehaviorAnalyzer
from feedback import FeedbackSystem
from session_logger import SessionLogger
import arabic_reshaper
from bidi.algorithm import get_display

def fix_ar(text):
    """يصلح تشابك الحروف العربية واتجاهها للرسم البياني."""
    try:
        if not text: return ""
        reshaped = arabic_reshaper.reshape(text)
        return get_display(reshaped)
    except:
        return text

# ══════════════════════════════════════════════════════════════════════ #

# ══════════════════════════════════════════════════════════════════════ #
#  نظام الألوان الاحترافي
# ══════════════════════════════════════════════════════════════════════ #
C = {
    "bg":        "#050510",     # أغمق لمظهر سينمائي
    "bg2":       "#080816",
    "panel":     "#0e0e1e",
    "card":      "#121226",
    "card2":     "#0b0b14",
    "glass":     "#0f0f1f",
    "border":    "#1a1a35",
    "border2":   "#2a2a4a",
    "accent":    "#00f3ff",     # Cyan Neon
    "accent2":   "#00d4ff",
    "green":     "#00ff88",     # Toxic Green
    "green2":    "#00cc6a",
    "green3":    "#00ffa2",
    "yellow":    "#ffd60a",
    "yellow2":   "#ffaa00",
    "blue":      "#0066ff",
    "blue2":     "#00a2ff",
    "blue3":     "#0066ff",
    "purple":    "#7000ff",     # Electric Purple
    "purple2":   "#5500cc",
    "cyan":      "#00f3ff",
    "text":      "#ffffff",
    "text2":     "#b0b0d0",
    "sub":       "#505080",
    "sub2":      "#32325a",
    "video":     "#000000",
    "header":    "#030308",
}

EMOTION_COLORS = {
    "happy":    "#00d68f",
    "angry":    "#e94560",
    "sad":      "#4dabf7",
    "surprise": "#ffd60a",
    "fear":     "#cc5de8",
    "disgust":  "#ff922b",
    "neutral":  "#74c0fc",
}

EMOTION_ICONS = {
    "happy":    "😊",
    "angry":    "😠",
    "sad":      "😢",
    "surprise": "😲",
    "fear":     "😨",
    "disgust":  "🤢",
    "neutral":  "😐",
}

EMOTION_VAL = {
    "happy": 6, "surprise": 5, "neutral": 4,
    "fear": 3,  "disgust": 2, "sad": 1, "angry": 0,
}

EMOTION_AR = {
    "happy":    "سعيد",
    "angry":    "غاضب",
    "sad":      "حزين",
    "surprise": "متفاجئ",
    "fear":     "متوتر",
    "disgust":  "مشمئز",
    "neutral":  "هادئ",
}


def hex_to_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def make_gradient_image(w, h, color1, color2, vertical=True):
    img = Image.new("RGB", (w, h))
    r1, g1, b1 = hex_to_rgb(color1)
    r2, g2, b2 = hex_to_rgb(color2)
    for i in range(h if vertical else w):
        ratio = i / max(h if vertical else w, 1)
        r = int(r1 + (r2 - r1) * ratio)
        g = int(g1 + (g2 - g1) * ratio)
        b = int(b1 + (b2 - b1) * ratio)
        if vertical:
            img.paste((r, g, b), (0, i, w, i+1))
        else:
            img.paste((r, g, b), (i, 0, i+1, h))
    return img


# ══════════════════════════════════════════════════════════════════════ #
#  مكوّن: قياس دائري (Circular Gauge)
# ══════════════════════════════════════════════════════════════════════ #
class CircularGauge(tk.Canvas):
    def __init__(self, parent, size=90, track_color="#1a1a35",
                 fill_color="#00d68f", bg="#111122", **kw):
        super().__init__(parent, width=size, height=size,
                         bg=bg, highlightthickness=0, **kw)
        self.size        = size
        self.track_color = track_color
        self.fill_color  = fill_color
        self._value      = 0
        self._target     = 0
        self._draw(0)

    def _draw(self, pct):
        self.delete("all")
        s   = self.size
        pad = s * 0.12
        x0, y0 = pad, pad
        x1, y1 = s - pad, s - pad
        
        # Glow effect shadow
        self.create_arc(x0+2, y0+2, x1-2, y1-2, start=0, extent=359.9,
                        style="arc", outline="#0a0a20",
                        width=max(6, s//14))
        
        # track
        self.create_arc(x0, y0, x1, y1, start=0, extent=359.9,
                        style="arc", outline=C["border"],
                        width=max(6, s//14))
        # fill with glow
        extent = 360 * (pct / 100)
        if extent > 0:
            color = self.fill_color
            self.create_arc(x0, y0, x1, y1, start=90, extent=-extent,
                            style="arc", outline=color,
                            width=max(7, s//12))
        # value text
        cx, cy = s / 2, s / 2
        font_size = int(max(11, s // 6.5))
        self.create_text(cx, cy - 6, text=f"{pct:.0f}",
                         font=("Helvetica", font_size, "bold"),
                         fill=self.fill_color)
        self.create_text(cx, cy + font_size - 1, text="%",
                         font=("Helvetica", int(max(7, s//13))),
                         fill=self.fill_color)

    def set_value(self, v):
        self._target = max(0, min(100, v))
        self._animate()

    def _animate(self):
        diff = self._target - self._value
        if abs(diff) < 0.5:
            self._value = self._target
            self._draw(self._value)
            return
        self._value += diff * 0.25
        self._draw(self._value)
        self.after(30, self._animate)


# ══════════════════════════════════════════════════════════════════════ #
#  مكوّن: بطاقة عداد رقمي
# ══════════════════════════════════════════════════════════════════════ #
class StatCard(tk.Frame):
    def __init__(self, parent, icon, label, color="#4dabf7",
                 bg="#141428", **kw):
        super().__init__(parent, bg=bg, **kw)
        self.bg    = bg
        self.color = color
        self.note_var = tk.StringVar(value="READY")
        self.meta_var = tk.StringVar(value="Awaiting Data...")

        # Accent side glow
        left_accent = tk.Frame(self, bg=color, width=3)
        left_accent.pack(side=tk.LEFT, fill=tk.Y)

        inner = tk.Frame(self, bg=bg)
        inner.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        header = tk.Frame(inner, bg=bg)
        header.pack(fill=tk.X)

        tk.Label(header, text=f"{icon}  {label}",
                 font=("Helvetica", 8, "bold"), bg=bg, fg=C["sub"],
                 anchor="w").pack(side=tk.LEFT)

        self.note_lbl = tk.Label(header, textvariable=self.note_var,
                                 font=("Helvetica", 7, "bold"),
                                 bg=bg, fg=C["sub2"])
        self.note_lbl.pack(side=tk.RIGHT)

        self.val_var = tk.StringVar(value="—")
        self.val_lbl = tk.Label(inner, textvariable=self.val_var,
                                font=("Helvetica", 28, "bold"),
                                bg=bg, fg=color, anchor="w")
        self.val_lbl.pack(fill=tk.X, pady=(5, 0))

        self.meter = tk.Canvas(inner, height=4, bg="#0a0a1a",
                               highlightthickness=0)
        self.meter.pack(fill=tk.X, pady=(8, 4))

        self.meta_lbl = tk.Label(inner, textvariable=self.meta_var,
                                 font=("Helvetica", 7),
                                 bg=bg, fg=C["sub"], anchor="w",
                                 justify=tk.LEFT)
        self.meta_lbl.pack(fill=tk.X)

        self.after(80, lambda: self._draw_meter(0, color))

    def _draw_meter(self, pct, color=None):
        self.meter.delete("all")
        w = max(self.meter.winfo_width(), 1)
        self.meter.create_rectangle(0, 0, w, 6, fill=C["border"], outline="")
        fill_w = int(max(0, min(100, pct)) / 100 * w)
        if fill_w > 0:
            self.meter.create_rectangle(0, 0, fill_w, 6,
                                        fill=color or self.color, outline="")

    def set_value(self, v, color=None, note=None, pct=None, meta=None):
        self.val_var.set(v)
        active_color = color or self.color
        self.val_lbl.config(fg=active_color)
        if note is not None:
            self.note_var.set(note)
            self.note_lbl.config(
                fg=active_color if note not in ("جاهز", "—") else C["sub2"]
            )
        if meta is not None:
            self.meta_var.set(meta)
        self._draw_meter(0 if pct is None else pct, active_color)


# ══════════════════════════════════════════════════════════════════════ #
#  التطبيق الرئيسي
# ══════════════════════════════════════════════════════════════════════ #
class App:

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("🧠 AI Behavior Analyzer — منصة تحليل المشاعر")
        self.root.geometry("1650x1000")
        self.root.configure(bg=C["bg"])
        self.root.resizable(True, True)
        self.root.minsize(1100, 680)

        # ── الأنظمة ───────────────────────────────────────────
        self.analyzer       = None
        self.feedback_sys   = FeedbackSystem()
        self.session_logger = SessionLogger()
        self.cap            = None
        self.running        = False
        self.session_start  = 0.0
        self._is_processing = False # لمنع تراكم العمليات وتهنيج الصورة

        # بيانات الرسم البياني
        self.t_history   = []
        self.em_history  = []
        self.att_history = []

        self._pulse_tick = 0
        self._video_target_size = (960, 540)
        
        # Multi-threading queues
        self.frame_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue(maxsize=1)
        self.last_ai_state = None

        self._build_ui()
        self._start_pulse()

    # ================================================================ #
    #  بناء الواجهة
    # ================================================================ #
    def _build_ui(self):
        self._build_header()
        mid = tk.Frame(self.root, bg=C["bg"])
        mid.pack(fill=tk.BOTH, expand=True, padx=10, pady=(8, 0))
        self._build_camera_panel(mid)
        self._build_right_panel(mid)
        self._build_bottom_bar()

    # ─── الهيدر الاحترافي ──────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self.root, bg=C["header"], height=64)
        hdr.pack(fill=tk.X)
        hdr.pack_propagate(False)

        # خط علوي ملوّن (gradient simulation)
        stripe = tk.Frame(hdr, bg=C["accent"], height=3)
        stripe.place(x=0, y=0, relwidth=1)

        # أيقونة + عنوان
        left_grp = tk.Frame(hdr, bg=C["header"])
        left_grp.pack(side=tk.LEFT, padx=18, pady=8)

        brain_lbl = tk.Label(left_grp, text="🧠",
                             font=("Helvetica", 22),
                             bg=C["header"], fg=C["accent"])
        brain_lbl.pack(side=tk.LEFT)

        title_frame = tk.Frame(left_grp, bg=C["header"])
        title_frame.pack(side=tk.LEFT, padx=(8, 0))

        tk.Label(title_frame,
                 text="لوحة الذكاء السلوكي الاحترافية",
                 font=("Helvetica", 13, "bold"),
                 bg=C["header"], fg=C["text"]).pack(anchor=tk.W)
        tk.Label(title_frame,
                 text="Enterprise Behavior Intelligence  •  Executive Live Dashboard",
                 font=("Helvetica", 8),
                 bg=C["header"], fg=C["sub"]).pack(anchor=tk.W)

        # مؤشر الحالة
        right_grp = tk.Frame(hdr, bg=C["header"])
        right_grp.pack(side=tk.RIGHT, padx=18, pady=7)

        self.header_badge = tk.Label(
            right_grp, text="Enterprise Edition",
            font=("Helvetica", 8, "bold"),
            bg=C["glass"], fg=C["cyan"], padx=10, pady=4
        )
        self.header_badge.pack(anchor=tk.E, pady=(0, 4))

        self.timer_lbl = tk.Label(right_grp,
                                  text="⏱  00:00:00",
                                  font=("Courier", 14, "bold"),
                                  bg=C["header"], fg=C["yellow"])
        self.timer_lbl.pack(anchor=tk.E)

        self.status_dot = tk.Label(right_grp, text="● غير مفعّل",
                                   font=("Helvetica", 9),
                                   bg=C["header"], fg=C["accent"])
        self.status_dot.pack(anchor=tk.E)

    # ─── لوحة الكاميرا ─────────────────────────────────────────────────
    def _build_camera_panel(self, parent):
        frame = tk.Frame(parent, bg=C["panel"],
                         highlightbackground=C["border2"],
                         highlightthickness=1)
        frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        frame.pack_propagate(False)

        cam_hdr = tk.Frame(frame, bg=C["card2"], height=52)
        cam_hdr.pack(fill=tk.X)
        cam_hdr.pack_propagate(False)

        left = tk.Frame(cam_hdr, bg=C["card2"])
        left.pack(side=tk.LEFT, padx=12, pady=6)
        tk.Label(left, text="📷  البث الاحترافي المباشر",
                 font=("Helvetica", 11, "bold"),
                 bg=C["card2"], fg=C["text"]).pack(anchor=tk.W)
        tk.Label(left, text="ثبات أعلى • تحليل لحظي • جودة عرض أفضل",
                 font=("Helvetica", 8),
                 bg=C["card2"], fg=C["sub"]).pack(anchor=tk.W)

        right = tk.Frame(cam_hdr, bg=C["card2"])
        right.pack(side=tk.RIGHT, padx=12, pady=8)

        self.view_badge = tk.Label(right, text="Studio View",
                                   font=("Helvetica", 8, "bold"),
                                   bg=C["glass"], fg=C["cyan"],
                                   padx=10, pady=4)
        self.view_badge.pack(side=tk.LEFT, padx=(0, 6))

        self.cam_status = tk.Label(right, text="⭕ offline",
                                   font=("Helvetica", 8, "bold"),
                                   bg=C["glass"], fg=C["sub"],
                                   padx=10, pady=4)
        self.cam_status.pack(side=tk.LEFT)

        body = tk.Frame(frame, bg=C["panel"])
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.video_shell = tk.Frame(body, bg="#05050e",
                                    highlightbackground=C["border2"],
                                    highlightthickness=1)
        self.video_shell.pack(fill=tk.BOTH, expand=True)
        self.video_shell.pack_propagate(False)

        self.vid_lbl = tk.Label(self.video_shell, bg=C["video"],
                                text="", cursor="none", bd=0)
        self.vid_lbl.pack(fill=tk.BOTH, expand=True)

        footer = tk.Frame(body, bg=C["panel"])
        footer.pack(fill=tk.X, pady=(8, 0))

        self.feed_mode_lbl = tk.Label(footer, text="🎬 ثابت",
                                      font=("Helvetica", 8, "bold"),
                                      bg=C["glass"], fg=C["green"],
                                      padx=10, pady=5)
        self.feed_mode_lbl.pack(side=tk.LEFT, padx=(0, 6))

        self.analysis_mode_lbl = tk.Label(footer, text="AI Live Metrics",
                                          font=("Helvetica", 8, "bold"),
                                          bg=C["glass"], fg=C["purple"],
                                          padx=10, pady=5)
        self.analysis_mode_lbl.pack(side=tk.LEFT)

        self._update_video_layout()
        self._show_camera_placeholder()

    def _show_camera_placeholder(self):
        for child in self.vid_lbl.winfo_children():
            child.destroy()
        ph = tk.Frame(self.vid_lbl, bg=C["video"])
        ph.place(relx=0.5, rely=0.5, anchor="center")
        tk.Label(ph, text="📷", font=("Helvetica", 54),
                 bg=C["video"], fg=C["border2"]).pack()
        tk.Label(ph, text="اضغط بدء لتشغيل الكاميرا",
                 font=("Helvetica", 12, "bold"), bg=C["video"],
                 fg=C["text2"]).pack(pady=(8, 0))
        tk.Label(ph, text="Cinematic Live View • Fixed Frame • Premium Stats",
                 font=("Helvetica", 8), bg=C["video"],
                 fg=C["sub2"]).pack(pady=(4, 0))

    def _on_window_resize(self, event=None):
        if event is not None and event.widget is not self.root:
            return
        self.root.after_idle(self._update_video_layout)

    def _update_video_layout(self):
        # We now rely on dynamic pack filling, so no manual sizing is needed here.
        pass

    # ─── اللوحة اليمنى ─────────────────────────────────────────────────
    def _build_right_panel(self, parent):
        right = tk.Frame(parent, bg=C["bg"], width=430)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        self._build_emotion_card(right)
        # وضع لوحة الأداء السلوكي بعد مربع التحليل مباشرةً ليكون العنصر الثاني
        self._build_chart(right)
        self._build_stats_row(right)
        self._build_live_overview(right)
        self._build_advice_box(right)

    # ─── بطاقة المشاعر الاحترافية ──────────────────────────────────────
    def _build_emotion_card(self, parent):
        card = tk.Frame(parent, bg=C["glass"],
                        highlightbackground=C["border"],
                        highlightthickness=1)
        card.pack(fill=tk.X, pady=(0, 6))

        # شريط عنوان
        title_bar = tk.Frame(card, bg=C["card2"], height=28)
        title_bar.pack(fill=tk.X)
        title_bar.pack_propagate(False)
        tk.Label(title_bar, text="◈  الحالة المزاجية الآنية",
                 font=("Helvetica", 8, "bold"),
                 bg=C["card2"], fg=C["sub"]).pack(side=tk.LEFT, padx=10, pady=6)

        body = tk.Frame(card, bg=C["glass"])
        body.pack(fill=tk.X, padx=12, pady=10)

        # أيقونة المشاعر
        self.em_icon_var = tk.StringVar(value="🎭")
        em_icon = tk.Label(body, textvariable=self.em_icon_var,
                           font=("Helvetica", 34),
                           bg=C["glass"], fg=C["text"])
        em_icon.pack(side=tk.LEFT, padx=(0, 12))

        em_text = tk.Frame(body, bg=C["glass"])
        em_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(em_text, text="المشاعر المكتشفة",
                 font=("Helvetica", 8), bg=C["glass"],
                 fg=C["sub"]).pack(anchor=tk.W)

        self.emotion_var = tk.StringVar(value="...في انتظار التحليل")
        self.emotion_lbl = tk.Label(em_text, textvariable=self.emotion_var,
                                    font=("Helvetica", 22, "bold"),
                                    bg=C["glass"], fg=C["accent"])
        self.emotion_lbl.pack(anchor=tk.W)

        self.style_var = tk.StringVar(value="نمط النشاط: —")
        tk.Label(em_text, textvariable=self.style_var,
                 font=("Helvetica", 9), bg=C["glass"],
                 fg=C["sub"]).pack(anchor=tk.W, pady=(2, 0))

        self.age_var = tk.StringVar(value="— :العمر التقريبي")
        self.age_lbl = tk.Label(em_text, textvariable=self.age_var,
                                font=("Helvetica", 11, "bold"),
                                bg=C["glass"], fg=C["cyan"])
        self.age_lbl.pack(anchor=tk.W, pady=(2, 0))

        # شريط نسبة الثقة
        conf_frame = tk.Frame(card, bg=C["glass"])
        conf_frame.pack(fill=tk.X, padx=12, pady=(0, 10))
        tk.Label(conf_frame, text="درجة الثقة",
                 font=("Helvetica", 7), bg=C["glass"],
                 fg=C["sub2"]).pack(anchor=tk.W)
        self.conf_bar = tk.Canvas(conf_frame, height=4, bg=C["border"],
                                  highlightthickness=0)
        self.conf_bar.pack(fill=tk.X, pady=(2, 0))

    # ─── صف الإحصائيات ─────────────────────────────────────────────────
    def _build_stats_row(self, parent):
        wrap = tk.Frame(parent, bg=C["bg"])
        wrap.pack(fill=tk.X, pady=(0, 6))

        top = tk.Frame(wrap, bg=C["bg"])
        top.pack(fill=tk.X)

        bottom = tk.Frame(wrap, bg=C["bg"])
        bottom.pack(fill=tk.X, pady=(6, 0))

        # قياس الانتباه الدائري
        att_frame = tk.Frame(top, bg=C["glass"],
                             highlightbackground=C["border"],
                             highlightthickness=1)
        att_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))

        tk.Label(att_frame, text="🎯 الانتباه",
                 font=("Helvetica", 8, "bold"),
                 bg=C["glass"], fg=C["sub"]).pack(pady=(8, 0))

        self.att_gauge = CircularGauge(att_frame, size=115,
                                       track_color=C["border"],
                                       fill_color=C["accent"],
                                       bg=C["glass"])
        self.att_gauge.pack(pady=(4, 2))

        self.att_state_var = tk.StringVar(value="جاهز")
        tk.Label(att_frame, textvariable=self.att_state_var,
                 font=("Helvetica", 8, "bold"),
                 bg=C["glass"], fg=C["sub"]).pack()
        tk.Label(att_frame, text="تركيز + ثبات + اتجاه النظر",
                 font=("Helvetica", 7),
                 bg=C["glass"], fg=C["sub2"]).pack(pady=(0, 8))

        # رمش العين
        blink_frame = tk.Frame(top, bg=C["glass"],
                               highlightbackground=C["border"],
                               highlightthickness=1)
        blink_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.blink_card = StatCard(blink_frame, "👁", "رمشة/دقيقة",
                                   color=C["yellow"], bg=C["glass"])
        self.blink_card.pack(fill=tk.BOTH, expand=True)

        # الوضعية
        pos_frame = tk.Frame(bottom, bg=C["glass"],
                             highlightbackground=C["border"],
                             highlightthickness=1)
        pos_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))
        self.posture_card = StatCard(pos_frame, "🧍", "الوضعية",
                                     color=C["green"], bg=C["glass"])
        self.posture_card.pack(fill=tk.BOTH, expand=True)

        # جودة الجلسة
        quality_frame = tk.Frame(bottom, bg=C["glass"],
                                 highlightbackground=C["border"],
                                 highlightthickness=1)
        quality_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.quality_card = StatCard(quality_frame, "✨", "جودة الجلسة",
                                     color=C["purple"], bg=C["glass"])
        self.quality_card.pack(fill=tk.BOTH, expand=True)

    # ─── مؤشرات ذكية مباشرة ─────────────────────────────────────────────
    def _build_live_overview(self, parent):
        frame = tk.Frame(parent, bg=C["glass"],
                         highlightbackground=C["border"],
                         highlightthickness=1)
        frame.pack(fill=tk.X, pady=(0, 4))

        title_bar = tk.Frame(frame, bg=C["card2"], height=22)
        title_bar.pack(fill=tk.X)
        title_bar.pack_propagate(False)
        tk.Label(title_bar, text="🧭  مؤشرات ذكية",
                 font=("Helvetica", 7, "bold"),
                 bg=C["card2"], fg=C["sub"]).pack(side=tk.LEFT, padx=10, pady=2)

        body = tk.Frame(frame, bg=C["glass"])
        body.pack(fill=tk.X, padx=4, pady=4)

        self.distance_var = tk.StringVar(value="المسافة: طبيعي")
        self.motion_var = tk.StringVar(value="الحركة: مستقرة")
        self.head_var = tk.StringVar(value="الاتجاه: أمامك")

        # 3 items in a single row
        self.distance_lbl = tk.Label(body, textvariable=self.distance_var,
                                     font=("Helvetica", 7, "bold"),
                                     bg=C["card"], fg=C["blue"],
                                     padx=4, pady=4)
        self.distance_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))

        self.motion_lbl = tk.Label(body, textvariable=self.motion_var,
                                   font=("Helvetica", 7, "bold"),
                                   bg=C["card"], fg=C["yellow"],
                                   padx=4, pady=4)
        self.motion_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))

        self.head_dir_lbl = tk.Label(body, textvariable=self.head_var,
                                     font=("Helvetica", 7, "bold"),
                                     bg=C["card"], fg=C["purple"],
                                     padx=4, pady=4)
        self.head_dir_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

    # ─── الرسم البياني ──────────────────────────────────────────────────
    def _build_chart(self, parent):
        chart_frame = tk.Frame(parent, bg=C["glass"],
                               highlightbackground=C["border"],
                               highlightthickness=1)
        chart_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 6))

        title_bar = tk.Frame(chart_frame, bg=C["card2"], height=30)
        title_bar.pack(fill=tk.X)
        title_bar.pack_propagate(False)
        tk.Label(title_bar, text="📈  لوحة الأداء السلوكي",
                 font=("Helvetica", 8, "bold"),
                 bg=C["card2"], fg=C["sub"]).pack(side=tk.LEFT, padx=10, pady=6)

        self.chart_badge = tk.Label(title_bar, text="آخر 60 ثانية",
                                    font=("Helvetica", 7, "bold"),
                                    bg=C["glass"], fg=C["cyan"],
                                    padx=8, pady=3)
        self.chart_badge.pack(side=tk.RIGHT, padx=8, pady=4)

        # Adjusted figsize to standard 5:3 ratio so it scales properly
        self.fig = Figure(figsize=(5.0, 3.0), dpi=100,
                          facecolor=C["glass"])
        self.ax  = self.fig.add_subplot(111)
        self._style_ax()

        self.chart_canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=6, pady=(4, 6))

    def _style_ax(self):
        self.ax.set_facecolor("#080812")
        self.ax.tick_params(colors=C["text2"], labelsize=8)
        for sp in self.ax.spines.values():
            sp.set_color(C["border2"])
        self.ax.set_xlabel(fix_ar("الزمن بالثواني"), color=C["sub"], fontsize=8)
        self.ax.set_ylabel(fix_ar("مستوى الحالة"), color=C["sub"], fontsize=8)
        self.ax.set_title(fix_ar("اتجاه المشاعر والتركيز أثناء الجلسة"),
                          color=C["text"], fontsize=10, pad=10, fontweight='bold')
        self.ax.grid(True, color=C["border2"], linewidth=0.5, alpha=0.25)

    def _refresh_chart(self):
        if len(self.t_history) < 2:
            return
        self.ax.clear()
        self._style_ax()

        t = np.array(self.t_history, dtype=float)
        em = np.array(self.em_history, dtype=float)
        at = np.array(self.att_history, dtype=float) / 100 * 6

        if len(t) >= 5:
            kernel = np.ones(5) / 5
            em_plot = np.convolve(em, kernel, mode="same")
            at_plot = np.convolve(at, kernel, mode="same")
        else:
            em_plot = em
            at_plot = at

        self.ax.plot(t, em_plot, color=C["accent"], lw=2.5,
                     label=fix_ar("حالة المشاعر"), zorder=3)
        self.ax.fill_between(t, em_plot, alpha=0.18, color=C["accent"])
        self.ax.plot(t, at_plot, color=C["green"], lw=2.5, ls="--",
                     label=fix_ar("التركيز"), zorder=3)
        self.ax.fill_between(t, at_plot, alpha=0.10, color=C["green"])

        self.ax.scatter(t[-1], em_plot[-1], s=40, color=C["accent"], zorder=4, edgecolors="white", lw=1)
        self.ax.scatter(t[-1], at_plot[-1], s=40, color=C["green"], zorder=4, edgecolors="white", lw=1)

        self.ax.set_xlim(max(0, t[-1] - 60), t[-1] + 2)
        self.ax.set_ylim(-0.5, 6.6)
        self.ax.set_yticks([0, 2, 4, 6])
        self.ax.set_yticklabels([fix_ar("غاضب"), fix_ar("متوتر"), fix_ar("هادئ"), fix_ar("سعيد")], fontsize=7)
        self.ax.text(0.98, 0.92,
                     fix_ar(f"تركيز {self.att_history[-1]:.0f}%"),
                     transform=self.ax.transAxes,
                     ha="right", va="center", fontsize=7,
                     color=C["green"],
                     bbox=dict(boxstyle="round,pad=0.25", fc="#080812",
                               ec=C["border"], alpha=0.9))
        self.chart_badge.config(
            text=f"{EMOTION_AR.get(self._latest_emotion_name(), 'هادئ')} • {self.att_history[-1]:.0f}%"
        )

        self.ax.legend(fontsize=7, facecolor="#080812",
                       labelcolor=C["text2"], loc="upper left",
                       framealpha=0.9, edgecolor=C["border"])
        self.fig.tight_layout(pad=0.7)
        self.chart_canvas.draw()

    def _attention_label(self, value):
        if value >= 80:
            return "ممتاز"
        if value >= 60:
            return "جيد جداً"
        if value >= 40:
            return "متوسط"
        return "منخفض"

    def _quality_label(self, value):
        if value >= 80:
            return "احترافي"
        if value >= 60:
            return "مستقر"
        if value >= 40:
            return "يحتاج ضبط"
        return "ضعيف"

    def _latest_emotion_name(self):
        if not self.em_history:
            return "neutral"
        value = round(self.em_history[-1])
        reverse_map = {v: k for k, v in EMOTION_VAL.items()}
        return reverse_map.get(value, "neutral")

    def _head_direction(self, yaw, pitch):
        if abs(yaw) < 10 and abs(pitch) < 10:
            return "أمام الشاشة"
        if yaw > 10:
            return "يميل يسار"
        if yaw < -10:
            return "يميل يمين"
        if pitch > 10:
            return "لأعلى"
        return "لأسفل"

    def _fit_frame_to_label(self, frame):
        # Read the current dynamic size of the label directly
        target_w = max(self.video_shell.winfo_width(), 640)
        target_h = max(self.video_shell.winfo_height(), 360)
        h, w = frame.shape[:2]
        
        # Crop-to-fill (Zoom) لضمان ملء المكان الأسود بالكامل بدون تشويه
        scale = max(target_w / max(w, 1), target_h / max(h, 1))
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
        
        # Center crop the resized image to match target exactly
        x_offset = max(0, (new_w - target_w) // 2)
        y_offset = max(0, (new_h - target_h) // 2)
        canvas = resized[y_offset:y_offset+target_h, x_offset:x_offset+target_w][:target_h, :target_w].copy()

        canvas = cv2.convertScaleAbs(canvas, alpha=1.04, beta=2)

        cv2.rectangle(canvas, (0, 0), (target_w - 1, target_h - 1),
                      (42, 42, 74), 2)
        cv2.rectangle(canvas, (14, 14), (150, 40), (12, 18, 30), -1)
        cv2.circle(canvas, (30, 27), 5, (96, 69, 233), -1)
        cv2.putText(canvas, "LIVE ANALYTICS", (42, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 230, 255), 1)
        return canvas

    # ─── مربع النصائح ──────────────────────────────────────────────────
    def _build_advice_box(self, parent):
        frame = tk.Frame(parent, bg=C["glass"],
                         highlightbackground=C["border"],
                         highlightthickness=1)
        frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(0, 6))

        title_bar = tk.Frame(frame, bg=C["card2"], height=28)
        title_bar.pack(fill=tk.X)
        title_bar.pack_propagate(False)
        tk.Label(title_bar, text="💡  الملخص التنفيذي الفوري",
                 font=("Helvetica", 8, "bold"),
                 bg=C["card2"], fg=C["sub"]).pack(side=tk.LEFT, padx=10, pady=6)

        # مؤشر نشاط النصائح
        self.advice_dot = tk.Label(title_bar, text="●",
                                   font=("Helvetica", 10),
                                   bg=C["card2"], fg=C["sub2"])
        self.advice_dot.pack(side=tk.RIGHT, padx=10)

        self.advice_txt = tk.Text(
            frame, height=5, wrap=tk.WORD,
            font=("Helvetica", 10),
            bg=C["bg2"], fg=C["text2"],
            relief=tk.FLAT, padx=12, pady=10,
            insertbackground=C["text"],
            state=tk.DISABLED,
            selectbackground=C["border2"],
        )
        self.advice_txt.pack(fill=tk.X, padx=4, pady=(4, 4))
        self._set_advice("اضغط ▶ بدء التحليل لتشغيل الكاميرا وتفعيل الذكاء الاصطناعي.")

    # ─── الشريط السفلي ─────────────────────────────────────────────────
    def _build_bottom_bar(self):
        bar = tk.Frame(self.root, bg=C["card2"], height=60)
        bar.pack(fill=tk.X, side=tk.BOTTOM)
        bar.pack_propagate(False)

        sep = tk.Frame(bar, bg=C["border"], height=1)
        sep.place(x=0, y=0, relwidth=1)

        btn_cfg = dict(relief=tk.FLAT, cursor="hand2",
                       font=("Helvetica", 10, "bold"),
                       borderwidth=0)

        def btn(parent, text, bg, fg, cmd, padx=16):
            b = tk.Button(parent, text=text, bg=bg, fg=fg,
                          command=cmd, padx=padx,
                          activebackground=fg, activeforeground=bg,
                          **btn_cfg)
            return b

        # ▶ بدء
        self.start_btn = btn(bar, "▶  بدء التحليل",
                             C["green"], "#0a0a15",
                             self.start_analysis_thread)
        self.start_btn.pack(side=tk.LEFT, padx=(14, 5), pady=10)
        self.start_btn.bind("<Enter>", lambda e: self.start_btn.config(bg=C["green3"]))
        self.start_btn.bind("<Leave>", lambda e: self.start_btn.config(bg=C["green"]))

        # ⏹ إيقاف
        self.stop_btn = btn(bar, "⏹  إيقاف",
                            C["accent"], "white",
                            self.stop_analysis)
        self.stop_btn.pack(side=tk.LEFT, padx=5, pady=10)
        self.stop_btn.config(state=tk.DISABLED)
        self.stop_btn.bind("<Enter>", lambda e: self.stop_btn.config(bg=C["accent2"]) if self.stop_btn["state"] != "disabled" else None)
        self.stop_btn.bind("<Leave>", lambda e: self.stop_btn.config(bg=C["accent"])  if self.stop_btn["state"] != "disabled" else None)

        # فاصل
        tk.Frame(bar, bg=C["border"], width=1).pack(
            side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        # 📥 تصدير
        exp_btn = btn(bar, "📥  تصدير CSV",
                      C["blue3"], "white",
                      self.export_report, padx=14)
        exp_btn.pack(side=tk.LEFT, padx=5, pady=10)

        # 📋 ملخص
        sum_btn = btn(bar, "📋  ملخص الجلسة",
                      C["purple2"], "white",
                      self.show_summary, padx=14)
        sum_btn.pack(side=tk.LEFT, padx=5, pady=10)

        # معلومات عن اليمين
        info_frame = tk.Frame(bar, bg=C["card2"])
        info_frame.pack(side=tk.RIGHT, padx=14)

        self.fps_lbl = tk.Label(info_frame, text="FPS: —",
                                font=("Courier", 9),
                                bg=C["card2"], fg=C["sub"])
        self.fps_lbl.pack(anchor=tk.E)

        tk.Label(info_frame,
                 text="Enterprise Insight Suite v3.0",
                 font=("Helvetica", 8),
                 bg=C["card2"], fg=C["sub2"]).pack(anchor=tk.E)

    # ================================================================ #
    #  تأثير النبض
    # ================================================================ #
    def _start_pulse(self):
        self._pulse()

    def _pulse(self):
        if self.running:
            t = time.time()
            brightness = int(128 + 127 * math.sin(t * 3))
            col = f"#{brightness:02x}{brightness//3:02x}{brightness//4:02x}"
            self.status_dot.config(fg=col)
        self.root.after(100, self._pulse)

    # ================================================================ #
    #  منطق التحليل
    # ================================================================ #
    def start_analysis_thread(self):
        self.start_btn.config(state=tk.DISABLED)
        self.session_logger.reset()
        self.t_history.clear()
        self.em_history.clear()
        self.att_history.clear()
        
        # إفراغ قوائم الانتظار قبل البدء لتجنب تجمّد الإطارات القديمة
        with self.frame_queue.mutex: self.frame_queue.queue.clear()
        with self.result_queue.mutex: self.result_queue.queue.clear()
        self.last_ai_state = None
        
        self._set_advice("⏳ جاري تهيئة نماذج الذكاء الاصطناعي...\nيُرجى الانتظار.")
        self.status_dot.config(text="● جاري التهيئة...", fg=C["yellow"])
        self.cam_status.config(text="⏳ جاري التحميل...", fg=C["yellow"])
        self.view_badge.config(text="Preparing", fg=C["yellow"])
        self.feed_mode_lbl.config(text="🎬 ثابت", fg=C["green"])

        threading.Thread(target=self._init_and_start, daemon=True).start()

    def _init_and_start(self):
        try:
            if self.analyzer is None:
                self.analyzer = BehaviorAnalyzer()

            # محاولة فتح الكاميرا بتعريفات مختلفة ومؤشرات متنوعة
            self.cap = None
            
            # --- تحسين سرعة فتح الكاميرا: استخدام المخرج الأسرع مباشرة ---
            # تم اختيار Index 0 مع DirectShow بناءً على نتائج الفحص (Instant Start)
            print("[CAM] Launching Camera via DirectShow (Instant Mode)...")
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            
            if self.cap is None or not self.cap.isOpened():
                print("[CAM] DirectShow failed, trying Default...")
                self.cap = cv2.VideoCapture(0)
            
            if self.cap is None or not self.cap.isOpened():
                messagebox.showerror("خطأ في الكاميرا",
                                     "لم نتمكن من الوصول للكاميرا!\n"
                                     "1. تأكد من صلاحيات الكاميرا في إعدادات ويندوز.\n"
                                     "2. أغلق أي برنامج آخر يستخدم الكاميرا.")
                self.root.after(0, self.stop_analysis)
                return

            # تفضيل دقة 640x480 لضمان السلاسة مع الذكاء الاصطناعي
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) # تقليل التأخير

            self.running       = True
            self.session_start = time.time()
            self._fps_time     = time.time()
            self._fps_count    = 0
            
            # Start Analysis Worker
            threading.Thread(target=self._analysis_worker, daemon=True).start()
            
            self.root.after(0, self._on_started)
            self._loop()

        except Exception as exc:
            messagebox.showerror("خطأ", f"فشل تهيئة الأنظمة:\n{exc}")
            self.root.after(0, self.stop_analysis)

    def _on_started(self):
        self.stop_btn.config(state=tk.NORMAL)
        self._set_advice("✅ التحليل نشط!\nيُرجى توجيه وجهك نحو الكاميرا بوضوح.")
        self.status_dot.config(text="● نشط", fg=C["green"])
        self.cam_status.config(text="🟢 live", fg=C["green"])
        self.view_badge.config(text="Studio Live", fg=C["cyan"])
        self._tick_timer()

    # ── المؤقت ─────────────────────────────────────────────── #
    def _tick_timer(self):
        if not self.running:
            return
        elapsed = int(time.time() - self.session_start)
        h = elapsed // 3600
        m = (elapsed % 3600) // 60
        s = elapsed % 60
        self.timer_lbl.config(text=f"⏱  {h:02d}:{m:02d}:{s:02d}")
        self.root.after(1000, self._tick_timer)

    # ── حلقة الفيديو ───────────────────────────────────────── #
    def _loop(self):
        if not self.running:
            return

        try:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                return

            frame = cv2.flip(frame, 1)
            
            # 1. إرسال الإطار للتحليل (بدون انتظار وبدون تكرار)
            if self.frame_queue.empty():
                try: self.frame_queue.put_nowait(frame.copy())
                except: pass

            # 2. محاولة جلب أحدث نتيجة
            try:
                state = self.result_queue.get_nowait()
                self.last_ai_state = state
                self.root.after(0, self._update_ui, state)
                
                # تحديث الرسم البياني والسجل
                self.session_logger.record(state)
                elapsed = time.time() - self.session_start
                self.t_history.append(round(elapsed, 1))
                self.em_history.append(EMOTION_VAL.get(state["emotion"], 3))
                self.att_history.append(state.get("attention_score", 100))
                
                if len(self.t_history) > 180:
                    self.t_history.pop(0)
                    self.em_history.pop(0)
                    self.att_history.pop(0)

                if self.analyzer.frame_count % 30 == 0:
                    self.root.after(0, self._refresh_chart)
                    
            except queue.Empty:
                pass

            # 3. عرض الفيديو فوراً بأعلى سرعة ممكنة
            if self.last_ai_state and self.last_ai_state.get("box"):
                # OpenCV putText doesn't support Arabic, so we use English explicitly
                lbl = str(self.last_ai_state.get("emotion", "Neutral")).capitalize()
                self.analyzer._draw_face_box(frame, self.last_ai_state["box"], lbl)

            display_frame = self._fit_frame_to_label(frame)
            cv2img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGBA)
            img    = Image.fromarray(cv2img)
            imgtk  = ImageTk.PhotoImage(image=img)
            self.vid_lbl.imgtk = imgtk
            self.vid_lbl.configure(image=imgtk, text="")

            # حالة التحليل الأولى
            if not self.last_ai_state:
                self.emotion_var.set("... جاري تهيئة الذكاء الاصطناعي")
                self.emotion_lbl.config(fg=C["sub"])

            # حساب FPS
            self._fps_count += 1
            now = time.time()
            if now - self._fps_time >= 1.0:
                fps = self._fps_count / (now - self._fps_time)
                self.fps_lbl.config(text=f"FPS: {fps:.0f}")
                self._fps_count = 0
                self._fps_time  = now

        except Exception as e:
            print(f"[UI Loop] Error: {e}")
        finally:
            if self.running:
                self.root.after(25, self._loop)

    # ── العامل الخلفي للتحليل ─────────────────────────────── #
    def _analysis_worker(self):
        print("[AI Worker] Thread started.")
        while self.running:
            try:
                # انتظار إطار جديد للمعالجة
                frame = self.frame_queue.get(timeout=1)
                if frame is None: continue
                
                # إجراء التحليل (هنا يحدث الهبوط في السرعة ولكن في مسار منفصل)
                _, state = self.analyzer.analyze_frame(frame)
                
                # إرسال النتيجة للواجهة
                if self.result_queue.full():
                    try: self.result_queue.get_nowait() # حذف القديم
                    except: pass
                self.result_queue.put(state)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[AI Worker] Error: {e}")
                time.sleep(0.1)
        print("[AI Worker] Thread stopped.")

    # ── تحديث الواجهة ──────────────────────────────────────── #
    def _update_ui(self, state: dict):
        emotion = state.get("emotion", "neutral")
        em_color = EMOTION_COLORS.get(emotion, C["text"])
        em_icon  = EMOTION_ICONS.get(emotion, "🎭")

        self.em_icon_var.set(em_icon)
        ar_name = EMOTION_AR.get(emotion, "—")
        self.emotion_var.set(ar_name)
        self.emotion_lbl.config(fg=em_color)

        # نسبة الثقة
        score = state.get("emotion_score", 0.0)
        self._draw_conf_bar(score)

        # نمط النشاط
        advice, play_style = self.feedback_sys.generate_feedback(state)
        self.style_var.set(f"نمط النشاط: {play_style}")

        age_range = state.get("age_range", "unknown")
        age_conf = state.get("age_confidence", 0.0)
        age_known = age_range not in (None, "", "—", "unknown")
        age_text = f"{age_range} سنة" if age_known else "غير واضح"
        self.age_var.set(f"العمر التقريبي: {age_text}")
        self.age_lbl.config(fg=C["cyan"] if age_known else C["sub"])
        self.analysis_mode_lbl.config(
            text=(f"AI Live Metrics • Age {age_text}" if age_known else "AI Live Metrics")
        )

        # الانتباه
        att = state.get("attention_score", 100)
        att_color = (C["green"] if att > 60 else
                     C["yellow"] if att > 30 else C["accent"])
        self.att_gauge.fill_color = att_color
        self.att_gauge.set_value(att)
        self.att_state_var.set(f"التركيز: {self._attention_label(att)}")

        # الرمش
        blink = state.get("blink_rate", 0)
        blink_color = (C["green"] if 15 <= blink <= 25 else
                       C["yellow"] if blink < 15 else C["accent"])
        blink_note = "طبيعي" if 15 <= blink <= 25 else ("منخفض" if blink < 15 else "مرتفع")
        blink_pct = min(100, (blink / 30) * 100) if blink > 0 else 10
        self.blink_card.set_value(
            f"{blink:.0f}", blink_color,
            note=blink_note,
            pct=blink_pct,
            meta="المعدل الصحي 15-25 رمشة/دقيقة",
        )

        # الوضعية
        posture = state.get("posture", "—")
        posture_clean = posture.replace("✅", "").replace("⚠️", "").strip() or posture
        pos_col = (C["green"] if "✅" in posture else
                   (C["accent"] if "⚠️" in posture else C["sub"]))
        pos_note = "ممتاز" if "✅" in posture else ("تنبيه" if "⚠️" in posture else "غير واضح")
        pos_pct = 95 if "✅" in posture else (45 if "⚠️" in posture else 60)
        self.posture_card.set_value(
            posture_clean, pos_col,
            note=pos_note,
            pct=pos_pct,
            meta="الكتف والرقبة بالنسبة للكاميرا",
        )

        # جودة الجلسة والمؤشرات الذكية
        movement = state.get("movement", "مستقر")
        proximity = state.get("proximity", "طبيعي")
        head_dir = self._head_direction(state.get("head_yaw", 0), state.get("head_pitch", 0))

        quality = max(0, min(100,
            (att * 0.55)
            + (20 if 15 <= blink <= 25 else (10 if blink > 0 else 12))
            + (20 if "✅" in posture else (8 if posture != "غير محدد" else 10))
            + (5 if movement in ("هادئ", "مستقر") else 0)
        ))
        quality_color = (C["green"] if quality >= 75 else
                         C["yellow"] if quality >= 45 else C["accent"])
        self.quality_card.set_value(
            f"{quality:.0f}%", quality_color,
            note=self._quality_label(quality),
            pct=quality,
            meta=f"{movement} • {proximity} • العمر {age_text}",
        )

        self.distance_var.set(f"المسافة: {proximity}")
        self.motion_var.set(f"الحركة: {movement}")
        self.head_var.set(f"الاتجاه: {head_dir}")

        self.distance_lbl.config(
            fg=(C["green"] if proximity == "طبيعي" else C["yellow"] if "بعيد" in proximity else C["accent"])
        )
        self.motion_lbl.config(
            fg=(C["green"] if movement in ("هادئ", "مستقر") else C["yellow"] if movement == "متوسط" else C["accent"])
        )
        self.head_dir_lbl.config(
            fg=(C["green"] if head_dir == "أمام الشاشة" else C["yellow"])
        )
        self.feed_mode_lbl.config(
            text=("🎬 ثابت" if movement in ("هادئ", "مستقر") else "🎬 متابع"),
            fg=(C["green"] if movement in ("هادئ", "مستقر") else C["yellow"])
        )
        self.view_badge.config(text=f"{self._quality_label(quality)} View", fg=quality_color)

        # النصائح (dot يتحرك)
        self.advice_dot.config(fg=em_color)
        self._set_advice(advice)

    # ── شريط نسبة الثقة ────────────────────────────────────── #
    def _draw_conf_bar(self, score: float):
        self.conf_bar.delete("all")
        w = self.conf_bar.winfo_width()
        if w < 4:
            return
        fill_w = int(score * w)
        color  = (C["green"] if score > 0.6 else
                  C["yellow"] if score > 0.3 else C["accent"])
        self.conf_bar.create_rectangle(0, 0, w, 4, fill=C["border"], outline="")
        if fill_w > 0:
            self.conf_bar.create_rectangle(0, 0, fill_w, 4, fill=color, outline="")

    # ── إيقاف ──────────────────────────────────────────────── #
    def stop_analysis(self):
        self.running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_dot.config(text="● متوقف", fg=C["accent"])
        self.cam_status.config(text="⭕ offline", fg=C["sub"])
        self.view_badge.config(text="Studio View", fg=C["cyan"])
        self.feed_mode_lbl.config(text="🎬 ثابت", fg=C["green"])

        if self.cap:
            self.cap.release()

        self.vid_lbl.configure(image="", text="")
        self._show_camera_placeholder()
        self.emotion_var.set("في انتظار التحليل...")
        self.emotion_lbl.config(fg=C["sub"])
        self.em_icon_var.set("🎭")
        self.style_var.set("نمط النشاط: —")
        self.age_var.set("العمر التقريبي: —")
        self.age_lbl.config(fg=C["sub"])
        self.analysis_mode_lbl.config(text="AI Live Metrics")
        self.att_gauge.set_value(0)
        self.att_state_var.set("جاهز")
        self.blink_card.set_value("—", C["yellow"], note="جاهز", pct=0,
                                  meta="المعدل الصحي 15-25 رمشة/دقيقة")
        self.posture_card.set_value("—", C["green"], note="جاهز", pct=0,
                                    meta="الكتف والرقبة بالنسبة للكاميرا")
        self.quality_card.set_value("—", C["purple"], note="جاهز", pct=0,
                                    meta="سيظهر التقييم بعد بدء الجلسة")
        self.distance_var.set("المسافة: طبيعي")
        self.motion_var.set("الحركة: مستقرة")
        self.head_var.set("الاتجاه: أمام الشاشة")
        self.fps_lbl.config(text="FPS: —")
        self._set_advice("تم إيقاف التحليل.\nيمكنك تصدير تقرير الجلسة أو عرض الملخص.")

    # ── مساعد النصائح ──────────────────────────────────────── #
    def _set_advice(self, text: str):
        self.advice_txt.config(state=tk.NORMAL)
        self.advice_txt.delete("1.0", tk.END)
        self.advice_txt.insert(tk.END, text)
        self.advice_txt.config(state=tk.DISABLED)

    # ================================================================ #
    #  ملخص وتصدير
    # ================================================================ #
    def show_summary(self):
        s = self.session_logger.get_summary()
        if s["total_frames"] == 0:
            messagebox.showinfo("ملخص الجلسة", "لا توجد بيانات بعد.\nابدأ التحليل أولاً.")
            return
        ec     = s["emotion_counts"]
        ec_str = "\n".join(
            f"  • {EMOTION_AR.get(k, k)}: {v} مرة"
            for k, v in sorted(ec.items(), key=lambda x: -x[1])
        )
        msg = (
            f"📊 ملخص الجلسة\n{'─' * 35}\n"
            f"⏱  المدة: {s['duration']}\n"
            f"🧠 المشاعر السائدة: {EMOTION_AR.get(s['dominant_emotion'], s['dominant_emotion'])}\n"
            f"🧒 العمر التقريبي: {s.get('dominant_age_range', '—')}\n"
            f"🎯 متوسط الانتباه: {s['avg_attention']:.1f}%\n"
            f"👁  متوسط الرمش: {s['avg_blink_rate']:.0f}/د\n"
            f"📦 إجمالي الإطارات: {s['total_frames']}\n\n"
            f"توزيع المشاعر:\n{ec_str}"
        )
        messagebox.showinfo("ملخص الجلسة", msg)

    def export_report(self):
        s = self.session_logger.get_summary()
        if s["total_frames"] == 0:
            messagebox.showinfo("تنبيه", "لا توجد بيانات لتصديرها.\nابدأ التحليل أولاً.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            title="حفظ تقرير الجلسة",
            initialfile="session_report.csv",
        )
        if not path:
            return
        if self.session_logger.export_csv(path):
            messagebox.showinfo(
                "تم التصدير ✅",
                f"تم حفظ التقرير في:\n{path}\n\n"
                f"المدة: {s['duration']}\n"
                f"المشاعر السائدة: {EMOTION_AR.get(s['dominant_emotion'], s['dominant_emotion'])}\n"
                f"العمر التقريبي: {s.get('dominant_age_range', '—')}\n"
                f"متوسط الانتباه: {s['avg_attention']:.1f}%",
            )
        else:
            messagebox.showerror("خطأ", "فشل تصدير الملف.")

    # ── إغلاق نظيف ─────────────────────────────────────────── #
    def on_closing(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


# ════════════════════════════════════════════════════════════════════ #
if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
