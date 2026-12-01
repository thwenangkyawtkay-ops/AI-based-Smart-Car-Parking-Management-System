import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import math
import sqlite3
import threading
import queue
import traceback
import tempfile
import shutil
from datetime import datetime
import json
import re



from PySide6.QtCore import Qt, QTimer, QSize, QPoint, QRect, Signal, QPropertyAnimation, QEasingCurve, QParallelAnimationGroup
from PySide6.QtGui import (
    QPixmap, QImage, QFont, QColor, QPainter, QPen, QBrush, QPolygon, QLinearGradient,
    QTextDocument
)
from PySide6.QtPrintSupport import QPrinter, QPrintDialog
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFrame, QFileDialog, QSlider, QLineEdit, 
    QTableWidget, QTableWidgetItem, QHeaderView, QGraphicsDropShadowEffect, 
    QSizePolicy, QScrollArea, QAbstractItemView, QBoxLayout, QCheckBox, QStackedWidget,
    QComboBox, QMessageBox, QTextBrowser, QListView, QColorDialog, QDoubleSpinBox
)

import cv2
import numpy as np
from PIL import Image

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Note: ultralytics is not installed locally. Cloud mode (Kaggle) will be used.")


# ═════════════════════════════════════════════════════════════
#  THEME & COLORS
# ═════════════════════════════════════════════════════════════
BG_APP = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #E7F3FF, stop:0.52 #E8ECFF, stop:1 #DDF7F2)"
BG_CARD     = "#FFFFFF"
TEXT_DARK   = "#243247"
TEXT_MUTED  = "#64748B"
BLUE_ACCENT = "#3973D6"
BLUE_BG     = "#EAF1FC"
GREEN_ACCENT= "#159B70"
GREEN_BG    = "#ECFDF5"
RED_ACCENT  = "#E34F5B"
RED_BG      = "#FEF2F2"
AMBER_ACCENT= "#D97706"
DARK_MAP_BG = "#18263B"


class ParkingBackdrop(QWidget):
    """Subtle illustrated parking-lot background, painted without external assets."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.night_mode = False
        self.setAttribute(Qt.WA_StyledBackground, False)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if self.night_mode:
            top, bottom = QColor('#111B2D'), QColor('#142B38')
            line = QColor(91, 145, 205, 22)
            glow = QColor(43, 111, 218, 20)
        else:
            top, bottom = QColor('#EAF1F8'), QColor('#E4F0F3')
            line = QColor(75, 112, 166, 24)
            glow = QColor(65, 125, 220, 18)
        grad = QLinearGradient(0, 0, w, h)
        grad.setColorAt(0, top)
        grad.setColorAt(1, bottom)
        painter.fillRect(self.rect(), grad)
        painter.setPen(Qt.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(int(w * .58), int(h * .55), int(w * .55), int(h * .55))
        painter.drawEllipse(int(-w * .18), int(h * .05), int(w * .48), int(h * .48))
        painter.setPen(QPen(line, 2, Qt.DashLine))
        spacing = 94
        for x in range(26, w + spacing, spacing):
            painter.drawLine(x, int(h * .70), x - 34, h + 10)
        painter.setPen(QPen(line, 1))
        for y in range(int(h * .72), h, 54):
            painter.drawLine(0, y, w, y)
        painter.end()


class SidebarBackdrop(QFrame):
    """Navy illustrated sidebar with a quiet city/parking motif near its base."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.night_mode = False
        self.setAttribute(Qt.WA_StyledBackground, False)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        grad = QLinearGradient(0, 0, 0, h)
        if self.night_mode:
            grad.setColorAt(0, QColor('#101C31'))
            grad.setColorAt(1, QColor('#172E4C'))
            accent = QColor(70, 139, 235, 45)
            markings = QColor(156, 190, 235, 65)
        else:
            grad.setColorAt(0, QColor('#1D2D47'))
            grad.setColorAt(1, QColor('#233F64'))
            accent = QColor(74, 145, 245, 75)
            markings = QColor(190, 215, 246, 90)
        painter.fillRect(self.rect(), grad)
        painter.setPen(Qt.NoPen)
        painter.setBrush(accent)
        painter.drawEllipse(-w // 2, int(h * .55), w * 2, int(h * .34))
        base = h - 82
        building = QColor(9, 24, 44, 75) if not self.night_mode else QColor(5, 15, 29, 100)
        painter.setBrush(building)
        for x, bw, bh in [(5, 18, 46), (27, 15, 62), (46, 22, 37), (72, 18, 55)]:
            painter.drawRoundedRect(x, base - bh, bw, bh, 3, 3)
        painter.setPen(QPen(markings, 1.4, Qt.DashLine))
        painter.drawLine(8, h - 24, w - 8, h - 24)
        painter.drawLine(w // 2, h - 18, w // 2 - 12, h - 2)
        painter.end()


class ShadowCard(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("surfaceCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(
            "QFrame#surfaceCard { "
            "background: #FFFFFF; "
            "border: 1px solid #E1E7EF; "
            "border-radius: 16px; }"
        )
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(20)
        shadow.setColor(QColor(31, 52, 82, 22))
        shadow.setOffset(0, 4)
        self.setGraphicsEffect(shadow)


class KpiCard(ShadowCard):
    def __init__(self, icon_path_or_symbol, icon_color, icon_bg, label, is_image=False):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(7)

        icon_lbl = QLabel()
        icon_lbl.setFixedSize(34, 34)
        icon_lbl.setAlignment(Qt.AlignCenter)
        if is_image:
            pixmap = QPixmap(icon_path_or_symbol).scaled(22, 22, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            icon_lbl.setPixmap(pixmap)
            icon_lbl.setStyleSheet(f"background-color: {icon_bg}; border-radius: 19px;")
        else:
            icon_lbl.setText(icon_path_or_symbol)
            icon_lbl.setStyleSheet(f"background-color: {icon_bg}; color: {icon_color}; font-size: 17px; font-weight: bold; border-radius: 19px;")
            
        layout.addWidget(icon_lbl)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(0)
        title_lbl = QLabel(label)
        title_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600; background: transparent;")
        
        self.value_lbl = QLabel("0")
        self.value_lbl.setStyleSheet(f"color: {TEXT_DARK}; font-size: 22px; font-weight: 800; background: transparent;")
        
        text_layout.addWidget(title_lbl)
        text_layout.addWidget(self.value_lbl)
        layout.addLayout(text_layout)
        layout.addStretch()

        self.pct_lbl = QLabel("0%")
        self.pct_lbl.setStyleSheet(f"background-color: {icon_bg}; color: {icon_color}; font-size: 11px; font-weight: bold; padding: 5px 8px; border-radius: 10px;")
        layout.addWidget(self.pct_lbl)

    def set_value(self, value, percent=None):
        self.value_lbl.setText(str(value))
        if percent is not None:
            self.pct_lbl.setText(f"{int(percent * 100)}%")




EVENT_STATE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "parking_event_state.json",
)

EVENT_DESIGNS = {
    "Festive Gradient": {
        "bg": "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FEF3C7, stop:0.5 #FDE68A, stop:1 #FEF3C7)",
        "border": "#F59E0B",
        "text": "#78350F",
    },
    "Soft Pastel": {
        "bg": "#FDF2F8",
        "border": "#F472B6",
        "text": "#9D174D",
    },
    "Royal Gold Glow": {
        "bg": "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FFFBEB, stop:0.5 #FCD34D, stop:1 #FFFBEB)",
        "border": "#D97706",
        "text": "#451A03",
    },
}


def load_event_history():
    """Load saved event windows (supports current active + past events)."""
    if not os.path.isfile(EVENT_STATE_FILE):
        return []
    try:
        with open(EVENT_STATE_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and data.get("name"):
            return [data]
    except Exception:
        pass
    return []




def save_event_window(
    name: str,
    duration_value: float,
    unit: str,
    discount_percent: float = 0.0,
    banner_bg: str = None,
    banner_text: str = None,
    banner_border: str = None,
    design: str = "Festive Gradient",
):
    """Start a new event window with an optional 0-100% discount on total fee."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Please enter an event name (e.g., Halloween, Christmas).")
    if duration_value <= 0:
        raise ValueError("Duration must be greater than 0.")
    if discount_percent < 0 or discount_percent > 100:
        raise ValueError("Discount percentage must be between 0% and 100%.")

    preset = EVENT_DESIGNS.get(design, EVENT_DESIGNS["Festive Gradient"])
    now_dt = datetime.now()
    seconds = duration_value * 86400.0 if unit == "days" else duration_value * 3600.0
    end_dt = datetime.fromtimestamp(now_dt.timestamp() + seconds)

    events = load_event_history()
    for ev in events:
        try:
            if datetime.fromisoformat(ev["end_timestamp"]) > now_dt:
                ev["end_timestamp"] = now_dt.isoformat()
        except Exception:
            pass

    new_event = {
        "name": clean_name,
        "start_timestamp": now_dt.isoformat(),
        "end_timestamp": end_dt.isoformat(),
        "discount_percent": float(discount_percent),
        "banner_bg": banner_bg or preset["bg"],
        "banner_text": banner_text or preset["text"],
        "banner_border": banner_border or preset["border"],
        "design": design,
    }
    events.append(new_event)
    with open(EVENT_STATE_FILE, "w", encoding="utf-8") as fh:
        json.dump(events, fh, indent=2)
    return new_event


def end_active_event_now():
    """Stop the currently active event immediately without deleting past event history."""
    now_dt = datetime.now()
    events = load_event_history()
    changed = False
    for ev in events:
        try:
            if datetime.fromisoformat(ev["end_timestamp"]) > now_dt:
                ev["end_timestamp"] = now_dt.isoformat()
                changed = True
        except Exception:
            pass
    if changed:
        with open(EVENT_STATE_FILE, "w", encoding="utf-8") as fh:
            json.dump(events, fh, indent=2)


def get_active_event():
    """Return currently active event dict or None."""
    now_dt = datetime.now()
    for ev in reversed(load_event_history()):
        try:
            start_dt = datetime.fromisoformat(ev["start_timestamp"])
            end_dt = datetime.fromisoformat(ev["end_timestamp"])
            if start_dt <= now_dt < end_dt:
                preset = EVENT_DESIGNS.get(
                    ev.get("design", "Festive Gradient"),
                    EVENT_DESIGNS["Festive Gradient"],
                )
                return {
                    "name": ev["name"],
                    "start_dt": start_dt,
                    "end_dt": end_dt,
                    "discount_percent": float(ev.get("discount_percent", 0.0) or 0.0),
                    "banner_bg": ev.get("banner_bg") or preset["bg"],
                    "banner_text": ev.get("banner_text") or preset["text"],
                    "banner_border": ev.get("banner_border") or preset["border"],
                }
        except Exception:
            continue
    return None


def find_event_for_record(entry_time_str, exit_time_str=None):
    """Return matching event dict if the vehicle entered within an event window."""
    events = load_event_history()
    if not events:
        return None

    target_dt = None
    for t_str in (entry_time_str, exit_time_str):
        if t_str:
            try:
                target_dt = datetime.strptime(t_str, "%b %d, %Y %I:%M:%S %p")
                break
            except Exception:
                continue
    if target_dt is None:
        return None

    for ev in reversed(events):
        try:
            start_dt = datetime.fromisoformat(ev["start_timestamp"])
            end_dt = datetime.fromisoformat(ev["end_timestamp"])
            if start_dt <= target_dt <= end_dt:
                return {
                    "name": ev["name"],
                    "start_dt": start_dt,
                    "end_dt": end_dt,
                    "discount_percent": float(ev.get("discount_percent", 0.0) or 0.0),
                }
        except Exception:
            continue
    return None


def get_event_wish(event_name: str):
    """Return a wish matching the event name."""
    low = (event_name or "").strip().lower()
    if "christmas" in low or "xmas" in low:
        return "Merry Christmas! Wishing you warmth, joy, and safe travels this holiday season."
    if "halloween" in low:
        return "Happy Halloween! Have a fun, safe, and spooktacular night."
    if "new year" in low:
        return "Happy New Year! Wishing you happiness and safe journeys all year long."
    if "thingyan" in low or "water festival" in low:
        return "Happy Thingyan! Wishing you peace, joy, and safe travels."
    if "valentine" in low:
        return "Happy Valentine's Day! Wishing you a wonderful day ahead."
    return f"Happy {event_name.strip()}! Thank you for celebrating this special occasion with us."


def _extract_duration_minutes(duration_str, entry_time_str=None, exit_time_str=None):
    if duration_str:
        text = str(duration_str).strip().lower()
        h_match = re.search(r"(\d+)\s*h", text)
        m_match = re.search(r"(\d+)\s*m", text)
        if h_match or m_match:
            hours = int(h_match.group(1)) if h_match else 0
            mins = int(m_match.group(1)) if m_match else 0
            return hours * 60 + mins
        digits = "".join(ch for ch in text if ch.isdigit())
        if digits:
            return int(digits)

    if entry_time_str and exit_time_str:
        try:
            entry_dt = datetime.strptime(entry_time_str, "%b %d, %Y %I:%M:%S %p")
            exit_dt = datetime.strptime(exit_time_str, "%b %d, %Y %I:%M:%S %p")
            return max(1, int(math.ceil((exit_dt - entry_dt).total_seconds() / 60.0)))
        except Exception:
            pass
    return 0


def format_parking_duration(raw_duration):
    """Format durations >= 60 minutes as 'Xh Ym' while keeping < 60m in minutes."""
    if not raw_duration:
        return "—"
    text = str(raw_duration).strip()
    if "h" in text.lower():
        return text
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return text
    total_minutes = int(digits)
    if total_minutes >= 60:
        hours, minutes = divmod(total_minutes, 60)
        return f"{hours}h {minutes}m"
    return text


def calculate_parking_discount(original_fee, discount_percent: float = 0.0):
    """Return MMK discount amount to subtract from original_fee."""
    orig = max(0, int(original_fee or 0))
    pct = max(0.0, min(100.0, float(discount_percent or 0.0)))
    return int(round(orig * (pct / 100.0)))


def compute_record_pricing(original_fee, duration_str, entry_time_str=None, exit_time_str=None):
    """Return (original_fee, discount, final_fee, matched_event_or_None)."""
    orig = max(0, int(original_fee or 0))
    matched_event = find_event_for_record(entry_time_str, exit_time_str)
    if matched_event is None:
        return orig, 0, orig, None

    pct = float(matched_event.get("discount_percent", 0.0) or 0.0)
    discount = calculate_parking_discount(orig, pct)
    final = max(0, orig - discount)
    has_discount = discount > 0 or pct > 0
    return orig, discount, final, (matched_event if has_discount else None)


def apply_table_price_glow(item: QTableWidgetItem, active: bool, tooltip_text: str = ""):
    """Style event-discounted price cells so they stand out even after the event ends."""
    if not active:
        return
    item.setFont(QFont("Segoe UI", 10, QFont.Bold))
    item.setForeground(QColor("#B45309"))
    item.setBackground(QColor("#FEF3C7"))
    item.setText(f"✦ {item.text()}")
    if tooltip_text:
        item.setToolTip(tooltip_text)


def set_widget_price_glow(widget: QWidget, active: bool):
    """Apply a golden outer glow effect to a QLabel when an event discount applies."""
    if widget is None:
        return
    if not active:
        widget.setGraphicsEffect(None)
        return
    glow = QGraphicsDropShadowEffect(widget)
    glow.setBlurRadius(24)
    glow.setColor(QColor(245, 158, 11, 235))
    glow.setOffset(0, 0)
    widget.setGraphicsEffect(glow)


class EventBanner(QFrame):
    """Top banner displayed on every page while an event window is active."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("eventBanner")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 7, 14, 7)
        lay.setSpacing(8)

        self.lbl_text = QLabel("", self)
        self.lbl_text.setStyleSheet(
            "color: #78350F; font-size: 12px; font-weight: 800; background: transparent;"
        )
        lay.addWidget(self.lbl_text, 1)
        self.hide()

    def refresh_event(self):
        ev = get_active_event()
        if not ev:
            self.lbl_text.setText("")
            self.hide()
            return False

        bg = ev["banner_bg"]
        border = ev["banner_border"]
        fg = ev["banner_text"]
        self.setStyleSheet(f"""
            QFrame#eventBanner {{
                background: {bg};
                border: 1px solid {border};
                border-radius: 12px;
            }}
        """)
        self.lbl_text.setStyleSheet(
            f"color: {fg}; font-size: 12px; font-weight: 800; background: transparent;"
        )
        until_str = ev["end_dt"].strftime("%b %d, %Y %I:%M %p")
        self.lbl_text.setText(
            f"🎉  {ev['name'].upper()} EVENT ACTIVE  —  Duration Discount Enabled until {until_str}"
        )
        self.show()
        return True

# ═════════════════════════════════════════════════════════════
#  CHECKING MODE (ENTRY & EXIT RECORDING) VIEW
# ═════════════════════════════════════════════════════════════
class CheckingModeView(QWidget):
    back_requested = Signal()
    records_cleared = Signal()

    plate_job_finished = Signal(str, dict)
    plate_job_failed = Signal(str, str)
    plate_job_log = Signal(str)
    plate_job_started = Signal(str)
    

    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parking_records.db")
        # Queue for Entry and Exit OCR requests
        self._plate_queue = queue.Queue()
        self._plate_queue_lock = threading.Lock()
        self._plate_queue_worker_active = False

        # Prevent duplicate submissions from the same gate
        self._plate_gate_busy = {
            "entry": False,
            "exit": False
        }
        self._gate_video_caps = {}
        self._gate_video_timers = {}
        self._init_db()

        self._build_ui()
        self._load_records()

        self.plate_job_finished.connect(self._on_plate_result)
        self.plate_job_failed.connect(self._on_plate_error)
        self.plate_job_log.connect(self._on_plate_log)
        self.plate_job_started.connect(self._on_plate_started)

        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start(1000)
        self._update_clock()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate TEXT NOT NULL,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                duration TEXT,
                fee INTEGER DEFAULT 0
            )
        """)
        existing_columns = {
            row[1] for row in cur.execute("PRAGMA table_info(records)").fetchall()
        }

        if "payment_status" not in existing_columns:
            cur.execute("ALTER TABLE records ADD COLUMN payment_status TEXT DEFAULT 'UNPAID'")

        if "payment_method" not in existing_columns:
            cur.execute("ALTER TABLE records ADD COLUMN payment_method TEXT")

        if "entry_image_path" not in existing_columns:
            cur.execute("ALTER TABLE records ADD COLUMN entry_image_path TEXT")

        if "exit_image_path" not in existing_columns:
            cur.execute("ALTER TABLE records ADD COLUMN exit_image_path TEXT")
        
        conn.commit()
        conn.close()

    def _build_ui(self):
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; } QScrollArea QWidget#qt_scrollarea_viewport { background: transparent; }")

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(scroll)

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        root = QVBoxLayout(container)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)
        scroll.setWidget(container)

        # ── Header Bar ─────────────────────────────────────────────
        header_card = ShadowCard()
        header_lay = QHBoxLayout(header_card)
        header_lay.setContentsMargins(16, 12, 16, 12)
        header_lay.setSpacing(14)

        badge = QLabel("🚧")
        badge.setFixedSize(48, 48)
        badge.setAlignment(Qt.AlignCenter)
        badge.setStyleSheet(
            "background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #6366F1, stop:1 #4F46E5);"
            "color: white; font-size: 24px; border-radius: 13px;"
        )
        header_lay.addWidget(badge)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        lbl_title = QLabel("Camera View")
        lbl_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 21px; font-weight: 800;")
        lbl_sub = QLabel("Monitor the parking live view and process entry and exit gate cameras")
        lbl_sub.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        title_col.addWidget(lbl_title)
        title_col.addWidget(lbl_sub)
        header_lay.addLayout(title_col, 1)

        

        root.addWidget(header_card)

        # ── Main Parking Live View ─────────────────────────────────
        live_card = ShadowCard()
        live_lay = QVBoxLayout(live_card)
        live_lay.setContentsMargins(14, 12, 14, 14)
        live_lay.setSpacing(8)
        live_title = QLabel("📹  Main Parking Live View")
        live_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;")
        live_lay.addWidget(live_title)
        self.roi_toolbar = QHBoxLayout()
        self.roi_toolbar.setSpacing(6)
        live_lay.addLayout(self.roi_toolbar)

        self.camera_live_label = QLabel(
            "Parking camera feed will appear here when inference is running"
        )
        self.camera_live_label.setAlignment(Qt.AlignCenter)
        self.camera_live_label.setMinimumHeight(380)
        self.camera_live_label.setMinimumWidth(0)

        # Prevent changing pixmaps from influencing the layout size.
        self.camera_live_label.setSizePolicy(
            QSizePolicy.Ignored,
            QSizePolicy.Ignored
        )
        self.camera_live_label.setScaledContents(False)
        
        self.camera_live_label.setStyleSheet(
            f"background: #202936; color: #DCE6F5; border: 1px solid #334155; "
            "border-radius: 12px; font-size: 12px; font-weight: 600;"
        )
        live_lay.addWidget(self.camera_live_label, 1)
        root.addWidget(live_card)

        # ── Top Row: Entry CCTV | Exit CCTV | System Status ────────
        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        # 1. Entry Gate CCTV Card
        entry_card = ShadowCard()
        entry_lay = QVBoxLayout(entry_card)
        entry_lay.setContentsMargins(14, 12, 14, 14)
        entry_lay.setSpacing(8)

        entry_hdr = QHBoxLayout()
        entry_title = QLabel("📷  Entry Gate CCTV")
        entry_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;")
        self.btn_upload_entry = QPushButton("📁 Upload Entry")
        self.btn_upload_entry.setCursor(Qt.PointingHandCursor)
        self.btn_upload_entry.setStyleSheet(
            f"QPushButton {{ background: {GREEN_BG}; color: {GREEN_ACCENT}; border: 1px solid #A7F3D0; "
            "border-radius: 8px; padding: 4px 10px; font-size: 11px; font-weight: 700; }}"
            "QPushButton:hover { background: #D1FAE5; }"
        )
        self.btn_upload_entry.clicked.connect(lambda: self._select_and_run_gate("entry"))
        entry_live = QLabel("● Live")
        entry_live.setStyleSheet(f"color: {GREEN_ACCENT}; font-size: 11px; font-weight: 700;")
        entry_hdr.addWidget(entry_title)
        entry_hdr.addStretch()
        entry_hdr.addWidget(self.btn_upload_entry)
        entry_hdr.addSpacing(6)
        entry_hdr.addWidget(entry_live)
        entry_lay.addLayout(entry_hdr)

        self.entry_img_lbl = QLabel("Click 'Upload Entry' to capture vehicle at Entry Gate")
        self.entry_img_lbl.setAlignment(Qt.AlignCenter)
        self.entry_img_lbl.setMinimumHeight(230)
        self.entry_img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.entry_img_lbl.setStyleSheet(
            f"background: #F1F5F9; color: {TEXT_MUTED}; border: 1px solid #DCE3EC; "
            "border-radius: 12px; font-size: 12px; font-weight: 600;"
        )
        entry_lay.addWidget(self.entry_img_lbl, 1)
        top_row.addWidget(entry_card, 4)

        # 2. Exit Gate CCTV Card
        exit_card = ShadowCard()
        exit_lay = QVBoxLayout(exit_card)
        exit_lay.setContentsMargins(14, 12, 14, 14)
        exit_lay.setSpacing(8)

        exit_hdr = QHBoxLayout()
        exit_title = QLabel("📹  Exit Gate CCTV")
        exit_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;")
        self.btn_upload_exit = QPushButton("📁 Upload Exit")
        self.btn_upload_exit.setCursor(Qt.PointingHandCursor)
        self.btn_upload_exit.setStyleSheet(
            f"QPushButton {{ background: {RED_BG}; color: {RED_ACCENT}; border: 1px solid #FECACA; "
            "border-radius: 8px; padding: 4px 10px; font-size: 11px; font-weight: 700; }}"
            "QPushButton:hover { background: #FEE2E2; }"
        )
        self.btn_upload_exit.clicked.connect(lambda: self._select_and_run_gate("exit"))
        exit_live = QLabel("● Live")
        exit_live.setStyleSheet(f"color: {GREEN_ACCENT}; font-size: 11px; font-weight: 700;")
        exit_hdr.addWidget(exit_title)
        exit_hdr.addStretch()
        exit_hdr.addWidget(self.btn_upload_exit)
        exit_hdr.addSpacing(6)
        exit_hdr.addWidget(exit_live)
        exit_lay.addLayout(exit_hdr)

        self.exit_img_lbl = QLabel("Click 'Upload Exit' to capture vehicle at Exit Gate")
        self.exit_img_lbl.setAlignment(Qt.AlignCenter)
        self.exit_img_lbl.setMinimumHeight(230)
        self.exit_img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.exit_img_lbl.setStyleSheet(
            f"background: #F1F5F9; color: {TEXT_MUTED}; border: 1px solid #DCE3EC; "
            "border-radius: 12px; font-size: 12px; font-weight: 600;"
        )
        exit_lay.addWidget(self.exit_img_lbl, 1)
        top_row.addWidget(exit_card, 4)

        # 3. System Status Card
        status_card = ShadowCard()
        status_lay = QVBoxLayout(status_card)
        status_lay.setContentsMargins(14, 12, 14, 14)
        status_lay.setSpacing(10)

        st_title = QLabel("📊  System Status")
        st_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;")
        status_lay.addWidget(st_title)

        def _status_row(name, badge_text, dot_color):
            row_frame = QFrame()
            row_frame.setStyleSheet("background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px;")
            r_lay = QHBoxLayout(row_frame)
            r_lay.setContentsMargins(10, 8, 10, 8)
            lbl_n = QLabel(f"●  {name}")
            lbl_n.setStyleSheet(f"color: {TEXT_DARK}; font-size: 12px; font-weight: 600; border: none;")
            lbl_v = QLabel(f"● {badge_text}")
            lbl_v.setStyleSheet(f"color: {dot_color}; font-size: 12px; font-weight: 700; border: none;")
            r_lay.addWidget(lbl_n)
            r_lay.addStretch()
            r_lay.addWidget(lbl_v)
            return row_frame

        status_lay.addWidget(_status_row("Entry Gate", "Online", GREEN_ACCENT))
        status_lay.addWidget(_status_row("Exit Gate", "Online", GREEN_ACCENT))
        status_lay.addWidget(_status_row("Database", "Connected", BLUE_ACCENT))

        ready_box = QFrame()
        ready_box.setStyleSheet("background: #EEF2FF; border: 1px solid #C7D2FE; border-radius: 12px;")
        rb_lay = QHBoxLayout(ready_box)
        rb_lay.setContentsMargins(12, 10, 12, 10)
        rb_lay.setSpacing(10)
        car_badge = QLabel("🚘")
        car_badge.setFixedSize(36, 36)
        car_badge.setAlignment(Qt.AlignCenter)
        car_badge.setStyleSheet("background: #6366F1; color: white; font-size: 18px; border-radius: 18px; border: none;")
        rb_text = QVBoxLayout()
        rb_text.setSpacing(1)
        self.lbl_ready_main = QLabel("Ready to Record")
        self.lbl_ready_main.setStyleSheet("color: #312E81; font-size: 13px; font-weight: 700; border: none;")
        self.lbl_ready_sub = QLabel("Waiting for vehicle...")
        self.lbl_ready_sub.setWordWrap(True)
        self.lbl_ready_sub.setStyleSheet("color: #4338CA; font-size: 11px; border: none;")
        rb_text.addWidget(self.lbl_ready_main)
        rb_text.addWidget(self.lbl_ready_sub)
        rb_lay.addWidget(car_badge)
        rb_lay.addLayout(rb_text, 1)

        status_lay.addWidget(ready_box)

        # Car Parking Segmentation Process Box (under Entry Blocked)
        seg_box = QFrame()
        seg_box.setStyleSheet(
            "background: #EEF2FF; border: 1px solid #C7D2FE; border-radius: 12px;"
        )
        sb_lay = QHBoxLayout(seg_box)
        sb_lay.setContentsMargins(12, 10, 12, 10)
        sb_lay.setSpacing(10)

        seg_badge = QLabel("🅿️")
        seg_badge.setFixedSize(36, 36)
        seg_badge.setAlignment(Qt.AlignCenter)
        seg_badge.setStyleSheet(
            "background: #3973D6; color: white; font-size: 18px; "
            "border-radius: 18px; border: none;"
        )

        sb_text = QVBoxLayout()
        sb_text.setSpacing(1)
        self.lbl_seg_main = QLabel("Parking Segmentation Ready")
        self.lbl_seg_main.setStyleSheet(
            "color: #312E81; font-size: 13px; font-weight: 700; border: none;"
        )
        self.lbl_seg_sub = QLabel("Waiting to start parking space segmentation...")
        self.lbl_seg_sub.setWordWrap(True)
        self.lbl_seg_sub.setStyleSheet(
            "color: #4338CA; font-size: 11px; border: none;"
        )

        sb_text.addWidget(self.lbl_seg_main)
        sb_text.addWidget(self.lbl_seg_sub)
        sb_lay.addWidget(seg_badge)
        sb_lay.addLayout(sb_text, 1)
        status_lay.addWidget(seg_box)

        status_lay.addStretch()
        status_lay.addStretch()

        # Keep System Status available for the dedicated Controls page.
        self.system_status_card = status_card
        root.addLayout(top_row)

        # ── Bottom Row: Current Transaction | Parking Records DB ───
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(12)

        # 1. Current Transaction Card
        tx_card = ShadowCard()
        tx_lay = QVBoxLayout(tx_card)
        tx_lay.setContentsMargins(16, 14, 16, 14)
        tx_lay.setSpacing(10)

        tx_title = QLabel("📄  Vehicle Records")
        tx_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;")
        tx_lay.addWidget(tx_title)

        tx_body = QHBoxLayout()
        tx_body.setSpacing(14)

        plate_box = QFrame()
        plate_box.setFixedWidth(145)
        plate_box.setStyleSheet("background: #F1F5F9; border: 1px solid #E2E8F0; border-radius: 12px;")
        pb_lay = QVBoxLayout(plate_box)
        pb_lay.setContentsMargins(10, 14, 10, 14)
        pb_lay.setSpacing(10)
        
        # Real vehicle photo
        self.lbl_tx_vehicle_photo = QLabel("Vehicle Photo")
        self.lbl_tx_vehicle_photo.setAlignment(Qt.AlignCenter)
        self.lbl_tx_vehicle_photo.setFixedSize(125, 100)
        self.lbl_tx_vehicle_photo.setStyleSheet("""
            QLabel {
                background-color: #E2E8F0;
                color: #64748B;
                border: none;
                border-radius: 8px;
                font-size: 11px;
            }
        """)
        
        self.lbl_tx_plate = QLabel("—")
        self.lbl_tx_plate.setAlignment(Qt.AlignCenter)
        self.lbl_tx_plate.setStyleSheet(
            "background: #5B5BD6; color: white; font-size: 14px; font-weight: 800; "
            "border-radius: 8px; padding: 6px 8px; border: none;"
        )

        pb_lay.addWidget(self.lbl_tx_vehicle_photo)
        pb_lay.addWidget(self.lbl_tx_plate)
        
        tx_body.addWidget(plate_box)

        details_grid = QGridLayout()
        details_grid.setVerticalSpacing(10)
        details_grid.setHorizontalSpacing(10)

        def _tx_field(icon_txt, field_name):
            lbl = QLabel(f"{icon_txt}  {field_name}")
            lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; font-weight: 600;")
            val = QLabel("—")
            val.setStyleSheet(f"color: {TEXT_DARK}; font-size: 12px; font-weight: 700;")
            return lbl, val

        l_in, self.lbl_tx_entry = _tx_field("↪", "Entry Time")
        l_out, self.lbl_tx_exit = _tx_field("↩", "Exit Time")
        l_dur, self.lbl_tx_dur = _tx_field("◷", "Parking Duration")
        l_fee, self.lbl_tx_fee = _tx_field("💲", "Total Fee")
        self.lbl_tx_fee.setText("— MMK")
        self.lbl_tx_fee.setStyleSheet("color: #4F46E5; font-size: 16px; font-weight: 800;")

        details_grid.addWidget(l_in, 0, 0); details_grid.addWidget(self.lbl_tx_entry, 0, 1)
        details_grid.addWidget(l_out, 1, 0); details_grid.addWidget(self.lbl_tx_exit, 1, 1)
        details_grid.addWidget(l_dur, 2, 0); details_grid.addWidget(self.lbl_tx_dur, 2, 1)
        details_grid.addWidget(l_fee, 3, 0); details_grid.addWidget(self.lbl_tx_fee, 3, 1)
        details_grid.setColumnStretch(1, 1)
        tx_body.addLayout(details_grid, 1)
        tx_lay.addLayout(tx_body)

        self.lbl_tx_banner = QLabel("◐  Waiting for vehicle capture...")
        self.lbl_tx_banner.setAlignment(Qt.AlignCenter)
        self.lbl_tx_banner.setStyleSheet(
            "background: #EEF2FF; color: #4338CA; border: 1px solid #C7D2FE; "
            "border-radius: 10px; padding: 8px; font-size: 12px; font-weight: 600;"
        )
        tx_lay.addWidget(self.lbl_tx_banner)
        # This live transaction panel is re-parented into the Payment page.
        self.tx_card = tx_card

        # 2. Parking Records Database Card
        db_card = ShadowCard()
        db_lay = QVBoxLayout(db_card)
        db_lay.setContentsMargins(16, 14, 16, 14)
        db_lay.setSpacing(8)

        db_hdr = QHBoxLayout()
        db_title = QLabel("🗄  Parking Records Database")
        db_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;")
        btn_clear_db = QPushButton("Clear Records")
        btn_clear_db.setCursor(Qt.PointingHandCursor)
        btn_clear_db.setStyleSheet(
            f"QPushButton {{ background: #F1F5F9; color: {TEXT_DARK}; border: 1px solid #CBD5E1; "
            "border-radius: 8px; padding: 4px 10px; font-size: 11px; font-weight: 600; }}"
            "QPushButton:hover { background: #E2E8F0; }"
        )
        btn_clear_db.clicked.connect(self._clear_records)
        db_hdr.addWidget(db_title)
        db_hdr.addStretch()
        db_hdr.addWidget(btn_clear_db)
        db_lay.addLayout(db_hdr)

        self.records_table = QTableWidget(0, 6)# Show vertical and horizontal grid lines.
        self.records_table.setShowGrid(True)
        self.records_table.setGridStyle(Qt.SolidLine)
        self.records_table.setStyleSheet("""
            QTableWidget {
                gridline-color: #CBD5E1;
            }
        """)

        self.records_table.setHorizontalHeaderLabels(
            ["No.", "Plate Number", "Entry Time", "Exit Time", "Duration", "Price"]
        )
        self.records_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.records_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.records_table.verticalHeader().setVisible(False)
        self.records_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.records_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.records_table.setShowGrid(False)
        self.records_table.setMinimumHeight(185)
        db_lay.addWidget(self.records_table, 1)

        # Keep the old records table internally for existing record-loading code.
        #   Do not display the database card in Camera View.
        self._legacy_records_card = db_card
        db_card.hide()

        # ── Footer Strip ───────────────────────────────────────────
        
        footer_card = ShadowCard()
        footer_lay = QHBoxLayout(footer_card)
        footer_lay.setContentsMargins(16, 8, 16, 8)
        footer_lay.setSpacing(10)

        # Date and time
        self.lbl_footer_time = QLabel("◷  --")
        self.lbl_footer_time.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;"
        )

        # System name
        lbl_footer_mid = QLabel("ⓘ  Myanmar Smart Car Parking System")
        lbl_footer_mid.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;"
        )

        # Total records
        self.lbl_footer_count = QLabel("📊  Total Records: 0")
        self.lbl_footer_count.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;"
        )

        # Ready indicator
        self.lbl_footer_ready = QLabel("●  Ready")
        self.lbl_footer_ready.setAlignment(Qt.AlignCenter)
        self.lbl_footer_ready.setStyleSheet("""
            QLabel {
                background-color: #DCFCE7;
                color: #15803D;
                border: 1px solid #BBF7D0;
                border-radius: 10px;
                padding: 5px 13px;
                font-size: 11px;
                font-weight: 700;
            }
        """)

        # Footer layout
        footer_lay.addWidget(self.lbl_footer_time)
        footer_lay.addStretch()
        footer_lay.addWidget(lbl_footer_mid)
        footer_lay.addStretch()
        footer_lay.addWidget(self.lbl_footer_count)
        footer_lay.addWidget(self.lbl_footer_ready)

        # Keep the footer available for the Dashboard.
        self.footer_card = footer_card

    def _update_clock(self):
        self.lbl_footer_time.setText(datetime.now().strftime("◷  %b %d, %Y %I:%M:%S %p"))

    def set_segmentation_status(self, title: str, detail: str):
        if hasattr(self, "lbl_seg_main"):
            self.lbl_seg_main.setText(title)
        if hasattr(self, "lbl_seg_sub"):
            self.lbl_seg_sub.setText(detail)
    
    def _select_and_run_gate(self, gate: str):
        # Accept either a still capture or a recorded gate clip.
        if self._plate_gate_busy[gate]:
            return

        if gate == "entry" and callable(getattr(self, "available_spaces_provider", None)):
            available = self.available_spaces_provider()
            if available is None:
                QMessageBox.warning(
                    self, "Parking Availability Unknown",
                    "Run parking-space detection first. Entry plate recognition is paused until the system can confirm available spaces."
                )
                return
            if available <= 0:
                QMessageBox.warning(
                    self, "Parking Full",
                    "There are no available parking spaces. The entry camera will not process or record this plate."
                )
                return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {gate.capitalize()} Gate Image or Video",
            "",
            "Media (*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv *.m4v *.webm)"
        )
        if not file_path:
            return

        suffix = os.path.splitext(file_path)[1].lower()
        is_video = suffix in {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
        if is_video:
            if not self._start_gate_video_preview(gate, file_path):
                self.lbl_ready_main.setText("Video Could Not Be Opened")
                self.lbl_ready_sub.setText(f"Could not read the {gate} gate video")
                self.lbl_tx_banner.setText(f"✗  Could not open {gate} gate video")
                return
        else:
            self._stop_gate_video_preview(gate)
            self._set_gate_image(gate, file_path)

        self._plate_gate_busy[gate] = True
        if gate == "entry":
            self.btn_upload_entry.setEnabled(False)
        else:
            self.btn_upload_exit.setEnabled(False)

        self.lbl_ready_main.setText(f"{gate.capitalize()} Gate Request Queued")
        self.lbl_ready_sub.setText("Scanning video frames for the vehicle plate..." if is_video else "Waiting for Kaggle GPU...")
        self.lbl_tx_banner.setText(f"◷  {gate.capitalize()} Gate request added to Kaggle queue.")

        should_start_worker = False
        with self._plate_queue_lock:
            self._plate_queue.put((gate, file_path))
            if not self._plate_queue_worker_active:
                self._plate_queue_worker_active = True
                should_start_worker = True
        if should_start_worker:
            threading.Thread(target=self._process_plate_queue, daemon=True).start()

    def _process_plate_queue(self):
        """Process Entry/Exit images or videos sequentially through plate OCR."""
        while True:
            with self._plate_queue_lock:
                try:
                    gate, media_path = self._plate_queue.get_nowait()
                except queue.Empty:
                    self._plate_queue_worker_active = False
                    return
            self.plate_job_started.emit(gate)
            try:
                result = self._recognize_gate_media(
                    media_path,
                    gate=gate,
                    on_log=lambda msg: self.plate_job_log.emit(str(msg)),
                )
                self.plate_job_finished.emit(gate, result)
            except Exception as exc:
                self.plate_job_failed.emit(gate, str(exc))
            finally:
                self._plate_queue.task_done()

    def _recognize_gate_media(self, media_path, gate="gate", on_log=None):
      """Check local gate cache and saved gate folders first; otherwise run Kaggle."""
      from pathlib import Path
      from kaggle_bridge.kaggle_runner import run_plate_recognition
      from kaggle_bridge.result_cache import (
          detect_gate_media_type,
          find_gate_result,
          find_saved_gate_folder,
          sha256_file,
      )

      media_type = detect_gate_media_type(media_path)
      media_hash = sha256_file(media_path)
      cached = find_gate_result(
          media_hash, gate=gate, media_type=media_type, conf=0.25
      )
      if cached:
        if on_log:
          on_log(f"Loaded cached {gate} {media_type} result immediately.")
        return cached

      project_output_root = Path(__file__).resolve().parents[1] / "output_videos"
      folder_hit = find_saved_gate_folder(
          media_path,
          media_hash=media_hash,
          gate=gate,
          output_root=project_output_root,
      )
      if folder_hit:
        if on_log:
          saved_target = (
              folder_hit.get("video")
              or folder_hit.get("image")
              or folder_hit.get("output_dir")
          )
          on_log(f"Loaded saved {gate} result: {saved_target}")
        return folder_hit

      if on_log:
        on_log(f"Recognizing plate from {gate} {media_type}...")
      result = run_plate_recognition(
          media_path,
          gate=gate,
          use_cache=True,
          on_log=(lambda msg: self.plate_job_log.emit(str(msg)))
          if on_log is None
          else on_log,
      )
      return (
          result
          if isinstance(result, dict)
          else {"success": False, "plate": "", "image": media_path}
      )

    def _on_plate_started(self, gate: str):
        self.lbl_ready_main.setText(
            f"Processing {gate.capitalize()} Gate..."
        )
        self.lbl_ready_sub.setText(
            "Running License Plate OCR on Kaggle GPU..."
        )
        self.lbl_tx_banner.setText(
            f"◐  Detecting license plate at {gate.capitalize()} Gate via Kaggle GPU..."
        )

    
    def _start_gate_video_preview(self, gate, video_path):
        self._stop_gate_video_preview(gate)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            return False
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        interval = max(25, int(1000 / min(fps if fps > 0 else 15.0, 30.0)))
        timer = QTimer(self)
        timer.timeout.connect(lambda key=gate: self._advance_gate_video_preview(key))
        self._gate_video_caps[gate] = cap
        self._gate_video_timers[gate] = timer
        self._advance_gate_video_preview(gate)
        timer.start(interval)
        return True

    def _advance_gate_video_preview(self, gate):
        cap = self._gate_video_caps.get(gate)
        if cap is None:
            return
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            self._stop_gate_video_preview(gate)
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        target = self.entry_img_lbl if gate == "entry" else self.exit_img_lbl
        target.setPixmap(QPixmap.fromImage(image).scaled(target.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _stop_gate_video_preview(self, gate):
        timer = self._gate_video_timers.pop(gate, None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()
        cap = self._gate_video_caps.pop(gate, None)
        if cap is not None:
            cap.release()

    def _set_gate_image(self, gate: str, image_path: str):
        
        if not image_path or not os.path.isfile(image_path):
            return

        pix = QPixmap(image_path)
        if pix.isNull():
            return

        # Update the Camera View preview
        target_lbl = self.entry_img_lbl if gate == "entry" else self.exit_img_lbl
        scaled = pix.scaled(
            target_lbl.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        target_lbl.setPixmap(scaled)

        # Also update the matching Dashboard preview
        main_window = self.window()
        dashboard_labels = getattr(main_window, "dashboard_gate_labels", {})

        dashboard_lbl = dashboard_labels.get(gate)
        if dashboard_lbl is not None:
            dashboard_scaled = pix.scaled(
                dashboard_lbl.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            dashboard_lbl.setPixmap(dashboard_scaled)

    def _set_transaction_photo(self, image_path):
        """Display the latest processed vehicle photo in Current Transaction."""
        if not image_path or not os.path.isfile(image_path):
            self.lbl_tx_vehicle_photo.setPixmap(QPixmap())
            self.lbl_tx_vehicle_photo.setText("Vehicle Photo")
            return

        pix = QPixmap(image_path)

        if pix.isNull():
            self.lbl_tx_vehicle_photo.setPixmap(QPixmap())
            self.lbl_tx_vehicle_photo.setText("Photo unavailable")
            return

        scaled = pix.scaled(
            self.lbl_tx_vehicle_photo.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.lbl_tx_vehicle_photo.setText("")
        self.lbl_tx_vehicle_photo.setPixmap(scaled)

    def _save_vehicle_image(self, image_path, rec_id, gate):
        """Save a processed vehicle image permanently for its parking record."""
        if not image_path or not os.path.isfile(image_path):
            return None

        try:
            image_folder = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "vehicle_images"
            )
            os.makedirs(image_folder, exist_ok=True)

            extension = os.path.splitext(image_path)[1] or ".jpg"
            filename = f"record_{rec_id}_{gate}{extension}"
            destination = os.path.join(image_folder, filename)

            shutil.copy2(image_path, destination)
            return destination

        except Exception as exc:
            print(f"Could not save {gate} vehicle image: {exc}")
            return None
    
    def _on_plate_log(self, msg: str):
        self.lbl_ready_sub.setText(msg[-65:])

    def _on_plate_error(self, gate: str, err: str):
        self._stop_gate_video_preview(gate)
        main_window = self.window()
        stop_dashboard_preview = getattr(main_window, "_stop_dashboard_gate_video_preview", None)
        if callable(stop_dashboard_preview):
            stop_dashboard_preview(gate)
        self._plate_gate_busy[gate] = False

        if gate == "entry":
            self.btn_upload_entry.setEnabled(True)
        else:
            self.btn_upload_exit.setEnabled(True)

        self.lbl_ready_main.setText("Detection Error")
        self.lbl_ready_sub.setText(err[:80])
        self.lbl_tx_banner.setText(
            f"✗  {gate.capitalize()} Gate error: {err[:90]}"
        )

    
    def _on_plate_result(self, gate: str, res: dict):
      self._stop_gate_video_preview(gate)
      main_window = self.window()
      stop_dashboard_preview = getattr(
          main_window, "_stop_dashboard_gate_video_preview", None
      )
      if callable(stop_dashboard_preview):
        stop_dashboard_preview(gate)
      self._plate_gate_busy[gate] = False

      if gate == "entry":
        self.btn_upload_entry.setEnabled(True)
      else:
        self.btn_upload_exit.setEnabled(True)

      out_vid = res.get("video")
      out_img = res.get("image")

      if out_vid and os.path.isfile(out_vid):
        self._start_gate_video_preview(gate, out_vid)
        start_dashboard_preview = getattr(
            main_window, "_start_dashboard_gate_video_preview", None
        )
        if callable(start_dashboard_preview):
          start_dashboard_preview(gate, out_vid)
        if not out_img:
          snap_dir = os.path.join(
              os.path.dirname(os.path.abspath(__file__)),
              "output_videos",
              "plate_videos",
              gate,
          )
          os.makedirs(snap_dir, exist_ok=True)
          snap_file = os.path.join(snap_dir, f"last_{gate}_frame.jpg")
          cap_tmp = cv2.VideoCapture(out_vid)
          ok_f, frm = cap_tmp.read()
          cap_tmp.release()
          if ok_f and cv2.imwrite(snap_file, frm):
            out_img = snap_file
      elif out_img and os.path.isfile(out_img):
        self._set_gate_image(gate, out_img)

      is_video_result = bool(out_vid and os.path.isfile(out_vid))
      finished_title = (
          "Result Video Finished" if is_video_result else "Result Image Finished"
      )
      saved_path = (
          out_vid
          if is_video_result
          else (out_img if out_img and os.path.isfile(out_img) else "")
      )
      saved_note = f" | Saved: {saved_path}" if saved_path else ""

      plate = (res.get("plate") or "").strip().upper()
      if not res.get("success") or not plate:
        self.lbl_ready_main.setText(finished_title)
        self.lbl_ready_sub.setText(
            f"No plate detected{saved_note}"
            if saved_note
            else "Try another gate image"
        )
        self.lbl_tx_banner.setText(
            f"⚠  {finished_title}: no plate detected at {gate.capitalize()} Gate{saved_note}"
        )
        return

      if gate == "entry" and callable(
          getattr(self, "available_spaces_provider", None)
      ):
        available = self.available_spaces_provider()
        if available is None or available <= 0:
          message = (
              "Parking availability has not been analyzed yet."
              if available is None
              else "Parking is full; no entry record was created."
          )
          QMessageBox.warning(self, "Entry Not Recorded", message)
          self.lbl_ready_main.setText(finished_title)
          self.lbl_ready_sub.setText(f"{message}{saved_note}")
          self.lbl_tx_banner.setText(f"⚠  {finished_title}: {message}{saved_note}")
          return

      now_dt = datetime.now()
      now_full = now_dt.strftime("%b %d, %Y %I:%M:%S %p")
      now_short = now_dt.strftime("%I:%M %p")

      conn = sqlite3.connect(self.db_path)
      cur = conn.cursor()

      if gate == "entry":
        # Avoid creating duplicate active sessions for the same plate.
        cur.execute(
            "SELECT id FROM records WHERE UPPER(plate) = UPPER(?) "
            "AND exit_time IS NULL ORDER BY id DESC LIMIT 1",
            (plate,),
        )
        active_row = cur.fetchone()

        if active_row:
          conn.close()
          if out_img and os.path.isfile(out_img):
            self._set_transaction_photo(out_img)
          self.lbl_ready_main.setText(finished_title)
          self.lbl_ready_sub.setText(f"{plate} already inside{saved_note}")
          self.lbl_tx_banner.setText(
              f"⚠  {finished_title} ({plate} already inside){saved_note}"
          )
          self._load_records()
          return

        cur.execute(
            "INSERT INTO records "
            "(plate, entry_time, exit_time, duration, fee, payment_status) "
            "VALUES (?, ?, ?, ?, ?, 'UNPAID')",
            (plate, now_full, None, None, 0),
        )

        # Get the ID of this vehicle's database record.
        rec_id = cur.lastrowid

        # Save this vehicle's entry photo.
        entry_image_path = self._save_vehicle_image(out_img, rec_id, "entry")

        # Store the entry photo path in the same database record.
        cur.execute(
            "UPDATE records SET entry_image_path = ? WHERE id = ?",
            (entry_image_path, rec_id),
        )

        conn.commit()
        conn.close()
        self._set_transaction_photo(out_img)

        self.lbl_tx_plate.setText(plate)
        self.lbl_tx_entry.setText(now_full)
        self.lbl_tx_exit.setText("—")
        self.lbl_tx_dur.setText("—")
        self.lbl_tx_fee.setText("— MMK")
        self.lbl_tx_banner.setText(
            f"◐  {finished_title}: {plate} entered at {now_short}{saved_note}"
        )
        self.lbl_ready_main.setText(finished_title)
        self.lbl_ready_sub.setText(f"Plate {plate} saved{saved_note}")

      else:
        # Find the latest open entry record for this plate.
        cur.execute(
            "SELECT id, entry_time FROM records "
            "WHERE plate = ? AND exit_time IS NULL "
            "ORDER BY id DESC LIMIT 1",
            (plate,),
        )
        row = cur.fetchone()

        if row:
          rec_id, entry_str = row

          try:
            entry_dt = datetime.strptime(entry_str, "%b %d, %Y %I:%M:%S %p")
            mins = max(
                1,
                int(math.ceil((now_dt - entry_dt).total_seconds() / 60.0)),
            )
          except Exception:
            entry_str = now_full
            mins = 15

          # Fee calculation: 1,000 MMK per 15-minute block.
          blocks = max(1, math.ceil(mins / 15.0))
          fee = blocks * 1000
          dur_str = f"{mins} min"

          # Save this vehicle's exit photo using its existing record ID.
          exit_image_path = self._save_vehicle_image(out_img, rec_id, "exit")

          # Update the matching vehicle record.
          cur.execute(
              """UPDATE records
                       SET exit_time = ?,
                           duration = ?,
                           fee = ?,
                           exit_image_path = COALESCE(?, exit_image_path)
                       WHERE id = ?""",
              (now_full, dur_str, fee, exit_image_path, rec_id),
          )

          conn.commit()
          conn.close()
          self._set_transaction_photo(out_img)

          self.lbl_tx_plate.setText(plate)
          self.lbl_tx_entry.setText(entry_str)
          self.lbl_tx_exit.setText(now_full)
          self.lbl_tx_dur.setText(dur_str)
          self.lbl_tx_fee.setText(f"{fee:,} MMK")
          self.lbl_tx_banner.setText(
              f"✓  {finished_title}: exit recorded for {plate} · Fee: {fee:,} MMK{saved_note}"
          )
          self.lbl_ready_main.setText(finished_title)
          self.lbl_ready_sub.setText(
              f"{plate} · Fee: {fee:,} MMK{saved_note}"
          )

        else:
          # An exit without a matching active entry is not a valid transaction.
          conn.close()
          if out_img and os.path.isfile(out_img):
            self._set_transaction_photo(out_img)
          self.lbl_tx_plate.setText(plate)
          self.lbl_tx_entry.setText("—")
          self.lbl_tx_exit.setText("—")
          self.lbl_tx_dur.setText("—")
          self.lbl_tx_fee.setText("— MMK")
          self.lbl_tx_banner.setText(
              f"⚠  {finished_title}: no active entry record found for {plate}{saved_note}"
          )
          self.lbl_ready_main.setText(finished_title)
          self.lbl_ready_sub.setText(
              f"No active entry for {plate}{saved_note}"
          )

      self._load_records()

    def _load_records(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute("SELECT id, plate, entry_time, exit_time, duration, fee FROM records ORDER BY id DESC")
        
        rows = cur.fetchall()
        conn.close()

        self.records_table.setRowCount(0)
        for idx, (rec_id, plate, entry_t, exit_t, dur, fee) in enumerate(rows, start=1):
            r = self.records_table.rowCount()
            self.records_table.insertRow(r)

            def _short_time(t_str):
                if not t_str or t_str == "—":
                    return "—"
                try:
                    return datetime.strptime(t_str, "%b %d, %Y %I:%M:%S %p").strftime("%I:%M %p")
                except Exception:
                    return t_str

            vals = [
                str(rec_id),
                plate,
                _short_time(entry_t),
                _short_time(exit_t),
                dur or "—",
                f"{fee:,} MMK" if fee else "—",
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignCenter)
                if c == 1:
                    item.setFont(QFont("Segoe UI", 10, QFont.Bold))
                self.records_table.setItem(r, c, item)

        self.lbl_footer_count.setText(f"📊  Total Records: {len(rows)}")

    def _clear_records(self):
        reply = QMessageBox.question(
            self,
            "Clear Records",
            "Are you sure you want to delete all parking records?\n\n"
            "This will also delete their saved vehicle photos.\n"
            "The next record number will restart from 1.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        # Get saved vehicle photo paths before deleting records
        cur.execute("""
            SELECT entry_image_path, exit_image_path
            FROM records
        """)
        image_paths = {
            path
            for row in cur.fetchall()
            for path in row
            if path
        }

        # Delete all parking records
        cur.execute("DELETE FROM records")

        # Reset the AUTOINCREMENT counter
        cur.execute(
            "DELETE FROM sqlite_sequence WHERE name = 'records'"
        )

        conn.commit()
        conn.close()

        # Delete photos belonging to the deleted records
        for image_path in image_paths:
            try:
                if os.path.isfile(image_path):
                    os.remove(image_path)
            except Exception as exc:
                print(f"Could not delete vehicle image: {exc}")

        # Refresh the current records table
        self._load_records()
        self.records_cleared.emit()


class PaymentView(QWidget):
    """Payment lookup, confirmation, and printable parking receipt."""
    def __init__(self, db_path, parent=None):
        super().__init__(parent)
        self.db_path = db_path
        self.selected_record = None
        self._build_ui()
        self.load_records()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        header = ShadowCard()
        header_lay = QHBoxLayout(header)
        title_col = QVBoxLayout()
        title = QLabel("Payment & Receipt")
        title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 21px; font-weight: 800;")
        subtitle = QLabel("Find a completed parking session, accept payment, and print its receipt")
        subtitle.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header_lay.addLayout(title_col, 1)
        
        root.addWidget(header)

        # Complete parking records occupy the full top section.
        records_card = ShadowCard()
        records_lay = QVBoxLayout(records_card)
        records_lay.setContentsMargins(14, 12, 14, 12)
        records_lay.addWidget(QLabel("Completed Parking Records"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search license plate...")
        self.search.textChanged.connect(self.load_records)
        records_lay.addWidget(self.search)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Plate", "Entry", "Exit", "Amount", "Payment"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.currentCellChanged.connect(self._select_row)
        records_lay.addWidget(self.table, 1)
        

        # The live transaction and receipt are stacked vertically in a
        # compact right-side column below the records.
        self.payment_side_column = QWidget()
        self.payment_side_column.setMinimumWidth(350)
        self.payment_side_column.setMaximumWidth(700)
        self.payment_side_layout = QVBoxLayout(self.payment_side_column)
        self.payment_side_layout.setContentsMargins(0, 0, 0, 0)
        
        
        self.payment_side_layout.setSpacing(10)

        

        receipt_card = ShadowCard()
        
        receipt_lay = QVBoxLayout(receipt_card)
        receipt_lay.setContentsMargins(16, 14, 16, 14)
        receipt_lay.setSpacing(10)

        # Receipt title and See Receipt button
        receipt_header = QHBoxLayout()

        receipt_title = QLabel("Receipt Details")
        receipt_title.setStyleSheet(
            f"color: {TEXT_DARK}; font-size: 16px; font-weight: 700;"
        )

        self.see_receipt_btn = QPushButton("See Receipt")
        self.see_receipt_btn.setCursor(Qt.PointingHandCursor)
        self.see_receipt_btn.setEnabled(False)
        self.see_receipt_btn.clicked.connect(self.show_receipt)
        self.back_receipt_btn = QPushButton("← Back")
        self.back_receipt_btn.setCursor(Qt.PointingHandCursor)
        self.back_receipt_btn.clicked.connect(self.back_to_payment)
        self.back_receipt_btn.hide()

        receipt_header.addWidget(receipt_title)
        receipt_header.addStretch()
        receipt_header.addWidget(self.see_receipt_btn)
        receipt_header.addWidget(self.back_receipt_btn)

        receipt_lay.addLayout(receipt_header)

        self.receipt_preview = QTextBrowser()
        self.receipt_preview.setReadOnly(True)
        self.receipt_preview.setOpenExternalLinks(False)

        self.receipt_preview.setMinimumHeight(320)
        self.receipt_preview.setMaximumHeight(450)
        self.receipt_preview.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding
        )
        
        self.receipt_preview.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Fixed
        )
        
        self.receipt_preview.setStyleSheet("""
            QTextBrowser {
                background: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 10px;
                padding: 12px;
                color: #263445;
                font-family: 'Segoe UI';
                font-size: 12px;
            }
        """)
        self.receipt_preview.setHtml(
            "<p style='text-align:center; color:#64748B;'>"
            "Select a completed record to view its receipt."
            "</p>"
        )

        self.receipt_preview.hide()

        receipt_lay.addWidget(self.receipt_preview)
        self.method_label = QLabel("Payment Method")
        self.method_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 700;"
        )
        receipt_lay.addWidget(self.method_label)
        self.payment_method = QComboBox()
        self.payment_method.addItems(["Cash", "KPay", "WavePay", "Card", "Other"])

        self.payment_method.setStyleSheet("""
            QComboBox {
                background-color: #F1F3F5;
                color: #30343B;
                border: 1px solid #D1D5DB;
                border-radius: 8px;
                padding: 9px 12px;
                min-height: 22px;
                font-size: 13px;
            }

            QComboBox:hover {
                border: 1px solid #8B9BB4;
            }

            QComboBox:focus {
                border: 1px solid #64748B;
            }

            QComboBox QAbstractItemView {
                background-color: #F1F3F5;
                color: #30343B;
                selection-background-color: #DCE4EE;
                selection-color: #202A38;
                border: 1px solid #D1D5DB;
                outline: none;
                padding: 4px;
            }

            QComboBox QAbstractItemView::item {
                min-height: 30px;
                padding: 6px 10px;
            }

            QComboBox QAbstractItemView::item:hover {
                background-color: #E2E8F0;
                color: #202A38;
            }
        """)

        self.payment_method.setMaxVisibleItems(5)

        receipt_lay.addWidget(self.payment_method)
        self.payment_status = QLabel("Payment status: —")
        self.payment_status.setStyleSheet(f"color: {TEXT_MUTED}; font-weight: 700;")
        receipt_lay.addWidget(self.payment_status)
        action_row = QHBoxLayout()
        self.pay_btn = QPushButton("✓ Confirm Payment")

        self.pay_btn.clicked.connect(self.mark_paid)

        self.pay_btn.setStyleSheet("""
            QPushButton {
                background: #F1F5F9;
                color: #263445;
                border: 1px solid #CBD5E1;
                border-radius: 9px;
                padding: 10px;
                font-weight: 700;
            }
            QPushButton:hover {
                background: #DCFCE7;
                color: #15803D;
                border: 1px solid #86EFAC;
            }
            QPushButton:disabled {
                background: #E5E7EB;
                color: #9CA3AF;
            }
        """)

        self.print_btn = QPushButton("🖨 Print Receipt")
        self.print_btn.clicked.connect(self.print_receipt)
        self.print_btn.setStyleSheet("""
            QPushButton {
                background: #F1F5F9;
                color: #263445;
                border: 1px solid #CBD5E1;
                border-radius: 9px;
                padding: 10px;
                font-weight: 700;
            }
            QPushButton:hover {
                background: #DBEAFE;
                color: #1D4ED8;
                border: 1px solid #93C5FD;
            }
            QPushButton:disabled {
                background: #E5E7EB;
                color: #9CA3AF;
            }
        """)


        self.pay_btn.setEnabled(False)
        self.print_btn.setEnabled(False)
        action_row.addWidget(self.pay_btn)
        action_row.addWidget(self.print_btn)
        receipt_lay.addLayout(action_row)
        self.payment_side_layout.addWidget(receipt_card)
        # Two-column Payment layout
        payment_content = QHBoxLayout()
        payment_content.setSpacing(14)

# Left: Complete Parking Records
        payment_content.addWidget(records_card, 3)

# Right: Current Transaction + Receipt Details
        payment_content.addWidget(self.payment_side_column, 2)

        root.addLayout(payment_content, 1)
    
    def load_records(self):
        if not hasattr(self, "table"):
            return
        text = self.search.text().strip().upper()
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute(
            """SELECT id, plate, entry_time, exit_time, duration, fee,
                    COALESCE(payment_status, 'UNPAID'), payment_method,
                    entry_image_path, exit_image_path
                FROM records
                WHERE exit_time IS NOT NULL AND UPPER(plate) LIKE ?
                ORDER BY id DESC""",
            (f"%{text}%",)
        )

        self.rows = cur.fetchall()
        conn.close()
        self.table.setRowCount(0)
        for rec in self.rows:
            row = self.table.rowCount()
            self.table.insertRow(row)
            orig_fee, discount, final_fee, matched_event = compute_record_pricing(
                rec[5], rec[4], rec[2], rec[3]
            )
            values = [
                str(rec[0]), rec[1] or "—", rec[2] or "—", rec[3] or "—",
                f"{final_fee:,} MMK", rec[6] or "UNPAID"
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 4 and matched_event is not None:
                    pct = float(matched_event.get("discount_percent", 0.0) or 0.0)
                    tip = (
                        f"{matched_event['name']} Event ({pct:g}% off) | "
                        f"Original: {orig_fee:,} MMK | Discount: -{discount:,} MMK"
                    )
                    apply_table_price_glow(item, True, tip)
                self.table.setItem(row, col, item)

        self.selected_record = None
        self.receipt_html = ""

        self.pay_btn.setEnabled(False)
        self.see_receipt_btn.setEnabled(False)
        self.print_btn.setEnabled(False)

        self.receipt_preview.clear()
        self.receipt_preview.hide()

        self.payment_status.setText("Payment status: —")

    
    
    def _select_row(self, current_row, current_column, previous_row, previous_column):
        if current_row < 0 or current_row >= len(self.rows):
            return

        self.selected_record = self.rows[current_row]
        rec = self.selected_record

        orig_fee, discount, final_fee, matched_event = compute_record_pricing(
            rec[5], rec[4], rec[2], rec[3]
        )

        # Update ONLY the Current Transaction card.
        tx_view = getattr(self, "transaction_view", None)
        if tx_view is not None:
            # Vehicle photo: prefer Exit photo, otherwise Entry photo.
            tx_view._set_transaction_photo(rec[9] or rec[8])

            # Transaction details.
            tx_view.lbl_tx_plate.setText(str(rec[1] or "—"))
            tx_view.lbl_tx_entry.setText(str(rec[2] or "—"))
            tx_view.lbl_tx_exit.setText(str(rec[3] or "—"))
            tx_view.lbl_tx_dur.setText(str(rec[4] or "—"))
            tx_view.lbl_tx_fee.setText(f"{final_fee:,} MMK")
            set_widget_price_glow(tx_view.lbl_tx_fee, matched_event is not None)

            tx_view.lbl_tx_banner.setText(
                f"✓  Selected completed parking record: {rec[1]}"
            )

        status = (rec[6] or "UNPAID").upper()

        # Restore the saved payment method
        method = rec[7] or "Cash"
        index = self.payment_method.findText(method)
        if index >= 0:
            self.payment_method.setCurrentIndex(index)

        # Update payment status
        self.payment_status.setText(f"Payment status: {status}")

        # Prepare receipt HTML without displaying it
        self._render_receipt()

        # Restore normal payment view
        self.method_label.show()
        self.payment_method.show()
        self.payment_status.show()
        self.pay_btn.show()
        self.print_btn.show()
        self.see_receipt_btn.show()
        self.back_receipt_btn.hide()

        # Hide receipt until See Receipt is clicked
        self.receipt_preview.clear()
        self.receipt_preview.hide()

        # Enable buttons according to payment status
        self.pay_btn.setEnabled(status != "PAID")
        self.print_btn.setEnabled(status == "PAID")
        self.see_receipt_btn.setEnabled(True)

    def _render_receipt(self, dark: bool = False):
        if not self.selected_record:
            return

        rec = self.selected_record
        status = (rec[6] or "UNPAID").upper()
        method = rec[7] or "—"

        orig_fee, discount, final_fee, matched_event = compute_record_pricing(
            rec[5], rec[4], rec[2], rec[3]
        )
        amount = f"{final_fee:,} MMK"

        if dark:
            bg_color = "#1E293B"
            text_color = "#F1F5FC"
            heading_color = "#E2E8F0"
            muted_color = "#94A3B8"
            border_color = "#475569"
            amount_color = "#A5B4FC"
            discount_color = "#FBBF24"
        else:
            bg_color = "#FFFFFF"
            text_color = "#263445"
            heading_color = "#263B57"
            muted_color = "#64748B"
            border_color = "#CBD5E1"
            amount_color = "#5147C9"
            discount_color = "#B45309"

        discount_rows_html = ""
        wish_html = ""
        if matched_event is not None:
            pct = float(matched_event.get("discount_percent", 0.0) or 0.0)
            discount_rows_html = f"""
                <tr>
                    <td><b>Original Fee</b></td>
                    <td align="right">{orig_fee:,} MMK</td>
                </tr>
                <tr>
                    <td style="color:{discount_color};"><b>Event Discount ({matched_event['name']} · {pct:g}%)</b></td>
                    <td align="right" style="color:{discount_color};"><b>-{discount:,} MMK</b></td>
                </tr>
            """
            wish_html = (
                f"<p style='color:{discount_color}; font-weight:bold; margin-top:8px;'>"
                f"🎉 {get_event_wish(matched_event['name'])}"
                f"</p>"
            )

        receipt_html = f"""
        <html>
        <head>
        <style>
            body {{
                font-family: Arial, sans-serif;
                background-color: {bg_color};
                color: {text_color};
                font-size: 12px;
                margin: 15px;
            }}
            h2 {{
                text-align: center;
                color: {heading_color};
                margin-bottom: 4px;
            }}
            .subtitle {{
                text-align: center;
                color: {muted_color};
                margin-top: 0;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
            }}
            td {{
                padding: 9px 4px;
                border-bottom: 1px dashed {border_color};
                color: {text_color};
            }}
            .amount {{
                font-size: 19px;
                font-weight: bold;
                color: {amount_color};
            }}
            .thankyou {{
                text-align: center;
                margin-top: 25px;
                color: {text_color};
            }}
        </style>
        </head>

        <body>

            <h2>MYANMAR SMART CAR PARKING</h2>
            <p class="subtitle">PARKING PAYMENT RECEIPT</p>

            <hr>

            <table>
                <tr>
                    <td><b>Receipt No.</b></td>
                    <td align="right">#{rec[0]}</td>
                </tr>
                <tr>
                    <td><b>Vehicle Plate</b></td>
                    <td align="right"><b>{rec[1]}</b></td>
                </tr>
                <tr>
                    <td><b>Entry Time</b></td>
                    <td align="right">{rec[2]}</td>
                </tr>
                <tr>
                    <td><b>Exit Time</b></td>
                    <td align="right">{rec[3] or '—'}</td>
                </tr>
                <tr>
                    <td><b>Parking Duration</b></td>
                    <td align="right">{rec[4] or '—'}</td>
                </tr>
            </table>

            <hr>

            <table>
                {discount_rows_html}
                <tr>
                    <td><b>TOTAL AMOUNT</b></td>
                    <td align="right" class="amount">{amount}</td>
                </tr>
                <tr>
                    <td><b>Payment Method</b></td>
                    <td align="right">{method}</td>
                </tr>
                <tr>
                    <td><b>Payment Status</b></td>
                    <td align="right"><b>{status}</b></td>
                </tr>
            </table>

            <hr>

            <div class="thankyou">
                <h2>Thank You!</h2>
                <p>Thank you for parking with us.</p>
                <p>Please visit us again.</p>
                {wish_html}
            </div>

        </body>
        </html>
        """

        self.receipt_html = receipt_html

    
    def show_receipt(self):
        if not self.selected_record:
            return

        win = self.window()
        is_dark = bool(getattr(win, "night_mode", False))
        self._render_receipt(dark=is_dark)

        self.receipt_preview.setHtml(self.receipt_html)
        self.receipt_preview.show()

        # Hide payment controls
        self.method_label.hide()
        self.payment_method.hide()
        self.payment_status.hide()
        self.pay_btn.hide()
        self.print_btn.hide()
        self.see_receipt_btn.hide()

        # Show Back button
        self.back_receipt_btn.show()

    def back_to_payment(self):
        # Hide receipt
        self.receipt_preview.hide()
        self.receipt_preview.clear()

        # Restore payment controls
        self.method_label.show()
        self.payment_method.show()
        self.payment_status.show()
        self.see_receipt_btn.show()
        self.back_receipt_btn.hide()

        # Restore buttons according to payment status
        status = (self.selected_record[6] or "UNPAID").upper()

        self.pay_btn.show()
        self.print_btn.show()

        self.pay_btn.setEnabled(status != "PAID")
        self.print_btn.setEnabled(status == "PAID")

    def _show_payment_message(self, icon, title, message):
        box = QMessageBox(self)
        box.setIcon(icon)
        box.setWindowTitle(title)
        box.setText(message)
        box.setStyleSheet("""
            QMessageBox {
                background-color: #F1F3F5;
            }

            QMessageBox QLabel {
                color: #30343B;
                font-size: 13px;
                background-color: transparent;
            }

            QMessageBox QPushButton {
                background-color: #E2E8F0;
                color: #30343B;
                border: 1px solid #CBD5E1;
                border-radius: 7px;
                padding: 7px 22px;
                min-width: 75px;
            }

            QMessageBox QPushButton:hover {
                background-color: #D1DCE8;
            }

            QMessageBox QPushButton:pressed {
                background-color: #C2CEDB;
            }
        """)
        box.exec()

    def mark_paid(self):
        if not self.selected_record:
            self._show_payment_message(
                QMessageBox.Warning,
                "Payment",
                "Please select a parking record first."
            )
            return

        rec_id = self.selected_record[0]
        status = (self.selected_record[6] or "UNPAID").upper()

        if status == "PAID":
            self._show_payment_message(
                QMessageBox.Information,
                "Payment",
                "This record has already been paid."
            )
            return

        method = self.payment_method.currentText()

        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    """
                    UPDATE records
                    SET payment_status = 'PAID',
                        payment_method = ?
                    WHERE id = ?
                    """,
                    (method, rec_id)
                )

                if cur.rowcount == 0:
                    self._show_payment_message(
                        QMessageBox.Warning,
                        "Payment",
                        "The selected record was not found."
                    )
                    return

            # Refresh the table from SQLite
            self.load_records()

            # Find the updated record
            for row_index, row in enumerate(self.rows):
                if row[0] == rec_id:
                    self.table.selectRow(row_index)
                    self._select_row(row_index, 0, -1, -1)
                    break

            self._show_payment_message(
                QMessageBox.Information,
                "Payment",
                "Payment recorded successfully!"
            )

        except Exception as exc:
            QMessageBox.critical(
                self, "Payment Error", f"Could not record payment:\n{exc}"
            )

    def print_receipt(self):
        if not self.selected_record:
            return

        if not getattr(self, "receipt_html", ""):
            QMessageBox.warning(
                self, "Receipt", "Please click See Receipt first."
            )
            return

        printer = QPrinter(QPrinter.HighResolution)
        dialog = QPrintDialog(printer, self)

        if dialog.exec() != QPrintDialog.Accepted:
            return

        document = QTextDocument()
        document.setHtml(self.receipt_html)
        document.print_(printer)

class EventView(QWidget):
    """Dedicated view for configuring event name, duration, banner colors/design, and live preview."""
    event_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._bg_color = EVENT_DESIGNS["Festive Gradient"]["bg"]
        self._text_color = EVENT_DESIGNS["Festive Gradient"]["text"]
        self._border_color = EVENT_DESIGNS["Festive Gradient"]["border"]
        self._build_ui()
        self.refresh_view()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        self.event_banner = EventBanner(self)
        root.addWidget(self.event_banner)

        header = ShadowCard()
        header_lay = QHBoxLayout(header)
        title_col = QVBoxLayout()
        title = QLabel("🎉  Event & Discount Settings")
        title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 21px; font-weight: 800;")
        subtitle = QLabel("Set an event window, customize the top banner design and colors, and preview how it looks")
        subtitle.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header_lay.addLayout(title_col, 1)
        root.addWidget(header)

        form_card = ShadowCard()
        form_lay = QGridLayout(form_card)
        form_lay.setContentsMargins(16, 14, 16, 14)
        form_lay.setHorizontalSpacing(10)
        form_lay.setVerticalSpacing(12)

        form_lay.addWidget(QLabel("Event Name"), 0, 0)
        self.event_name_input = QLineEdit()
        self.event_name_input.setPlaceholderText("e.g., Halloween, Christmas, New Year")
        self.event_name_input.textChanged.connect(self._update_preview)
        form_lay.addWidget(self.event_name_input, 0, 1, 1, 2)

        form_lay.addWidget(QLabel("Duration"), 0, 3)
        self.event_dur_input = QLineEdit()
        self.event_dur_input.setPlaceholderText("e.g., 1, 2, 24")
        self.event_dur_input.textChanged.connect(self._update_preview)
        form_lay.addWidget(self.event_dur_input, 0, 4)

        self.event_unit_combo = QComboBox()
        self.event_unit_combo.addItems(["Hours", "Days"])
        self.event_unit_combo.currentTextChanged.connect(self._update_preview)
        form_lay.addWidget(self.event_unit_combo, 0, 5)

        form_lay.addWidget(QLabel("Discount (%)"), 0, 6)
        self.event_disc_input = QLineEdit()
        self.event_disc_input.setPlaceholderText("Optional: e.g., 20")
        self.event_disc_input.setText("0")
        self.event_disc_input.setFixedWidth(95)
        self.event_disc_input.textChanged.connect(self._update_preview)
        form_lay.addWidget(self.event_disc_input, 0, 7)

        form_lay.addWidget(QLabel("Banner Design"), 1, 0)
        self.design_combo = QComboBox()
        self.design_combo.addItems(list(EVENT_DESIGNS.keys()))
        self.design_combo.currentTextChanged.connect(self._apply_design_preset)
        form_lay.addWidget(self.design_combo, 1, 1)

        self.btn_pick_bg = QPushButton("🎨 Banner BG Color")
        self.btn_pick_bg.setCursor(Qt.PointingHandCursor)
        self.btn_pick_bg.clicked.connect(self._choose_bg_color)
        form_lay.addWidget(self.btn_pick_bg, 1, 2)

        self.btn_pick_text = QPushButton("🔤 Text Color")
        self.btn_pick_text.setCursor(Qt.PointingHandCursor)
        self.btn_pick_text.clicked.connect(self._choose_text_color)
        form_lay.addWidget(self.btn_pick_text, 1, 3)

        self.btn_start_event = QPushButton("✨ Activate Event")
        self.btn_start_event.setCursor(Qt.PointingHandCursor)
        self.btn_start_event.setStyleSheet("""
            QPushButton {
                background: #FEF3C7;
                color: #92400E;
                border: 1px solid #F59E0B;
                border-radius: 8px;
                padding: 8px 14px;
                font-weight: 700;
            }
            QPushButton:hover { background: #FDE68A; }
        """)
        self.btn_start_event.clicked.connect(self._activate_event)
        form_lay.addWidget(self.btn_start_event, 1, 4)

        self.btn_stop_event = QPushButton("End Event Now")
        self.btn_stop_event.setCursor(Qt.PointingHandCursor)
        self.btn_stop_event.clicked.connect(self._deactivate_event)
        form_lay.addWidget(self.btn_stop_event, 1, 5, 1, 3)

        root.addWidget(form_card)

        preview_card = ShadowCard()
        preview_lay = QVBoxLayout(preview_card)
        preview_lay.setContentsMargins(16, 14, 16, 14)
        preview_lay.setSpacing(10)

        preview_title = QLabel("Live Banner & Status Preview")
        preview_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;")
        preview_lay.addWidget(preview_title)

        self.preview_banner = QFrame()
        self.preview_banner.setMinimumHeight(42)
        pb_lay = QHBoxLayout(self.preview_banner)
        pb_lay.setContentsMargins(14, 8, 14, 8)
        self.lbl_preview_text = QLabel("", self.preview_banner)
        self.lbl_preview_text.setStyleSheet("font-size: 12px; font-weight: 800; background: transparent;")
        pb_lay.addWidget(self.lbl_preview_text, 1)
        preview_lay.addWidget(self.preview_banner)

        self.lbl_active_info = QLabel("No active event right now — normal pricing (1,000 MMK / 15 min) is active.")
        self.lbl_active_info.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; font-weight: 600;")
        preview_lay.addWidget(self.lbl_active_info)

        root.addWidget(preview_card)
        root.addStretch(1)
        self._apply_design_preset(self.design_combo.currentText())

    def _apply_design_preset(self, preset_name):
        preset = EVENT_DESIGNS.get(preset_name, EVENT_DESIGNS["Festive Gradient"])
        self._bg_color = preset["bg"]
        self._border_color = preset["border"]
        self._text_color = preset["text"]
        self._update_preview()

    def _choose_bg_color(self):
        initial = QColor(self._bg_color if self._bg_color.startswith("#") else "#FEF3C7")
        chosen = QColorDialog.getColor(initial, self, "Choose Banner Background Color")
        if chosen.isValid():
            self._bg_color = chosen.name()
            self._update_preview()

    def _choose_text_color(self):
        chosen = QColorDialog.getColor(QColor(self._text_color), self, "Choose Banner Text Color")
        if chosen.isValid():
            self._text_color = chosen.name()
            self._update_preview()

    def _update_preview(self):
        ev_name = (self.event_name_input.text().strip() or "EVENT").upper()
        dur_txt = self.event_dur_input.text().strip() or "1"
        unit_txt = self.event_unit_combo.currentText().lower()
        try:
            disc_val = float((self.event_disc_input.text() or "0").strip() or "0")
        except ValueError:
            disc_val = 0.0

        disc_label = f"{disc_val:g}% Discount" if disc_val > 0 else "No Discount"
        self.preview_banner.setStyleSheet(f"""
            QFrame {{
                background: {self._bg_color};
                border: 1px solid {self._border_color};
                border-radius: 12px;
            }}
        """)
        self.lbl_preview_text.setStyleSheet(
            f"color: {self._text_color}; font-size: 12px; font-weight: 800; background: transparent;"
        )
        self.lbl_preview_text.setText(
            f"🎉  {ev_name} EVENT ACTIVE  —  {disc_label} ({dur_txt} {unit_txt})"
        )

    def _activate_event(self):
        name = self.event_name_input.text().strip()
        raw_dur = self.event_dur_input.text().strip()
        raw_disc = (self.event_disc_input.text() or "0").strip()
        unit = self.event_unit_combo.currentText().lower()
        try:
            dur_val = float(raw_dur)
            disc_val = float(raw_disc or "0")
            saved = save_event_window(
                name,
                dur_val,
                unit,
                discount_percent=disc_val,
                banner_bg=self._bg_color,
                banner_text=self._text_color,
                banner_border=self._border_color,
                design=self.design_combo.currentText(),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Event Discount", str(exc))
            return

        self.refresh_view()
        self.event_changed.emit()
        end_dt = datetime.fromisoformat(saved["end_timestamp"])
        QMessageBox.information(
            self,
            "Event Activated",
            f"'{saved['name']}' is active until {end_dt.strftime('%b %d, %Y %I:%M %p')}.",
        )

    def _deactivate_event(self):
        end_active_event_now()
        self.refresh_view()
        self.event_changed.emit()
        QMessageBox.information(self, "Event Ended", "Active event ended. Pricing returned to normal.")

    def refresh_view(self):
        self.event_banner.refresh_event()
        ev = get_active_event()
        if ev:
            until_str = ev["end_dt"].strftime("%b %d, %Y %I:%M %p")
            pct = float(ev.get("discount_percent", 0.0) or 0.0)
            disc_text = f"{pct:g}% discount" if pct > 0 else "0% discount (no fee reduction)"
            self.lbl_active_info.setText(
                f"Active Event: {ev['name']} (until {until_str}) — {disc_text} & glow are active."
            )
        else:
            self.lbl_active_info.setText(
                "No active event right now — normal pricing (1,000 MMK / 15 min) is active."
            )
        self._update_preview()


class AboutSystemGraphWidget(QWidget):
  """Draws a clean system pipeline flow + MMK fee scaling chart on the About page."""

  def __init__(self, parent=None):
    super().__init__(parent)
    self.setMinimumHeight(230)

  def paintEvent(self, event):
    p = QPainter(self)
    p.setRenderHint(QPainter.Antialiasing)
    w, h = self.width(), self.height()

    # Background panel
    p.setPen(QPen(QColor("#CBD5E1"), 1))
    p.setBrush(QColor("#F8FAFC"))
    p.drawRoundedRect(1, 1, w - 2, h - 2, 12, 12)

    mid_x = int(w * 0.54)

    # ── Left side: 5-Stage System Architecture Flow ──
    p.setPen(QColor("#0F172A"))
    f_title = QFont(self.font())
    f_title.setPointSize(10)
    f_title.setBold(True)
    p.setFont(f_title)
    p.drawText(16, 26, "End-to-End System Pipeline")

    stages = [
        (
            "1. Entry Gate Camera",
            "YOLO + OCR reads plate & logs entry_time",
            "#2563EB",
        ),
        (
            "2. Parking Lot Vision",
            "Polygon ROI segmentation counts free bays",
            "#0D9488",
        ),
        (
            "3. Smart Local Cache",
            "SHA-256 index reuses processed videos/images",
            "#7C3AED",
        ),
        (
            "4. Exit Gate Matching",
            "Matches active plate & calculates 15-min blocks",
            "#D97706",
        ),
        (
            "5. Payment & Receipt",
            "Applies event discount & prints MMK receipt",
            "#16A34A",
        ),
    ]

    f_step = QFont(self.font())
    f_step.setPointSize(9)
    f_step.setBold(True)
    f_desc = QFont(self.font())
    f_desc.setPointSize(8)

    box_x = 18
    box_w = max(180, mid_x - 36)
    y = 38
    step_h = 31
    gap = 6
    for idx, (title, desc, color_hex) in enumerate(stages):
      c = QColor(color_hex)
      bg = QColor(c)
      bg.setAlpha(22)
      p.setPen(QPen(c, 1.3))
      p.setBrush(bg)
      p.drawRoundedRect(box_x, y, box_w, step_h, 8, 8)

      p.setPen(c)
      p.setFont(f_step)
      p.drawText(box_x + 10, y + 13, title)

      p.setPen(QColor("#475569"))
      p.setFont(f_desc)
      p.drawText(box_x + 10, y + 25, desc)

      if idx < len(stages) - 1:
        ax = box_x + box_w // 2
        p.setPen(QPen(QColor("#94A3B8"), 1.5))
        p.drawLine(ax, y + step_h, ax, y + step_h + gap)
      y += step_h + gap

    # Divider line
    p.setPen(QPen(QColor("#E2E8F0"), 1))
    p.drawLine(mid_x, 14, mid_x, h - 14)

    # ── Right side: Parking Fee Rate Chart (1,000 MMK / 15 min) ──
    gx = mid_x + 18
    gw = max(160, w - gx - 18)
    p.setPen(QColor("#0F172A"))
    p.setFont(f_title)
    p.drawText(gx, 26, "Parking Tariff Curve (1,000 MMK / 15m)")

    plot_x = gx + 36
    plot_y = 44
    plot_w = max(100, gw - 48)
    plot_h = h - 82

    # Grid & Y labels
    p.setFont(f_desc)
    for step_i in range(5):
      yy = plot_y + plot_h - int((step_i / 4.0) * plot_h)
      p.setPen(QPen(QColor("#E2E8F0"), 1, Qt.DashLine))
      p.drawLine(plot_x, yy, plot_x + plot_w, yy)
      p.setPen(QColor("#64748B"))
      p.drawText(gx, yy + 4, f"{step_i * 2}k")

    # Axes
    p.setPen(QPen(QColor("#64748B"), 1.5))
    p.drawLine(plot_x, plot_y, plot_x, plot_y + plot_h)
    p.drawLine(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h)

    # Bars for 15m, 30m, 45m, 60m, 90m, 120m
    durations = [
        ("15m", 1000),
        ("30m", 2000),
        ("45m", 3000),
        ("60m", 4000),
        ("90m", 6000),
        ("120m", 8000),
    ]
    n = len(durations)
    slot_w = plot_w / max(1, n)
    bar_w = max(12, int(slot_w * 0.55))

    for i, (lbl, fee) in enumerate(durations):
      bx = int(plot_x + i * slot_w + (slot_w - bar_w) / 2)
      bh = int((fee / 8000.0) * plot_h)
      by = plot_y + plot_h - bh

      p.setPen(Qt.NoPen)
      p.setBrush(QColor("#2563EB"))
      p.drawRoundedRect(bx, by, bar_w, bh, 4, 4)

      p.setPen(QColor("#1E293B"))
      p.drawText(bx - 2, by - 4, f"{fee // 1000}k")
      p.setPen(QColor("#64748B"))
      p.drawText(bx, plot_y + plot_h + 15, lbl)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Myanmar Smart Car Parking System")
        self.resize(1600, 900)
        self.night_mode = False
        self.setMinimumSize(320, 480)
        self.setStyleSheet(f"""
            QMainWindow {{ background: {BG_APP}; color: {TEXT_DARK}; font-family: 'Segoe UI', Inter, Arial, sans-serif; }}
            QWidget {{ color: {TEXT_DARK}; }}
            QLabel {{ background: transparent; }}
            QLineEdit {{ background: #F8FAFC; color: {TEXT_DARK}; border: 1px solid #DCE3EC; border-radius: 9px; padding: 9px 11px; font-size: 12px; selection-background-color: {BLUE_ACCENT}; }}
            QLineEdit:focus {{ background: rgba(255,255,255,248); border: 1px solid #8298F2; }}
            QComboBox {{ background: #F8FAFC; color: {TEXT_DARK}; border: 1px solid #DCE3EC; border-radius: 9px; padding: 8px 10px; }}
            QPushButton {{ background: #FFFFFF; color: {TEXT_DARK}; border: 1px solid #D8E1EC; border-radius: 9px; padding: 8px 12px; font-weight: 600; font-size: 12px; }}
            QPushButton:hover {{ background: rgba(255,255,255,245); border-color: #B9C8F4; }}
            QPushButton:pressed {{ background: #E8EDFF; }}
            QPushButton#btn_start {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #18B978, stop:1 #07875E); color: green; border: 1px solid rgba(255,255,255,115); border-bottom: 3px solid #04724F; border-radius: 12px; font-size: 13px; font-weight: 700; padding: 10px 17px; }}
            QPushButton#btn_start:hover {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #20C983, stop:1 #07966A); }}
            QPushButton#btn_start:pressed {{ background: #04724F; border-bottom-width: 1px; border: 1px solid rgba(255,255,255,115); border-bottom: 3px solid #04724F; border-radius: 12px; font-size: 13px; font-weight: 700; padding: 10px 17px;}}
            QPushButton#btn_start:disabled {{ 
                background: #A7E3C4; 
                color: #2F6B52; 
                border: 1px solid #79C9A4; 
                border-bottom: 3px solid #5FAE89; 
                border-radius: 12px; 
                font-size: 13px; 
                font-weight: 700; 
                padding: 10px 17px; 
            }}
            QPushButton#btn_stop {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #F05260, stop:1 #CF2F43); color: red; border: 1px solid rgba(255,255,255,130); border-bottom: 3px solid #A91F34; border-radius: 12px; font-size: 13px; font-weight: 700; padding: 10px 17px; }}
            QPushButton#btn_stop:hover {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #FA6470, stop:1 #DF354B); }}
            QPushButton#btn_stop:pressed {{ background: #AE2438; border-bottom-width: 1px; border: 1px solid rgba(255,255,255,130); border-bottom: 3px solid #A91F34; border-radius: 12px; font-size: 13px; font-weight: 700; padding: 10px 17px;}}
            QPushButton#btn_stop:disabled {{ 
                background: #F5B5BB; 
                color: #7A2A35; 
                border: 1px solid #E3929B; 
                border-bottom: 3px solid #D47C86; 
                border-radius: 12px; 
                font-size: 13px; 
                font-weight: 700; 
                padding: 10px 17px; 
            }}
            QPushButton#btn_reset {{ background: rgba(255,255,255,218); color: {BLUE_ACCENT}; border: 1px solid rgba(130,152,242,130); border-bottom: 2px solid rgba(91,116,219,100); border-radius: 11px; font-size: 13px; font-weight: 700; padding: 9px 15px; }}
            QPushButton#btn_reset:hover {{ background: #EEF2FF; }}
            QPushButton#mode_btn {{ background: rgba(255,255,255,170); color: {TEXT_MUTED}; border: 1px solid rgba(255,255,255,235); border-radius: 9px; padding: 8px 11px; font-weight: 600; }}
            QPushButton#mode_btn:checked {{ background: #E9EDFF; color: {BLUE_ACCENT}; border: 1px solid #AEBBFA; }}
            QPushButton#btn_theme {{ background: rgba(255,255,255,210); color: {BLUE_ACCENT}; border: 1px solid rgba(255,255,255,240); border-bottom: 2px solid rgba(91,116,219,100); border-radius: 11px; padding: 8px 12px; font-weight: 700; }}
            QPushButton#btn_theme:hover {{ background: rgba(255,255,255,248); border-color: #AEBBFA; }}
            QPushButton#btn_roi {{ background: #FFFFFF; border: 1px solid #DCE5F0; border-radius: 9px; padding: 6px 10px; font-size: 12px; }}
            QPushButton#btn_assign {{ background: {GREEN_BG}; color: {GREEN_ACCENT}; border: 1px solid #A7F3D0; border-radius: 9px; padding: 6px 10px; font-size: 12px; }}
            QPushButton#btn_finish_roi {{ background: {BLUE_ACCENT}; color: blue; border: 1px solid {BLUE_ACCENT}; border-bottom: 3px solid #1E40AF; border-radius: 9px; padding: 6px 11px; font-size: 12px;font-weight: 600; }}
            QPushButton#btn_finish_roi:hover {{ background: #2563EB; border-color: #2563EB; }}
            QPushButton#btn_finish_roi:disabled {{ background: #D0E2FF; color: #4A6FA5; border: 1px solid #B0C8F0; border-bottom: 3px solid #B0C8F0; border-radius: 9px; padding: 6px 11px;font-size: 12px; font-weight: 600; }}
            QPushButton#btn_clear_roi {{ background: {RED_BG}; color: {RED_ACCENT}; border: 1px solid #FECACA; border-radius: 9px; padding: 6px 10px; font-size: 12px; }}
            QSlider::groove:horizontal {{ height: 5px; background: #E2E8F0; border-radius: 3px; }}
            QSlider::handle:horizontal {{ background: {BLUE_ACCENT}; border: 2px solid white; width: 16px; height: 16px; margin: -7px 0; border-radius: 9px; }}
            QSlider::sub-page:horizontal {{ background: {BLUE_ACCENT}; border-radius: 3px; }}
            QTableWidget {{ background: #FFFFFF; alternate-background-color: #F7F9FC; color: {TEXT_DARK}; border: none; font-size: 12px; outline: none; }}
            QHeaderView::section {{ background: #F0F4F9; color: #52627A; border: none; border-bottom: 1px solid #DCE4EC; padding: 9px; font-weight: 700; font-size: 11px; }}
            QTableWidget::item {{ padding: 7px; border-bottom: 1px solid rgba(220,228,242,180); }}
            QTableWidget::item:selected {{ background: {BLUE_BG}; color: {BLUE_ACCENT}; }}
            QScrollArea {{ border: none; background: transparent; }}
            QScrollBar:vertical {{ width: 8px; background: transparent; margin: 2px; }}
            QScrollBar::handle:vertical {{ background: #C7D2E1; border-radius: 4px; min-height: 22px; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
            QScrollBar:horizontal {{ height: 0px; background: transparent; }}
            QCheckBox {{ color: {TEXT_DARK}; spacing: 7px; font-size: 12px; font-weight: 600; }}
            QCheckBox::indicator {{ width: 17px; height: 17px; border-radius: 5px; border: 1px solid #B7C4D9; background: rgba(255,255,255,225); }}
            QCheckBox::indicator:hover {{ border-color: {BLUE_ACCENT}; }}
            QCheckBox::indicator:checked {{ background: {BLUE_ACCENT}; border: 1px solid {BLUE_ACCENT}; }}

            QMessageBox {{
                background-color: #F8FAFC;
                color: #1E293B;
            }}

            QMessageBox QLabel {{
                background-color: transparent;
                color: #1E293B;
                font-size: 13px;
            }}

            QMessageBox QPushButton {{
                background-color: #FFFFFF;
                color: #1E293B;
                border: 1px solid #CBD5E1;
                border-radius: 8px;
                padding: 8px 20px;
                min-width: 65px;
                font-weight: 600;
            }}

            QMessageBox QPushButton:hover {{
                background-color: #E2E8F0;
                border: 1px solid #94A3B8;
            }}

            QMessageBox QPushButton:pressed {{
                background-color: #CBD5E1;
            }}
        
        """)

        self.model = None
        self.is_playing = False
        self.cap = None
        self.model_path = ""
        self.input_path = ""
        self.mode = "image"
        self.compute_mode = "offline"
        self._cloud_stop_requested = False
        self._cloud_playing = False
        self._last_cloud_result = None
        
        self.slot_registry = []
        self.next_id = 1
        self.mapping_initialized = False
        self.latest_parking_data = []
        self._frame_times = []
        self._last_update_time = 0
        self._last_slow_update = 0

        self._cam_target_size = None
        self._locked_cam_size = None
        self._cam_pixmap = None

        self.drawing_roi = False
        self.current_points = []
        self.pending_roi_pts = None
        self.active_rois = []
        self._orig_frame_size = (0, 0)
        self._display_img_rect = QRect() 
        self.map_maximized = False

        self._ui_queue = []
        self.dashboard_gate_video_caps = {}
        self.dashboard_gate_video_timers = {}
        self._latest_frame = None          
        self._latest_frame_data = None
        
        self._lock = threading.Lock()
        
        self._timer = QTimer()
        self._timer.timeout.connect(self._drain_ui_queue)
        self._timer.start(16)
        self._camera_view_timer = QTimer(self)
        self._camera_view_timer.timeout.connect(self._update_camera_view_preview)
        self._camera_view_timer.start(100)
        self._records_refresh_timer = QTimer(self)
        self._records_refresh_timer.timeout.connect(self._load_dashboard_records)
        self._records_refresh_timer.start(30000)

        self._build_ui()
        self._day_global_stylesheet = self.styleSheet()
        self._day_local_stylesheets = {
            widget: widget.styleSheet()
            for widget in self.findChildren(QWidget)
            if widget.styleSheet()
        }
        self.setFocusPolicy(Qt.StrongFocus)
        self.keyPressEvent = self._on_key

    def _night_style(self, stylesheet):
        """Transform saved day-mode widget styles into a readable night theme."""
        replacements = {
            BG_APP: "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #111827, stop:0.52 #17233A, stop:1 #102C32)",
            "rgba(255,255,255,248)": "rgba(25,36,54,245)",
            "rgba(255,255,255,246)": "rgba(48,63,85,240)",
            "rgba(255,255,255,245)": "rgba(148,163,184,92)",
            "rgba(255,255,255,235)": "rgba(51,65,85,205)",
            "rgba(255,255,255,232)": "rgba(44,59,81,232)",
            "rgba(255,255,255,224)": "rgba(37,50,70,224)",
            "rgba(255,255,255,218)": "rgba(37,50,70,222)",
            "rgba(255,255,255,210)": "rgba(37,50,70,220)",
            "rgba(255,255,255,198)": "rgba(37,50,70,210)",
            "rgba(255,255,255,190)": "rgba(148,163,184,70)",
            "rgba(255,255,255,184)": "rgba(30,41,59,220)",
            "rgba(255,255,255,170)": "rgba(35,49,71,190)",
            "rgba(255,255,255,100)": "rgba(20,30,48,175)",
            "rgba(239,246,255,184)": "rgba(30,41,59,225)",
            "rgba(239,244,255,135)": "rgba(38,52,76,160)",
            "rgba(233,239,255,220)": "rgba(42,56,80,240)",
            "rgba(220,228,242,180)": "rgba(81,97,122,150)",
            "rgba(255,255,255,225)": "rgba(37,50,70,220)",
            "#14213D": "#E8EEF8",
            "#243247": "#F1F5FC",
            "#334155": "#E5EDF9",
            "#52627D": "#B8C7DC",
            "#1E2D45": "#101D33",
            "#8FA3BF": "#AFC3E0",
            "#E1E7EF": "#3A5F89",
            "#D8E1EC": "#3A587D",
            "#DCE3EC": "#3A587D",
            "#64748B": "#B1BDD0",
            "#3B5BDB": "#9AAEFF",
            "#EEF2FF": "#293754",
            "#059669": "#34D399",
            "#ECFDF5": "#17382F",
            "#DC3C4A": "#FB7185",
            "#FEF2F2": "#40242B",
            "#D97706": "#FBBF24",
            "#FFFFFF": "#1E293B",
            "#F8FAFC": "#1B2940",
            "#F1F5F9": "#26344D",
            "#E2E8F0": "#36445E",
            "#DCE5F0": "#36445E",
            "#D5DFEF": "#43516D",
            "#D6E0EF": "#43516D",
            "#DCE4F2": "#36445E",
            "#B7C4D9": "#60718C",
            "#C7D2E1": "#53627B",
            "#E9EDFF": "#293754",
            "#E8EDFF": "#293754",
            "#B9C8F4": "#6577B7",
            "#8298F2": "#91A5FF",
            "#50617E": "#B1BDD0",
            "#EEF3FF": "#26344D",
            "#A7F3D0": "#285842",
            "#FECACA": "#65333C",
            "#BFDBFE": "#344668",
            "#F5F3FF": "#342D50",
            "#FFFBEB": "#44361C",
        }
        for day, night in sorted(replacements.items(), key=lambda pair: len(pair[0]), reverse=True):
            stylesheet = stylesheet.replace(day, night)
        return stylesheet

    def _map_palette(self):
        if self.night_mode:
            return {
                "background": "#131D2F", "gradient_start": "#0F172A",
                "gradient_mid": "#17233A", "gradient_end": "#102C32",
                "heading": "#CBD5E1",
                "empty": "#16A36A", "empty_border": "#34D399",
                "occupied": "#C83F52", "occupied_border": "#FB7185",
                "label": "#FFFFFF", "muted": "#9AA9BE",
            }
        return {
            "background": "#F1F4F8", "gradient_start": "#EAF1F8",
            "gradient_mid": "#F4F6FA", "gradient_end": "#E7EEF7",
            "heading": "#334155",
            "empty": "#24B879", "empty_border": "#07875E",
            "occupied": "#EF5966", "occupied_border": "#CC3448",
            "label": "#FFFFFF", "muted": "#64748B",
        }

    def _show_empty_map(self, message="Parking layout appears after inference"):
        if not hasattr(self, "map_label") or not hasattr(self, "map_scroll"):
            return
        palette = self._map_palette()
        width = max(180, self.map_scroll.viewport().width() - 8)
        height = max(140, self.map_scroll.viewport().height() - 8)
        pixmap = QPixmap(width, height)
        painter = QPainter(pixmap)
        gradient = QLinearGradient(0, 0, width, height)
        gradient.setColorAt(0.0, QColor(palette["gradient_start"]))
        gradient.setColorAt(0.52, QColor(palette["gradient_mid"]))
        gradient.setColorAt(1.0, QColor(palette["gradient_end"]))
        painter.fillRect(0, 0, width, height, gradient)
        grid_color = QColor(76, 103, 145, 28 if not self.night_mode else 20)
        painter.setPen(QPen(grid_color, 1))
        for y in range(14, height, 28):
            for x in range(14, width, 28):
                painter.drawPoint(x, y)
        painter.setPen(QColor(palette["muted"]))
        painter.setFont(QFont("Segoe UI", 10))
        painter.drawText(QRect(16, 12, width - 32, height - 24), Qt.AlignCenter, message)
        painter.end()
        self.map_label.setFixedSize(width, height)
        self.map_label.setPixmap(pixmap)

    def _apply_live_placeholder_theme(self):
        if not hasattr(self, "cam_label"):
            return
        if self.night_mode:
            background = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #111827, stop:1 #1B2940)"
            foreground = "#B1BDD0"
            border = "#334155"
        else:
            background = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #EAF0F6, stop:0.55 #F4F6F9, stop:1 #E7EEF6)"
            foreground = "#52627D"
            border = "rgba(255,255,255,220)"
        self.cam_label.setStyleSheet(
            f"background: {background}; color: {foreground}; border: 1px solid {border}; "
            "border-radius: 14px; font-size: 14px; font-weight: 600;"
        )

    def _apply_card_shadows(self):
        for card in self.findChildren(QFrame, "surfaceCard"):
            effect = card.graphicsEffect()
            if not isinstance(effect, QGraphicsDropShadowEffect):
                effect = QGraphicsDropShadowEffect(card)
                card.setGraphicsEffect(effect)
            if self.night_mode:
                effect.setBlurRadius(30)
                effect.setColor(QColor(42, 132, 255, 105))
                effect.setOffset(0, 3)
            else:
                effect.setBlurRadius(20)
                effect.setColor(QColor(31, 52, 82, 22))
                effect.setOffset(0, 4)

    
    def _update_theme_button(self):
        # Keep the theme button circular in both sidebar states
        self.theme_btn.setText("☀" if self.night_mode else "☾")
        self.theme_btn.setFixedSize(42, 42)

        self.theme_btn.setStyleSheet("""
            QPushButton {
                color: #DCE6F5;
                background: #314663;
                border: 1px solid #49617F;
                border-radius: 21px;
                font-size: 19px;
                font-weight: 600;
                padding: 0px;
            }

            QPushButton:hover {
                background: #3973D6;
                border: 1px solid #6FA5FF;
            }

            QPushButton:pressed {
                background: #254F91;
            }
        """)

        self.theme_btn.setToolTip(
            "Switch to day mode" if self.night_mode
            else "Switch to night mode"
        )

    def _toggle_theme(self):
        self.night_mode = not self.night_mode
        if hasattr(self, "background_widget"):
            self.background_widget.night_mode = self.night_mode
            self.background_widget.update()
        if hasattr(self, "sidebar"):
            self.sidebar.night_mode = self.night_mode
            self.sidebar.update()
            
        themed_style = (
            self._night_style(self._day_global_stylesheet)
            if self.night_mode
            else self._day_global_stylesheet
        )

        self.setStyleSheet(themed_style + """
            QMessageBox {
                background-color: #F1F3F5;
                color: #30343B;
            }

            QMessageBox QLabel {
                background-color: transparent;
                color: #30343B;
                font-size: 13px;
            }

            QMessageBox QPushButton {
                background-color: #E2E8F0;
                color: #30343B;
                border: 1px solid #CBD5E1;
                border-radius: 8px;
                padding: 8px 20px;
                min-width: 65px;
                font-weight: 600;
            }

            QMessageBox QPushButton:hover {
                background-color: #D1DCE8;
            }
        """)

        for widget, day_style in self._day_local_stylesheets.items():
            if widget is None or widget is self.theme_btn:
                continue
            widget.setStyleSheet(self._night_style(day_style) if self.night_mode else day_style)
        
        self._update_theme_button()
        palette = self._map_palette()
        track = "#25334A" if self.night_mode else "#D8E2F0"
        handle = "#64748B" if self.night_mode else "#8FA1BC"
        self.map_scroll.setStyleSheet(
            f"background: {palette['background']}; border-radius: 12px; "
            f"QScrollBar:horizontal {{ height: 7px; background: {track}; }} "
            f"QScrollBar::handle:horizontal {{ background: {handle}; border-radius: 3px; min-width: 24px; }}"
        )
        self.map_label.setStyleSheet(f"background: {palette['background']};")
        self._apply_card_shadows()
        self._apply_live_placeholder_theme()
        self._apply_responsive_layout()
        if self.latest_parking_data:
            self._update_stats(None, self.latest_parking_data)
        self._draw_layout()

    def _set_active_nav(self, active_btn):
        inactive_style = (
            "QPushButton {"
            "color: #DCE6F5;"
            "background: transparent;"
            "border: none;"
            "border-radius: 10px;"
            "padding: 10px;"
            "font-size: 12px;"
            "font-weight: 600;"
            "text-align: left;"
            "}"
            "QPushButton:hover { background: #314663; }"
        )

        active_style = (
            "QPushButton {"
            "color: white;"
            "background: #3973D6;"
            "border: none;"
            "border-radius: 10px;"
            "padding: 10px;"
            "font-size: 12px;"
            "font-weight: 700;"
            "text-align: left;"
            "}"
        )

        for btn, icon, label in self.sidebar_nav_items:
            if self.sidebar_collapsed:
                btn.setText(icon)
                btn.setToolTip(label)
                btn.setStyleSheet(
                    (active_style if btn is active_btn else inactive_style)
                    .replace("text-align: left;", "text-align: center;")
                )
            else:
                btn.setText(f"{icon}   {label}")
                btn.setToolTip("")
                btn.setStyleSheet(
                    active_style if btn is active_btn else inactive_style
                )

    def _toggle_sidebar(self):
        # Switch between expanded and collapsed states
        self.sidebar_collapsed = not self.sidebar_collapsed

        if self.sidebar_collapsed:
            target_width = self.sidebar_collapsed_width
            self.sidebar_toggle.setText("›")
            self.sidebar_toggle.setToolTip("Expand sidebar")
        else:
            target_width = self.sidebar_expanded_width
            self.sidebar_toggle.setText("‹")
            self.sidebar_toggle.setToolTip("Collapse sidebar")

        # Keep arrow aligned to the sidebar's top-right corner
        self.sidebar_toggle.setFixedSize(32, 30)

        # Update navigation labels and tooltips
        active_btn = next(
            (
                btn for btn in (
                    self.nav_dashboard,
                    self.nav_checking,
                    self.nav_payment,
                    self.nav_controls,
                    self.nav_event,
                    self.nav_about,
                )
                if btn.styleSheet() and "#3973D6" in btn.styleSheet()
            ),
            self.nav_dashboard,
        )

        self._set_active_nav(active_btn)
        self._update_theme_button()

        # Show or hide the sidebar footer
        self.sidebar_note.setVisible(not self.sidebar_collapsed)

        # Smoothly animate sidebar width
        self.sidebar_animation = QParallelAnimationGroup(self)

        for property_name in (b"minimumWidth", b"maximumWidth"):
            animation = QPropertyAnimation(self.sidebar, property_name)
            animation.setDuration(250)
            animation.setStartValue(self.sidebar.width())
            animation.setEndValue(target_width)
            animation.setEasingCurve(QEasingCurve.InOutCubic)

            self.sidebar_animation.addAnimation(animation)

        self.sidebar_animation.start()

    def _switch_to_dashboard(self, scroll_to_controls=False):
        self.content_stack.setCurrentIndex(0)
        self._set_active_nav(self.nav_controls if scroll_to_controls else self.nav_dashboard)
        if scroll_to_controls:
            self.page_scroll.ensureWidgetVisible(self.settings_card)
        else:
            self.page_scroll.verticalScrollBar().setValue(0)

    def _switch_to_checking_mode(self):
        self.content_stack.setCurrentIndex(1)
        self._set_active_nav(self.nav_checking)

    def _switch_to_payment(self):
        self.payment_view.load_records()
        self.content_stack.setCurrentIndex(2)
        self._set_active_nav(self.nav_payment)

    def _switch_to_controls(self):
        self.content_stack.setCurrentWidget(self.controls_page)
        self._set_active_nav(self.nav_controls)

    def _switch_to_about(self):
        self.content_stack.setCurrentWidget(self.about_page)
        self._set_active_nav(self.nav_about)

    def _switch_to_event(self):
        self.event_view.refresh_view()
        self.content_stack.setCurrentWidget(self.event_view)
        self._set_active_nav(self.nav_event)

    def _refresh_all_event_banners(self):
        for banner in getattr(self, "_page_event_banners", []):
            banner.refresh_event()
        if hasattr(self, "payment_banner"):
            self.payment_banner.refresh_event()
        if hasattr(self, "event_view") and hasattr(self.event_view, "event_banner"):
            self.event_view.event_banner.refresh_event()
    
    def _build_ui(self):
        central = ParkingBackdrop()
        self.background_widget = central
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Fixed navy navigation rail

        self.sidebar = SidebarBackdrop()
        self.sidebar.setObjectName("sidebar")

        # Sidebar expanded and collapsed widths
        self.sidebar_expanded_width = 125
        self.sidebar_collapsed_width = 50

        self.sidebar.setMinimumWidth(self.sidebar_expanded_width)
        self.sidebar.setMaximumWidth(self.sidebar_expanded_width)

        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(5, 12, 5, 12)
        side.setSpacing(6)

        

        self.sidebar_collapsed = False
        self.sidebar_hidden = False

        # Sidebar collapse / expand arrow
        self.sidebar_toggle = QPushButton("‹")
        self.sidebar_toggle.setToolTip("Collapse navigation")
        self.sidebar_toggle.setCursor(Qt.PointingHandCursor)
        self.sidebar_toggle.setFixedSize(32, 30)
        self.sidebar_toggle.setStyleSheet(
            """
            QPushButton {
                color: white;
                background: #314663;
                border: 1px solid #49617F;
                border-radius: 8px;
                font-size: 20px;
                font-weight: 700;
            }
            QPushButton:hover {
                background: #3973D6;
            }
            """
        )
        self.sidebar_toggle.clicked.connect(self._toggle_sidebar)

        # Position the arrow at the top-right of the sidebar
        arrow_row = QHBoxLayout()
        arrow_row.setContentsMargins(0, 0, 0, 0)
        arrow_row.addStretch()
        arrow_row.addWidget(self.sidebar_toggle)
        side.addLayout(arrow_row)

        side.addSpacing(8)

        # Navigation buttons: icon + label
        self.nav_dashboard = QPushButton("⌂  Dashboard")
        self.nav_checking = QPushButton("📷  Camera View")
        self.nav_payment = QPushButton("💳  Payment")
        self.nav_controls = QPushButton("⚙  Controls")
        self.nav_event = QPushButton("🎉  Event")
        self.nav_about = QPushButton("ⓘ  About")
        

        self.sidebar_nav_items = [
            (self.nav_dashboard, "⌂", "Dashboard"),
            (self.nav_checking, "📷", "Camera View"),
            (self.nav_payment, "💳", "Payment"),
            (self.nav_controls, "⚙", "Controls"),
            (self.nav_event, "🎉", "Event"),
            (self.nav_about, "ⓘ", "About"),
        ]

        for nav, icon, label in self.sidebar_nav_items:
            nav.setMinimumHeight(48)
            nav.setCursor(Qt.PointingHandCursor)
            nav.setToolTip(label)
            nav.setProperty("nav_icon", icon)
            nav.setProperty("nav_label", label)
            side.addWidget(nav)

        # Shared theme button below sidebar navigation
        self._set_active_nav(self.nav_dashboard)

        # Push the theme button toward the lower part of the sidebar
        side.addStretch(1)

        # Circular Day/Night Theme Button
        self.theme_btn = QPushButton("☾")
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.setFixedSize(42, 42)
        self.theme_btn.setToolTip("Switch between day and night mode")

        self.theme_btn.setStyleSheet("""
            QPushButton {
                color: #DCE6F5;
                background: #314663;
                border: 1px solid #49617F;
                border-radius: 21px;
                font-size: 19px;
                font-weight: 600;
                padding: 0px;
            }

            QPushButton:hover {
                background: #3973D6;
                border: 1px solid #6FA5FF;
            }

            QPushButton:pressed {
                background: #254F91;
            }
        """)

        self.theme_btn.clicked.connect(self._toggle_theme)
        side.addWidget(self.theme_btn, alignment=Qt.AlignHCenter)

        side.addSpacing(12)

        

        side_note = QLabel("SMART\nPARKING")
        side_note.setAlignment(Qt.AlignCenter)
        side_note.setStyleSheet("color: #8FA3BF; font-size: 9px; font-weight: 700; letter-spacing: 1px;")
        side.addWidget(side_note)
        self.sidebar_note = side_note
        outer.addWidget(self.sidebar)

        # Stacked content area: Page 0 = Parking Detection Dashboard, Page 1 = Checking Mode
        self.content_stack = QStackedWidget()
        self.content_stack.setStyleSheet("background: transparent;")
        outer.addWidget(self.content_stack, 1)

        # Page 0: Existing Parking Detection Dashboard
        self.page_scroll = QScrollArea()
        self.page_scroll.setWidgetResizable(True)
        self.page_scroll.setFrameShape(QFrame.NoFrame)
        self.page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.page_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.page_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; } QScrollArea QWidget#qt_scrollarea_viewport { background: transparent; }")
        page = QWidget()
        page.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        page.setMinimumWidth(0)
        page.setStyleSheet("background: transparent;")
        root = QVBoxLayout(page)
        self.page_layout = root
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        self.page_scroll.setWidget(page)
        self.content_stack.addWidget(self.page_scroll)

        # Page 1: Checking Mode (Entry & Exit Recording)
        self.checking_view = CheckingModeView()
        self.checking_view.records_cleared.connect(
            self._refresh_parking_views
        )
        self.checking_view.available_spaces_provider = self._available_spaces_count
        self.checking_view.back_requested.connect(lambda: self._switch_to_dashboard(False))
        
        
        self.checking_view.plate_job_finished.connect(
            lambda _gate, _result: QTimer.singleShot(250, self._refresh_parking_views)
        )
        self.content_stack.addWidget(self.checking_view)

        self.checking_view.camera_live_label.setMouseTracking(True)
        self.checking_view.camera_live_label.mousePressEvent = self._on_camera_live_mouse_press

        self.payment_view = PaymentView(self.checking_view.db_path)
        self.payment_banner = EventBanner(self.payment_view)
        if self.payment_view.layout():
            self.payment_view.layout().insertWidget(0, self.payment_banner)
        self.payment_view.transaction_view = self.checking_view

              
        self.content_stack.addWidget(self.payment_view)
        self.payment_view.payment_side_layout.insertWidget(0, self.checking_view.tx_card)


        # About page with visual gate examples, system architecture graph, and full operator guide.
        self.about_page = QWidget()
        about_outer = QVBoxLayout(self.about_page)
        about_outer.setContentsMargins(0, 0, 0, 0)

        about_scroll = QScrollArea()
        about_scroll.setWidgetResizable(True)
        about_scroll.setFrameShape(QFrame.NoFrame)
        about_scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
        )

        about_container = QWidget()
        about_container.setStyleSheet("background: transparent;")
        about_root = QVBoxLayout(about_container)
        about_root.setContentsMargins(14, 12, 14, 18)
        about_root.setSpacing(12)

        # 1. Hero Header Card
        about_header = ShadowCard()
        about_hdr_lay = QHBoxLayout(about_header)
        about_hdr_lay.setContentsMargins(18, 15, 18, 15)
        about_hdr_lay.setSpacing(14)

        about_badge = QLabel("🅿️")
        about_badge.setFixedSize(52, 52)
        about_badge.setAlignment(Qt.AlignCenter)
        about_badge.setStyleSheet(
            f"background: {BLUE_BG}; color: {BLUE_ACCENT}; "
            "font-size: 26px; border-radius: 14px;"
        )
        about_hdr_lay.addWidget(about_badge)

        about_title_col = QVBoxLayout()
        about_title_col.setSpacing(4)
        about_title = QLabel("Myanmar Smart Car Parking System")
        about_title.setStyleSheet(
            f"color: {TEXT_DARK}; font-size: 21px; font-weight: 800;"
        )
        about_sub = QLabel(
            "An integrated computer-vision parking management platform combining "
            "YOLO parking-slot occupancy detection, automated Myanmar license plate "
            "recognition (ALPR) at entry and exit gates, local SHA-256 result caching, "
            "and automated MMK session billing."
        )
        about_sub.setWordWrap(True)
        about_sub.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        about_title_col.addWidget(about_title)
        about_title_col.addWidget(about_sub)
        about_hdr_lay.addLayout(about_title_col, 1)
        about_root.addWidget(about_header)

        # 2. Visual Gate Showcase (Entry & Exit Car Images)
        showcase_card = ShadowCard()
        showcase_lay = QVBoxLayout(showcase_card)
        showcase_lay.setContentsMargins(18, 14, 18, 16)
        showcase_lay.setSpacing(10)

        showcase_title = QLabel("Automated Entry & Exit Gate Vision Showcase")
        showcase_title.setStyleSheet(
            f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;"
        )
        showcase_desc = QLabel(
            "At both gates, the system captures incoming and outgoing vehicles, "
            "locates the Myanmar license plate region, extracts characters via OCR, "
            "and links entry/exit timestamps to compute parking duration and fees."
        )
        showcase_desc.setWordWrap(True)
        showcase_desc.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px;")
        showcase_lay.addWidget(showcase_title)
        showcase_lay.addWidget(showcase_desc)

        img_row = QHBoxLayout()
        img_row.setSpacing(12)
        base_dir = os.path.dirname(os.path.abspath(__file__))

        gate_examples = [
            (
                "Entry Gate ALPR Detection (e.g., YGN 9N-7326)",
                "Detects approaching vehicle, reads plate number, verifies available "
                "parking slots, and opens an active UNPAID parking session.",
                [
                    os.path.join(base_dir, "assets", "about_entry.jpg"),
                    os.path.join(base_dir, "photo_2026-11-20_13-42-54.jpg"),
                ],
            ),
            (
                "Exit Gate Verification & Barrier Control (e.g., YGN 7A-4821)",
                "Captures departing vehicle, matches its open entry record, calculates "
                "elapsed 15-minute blocks (1,000 MMK/block), and prepares checkout.",
                [
                    os.path.join(base_dir, "assets", "about_exit.jpg"),
                    os.path.join(base_dir, "photo_2026-11-20_14-08-29.jpg"),
                ],
            ),
        ]

        for cap_title, cap_text, candidates in gate_examples:
          box = QFrame()
          box.setStyleSheet(
              "QFrame { background: #F8FAFC; border: 1px solid #E2E8F0; "
              "border-radius: 10px; }"
          )
          box_lay = QVBoxLayout(box)
          box_lay.setContentsMargins(10, 10, 10, 10)
          box_lay.setSpacing(6)

          pic_lbl = QLabel()
          pic_lbl.setMinimumHeight(185)
          pic_lbl.setAlignment(Qt.AlignCenter)
          pic_lbl.setStyleSheet(
              "background: #0F172A; color: #94A3B8; border-radius: 8px; font-size: 11px;"
          )
          found_img = next((p for p in candidates if os.path.isfile(p)), None)
          if found_img:
            pix = QPixmap(found_img)
            if not pix.isNull():
              pic_lbl.setPixmap(
                  pix.scaled(
                      520, 210, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
                  )
              )
            else:
              pic_lbl.setText(f"Place image at:\n{candidates[0]}")
          else:
            pic_lbl.setText(f"Place sample gate photo at:\n{candidates[0]}")

          t_lbl = QLabel(cap_title)
          t_lbl.setStyleSheet(
              f"color: {TEXT_DARK}; font-size: 12px; font-weight: 700; border: none;"
          )
          d_lbl = QLabel(cap_text)
          d_lbl.setWordWrap(True)
          d_lbl.setStyleSheet(
              f"color: {TEXT_MUTED}; font-size: 11px; border: none;"
          )
          box_lay.addWidget(pic_lbl)
          box_lay.addWidget(t_lbl)
          box_lay.addWidget(d_lbl)
          img_row.addWidget(box, 1)

        showcase_lay.addLayout(img_row)
        about_root.addWidget(showcase_card)

        # 3. System Architecture & Tariff Graph Card
        graph_card = ShadowCard()
        graph_lay = QVBoxLayout(graph_card)
        graph_lay.setContentsMargins(18, 14, 18, 16)
        graph_lay.setSpacing(8)
        graph_hdr = QLabel("How the System Works & Fee Structure")
        graph_hdr.setStyleSheet(
            f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;"
        )
        graph_lay.addWidget(graph_hdr)
        graph_lay.addWidget(AboutSystemGraphWidget())
        about_root.addWidget(graph_card)

        # 4. Detailed Explanation + Operator Guide (Two Columns)
        about_cards_row = QHBoxLayout()
        about_cards_row.setSpacing(12)
        self.about_cards_row = about_cards_row

        cap_card = ShadowCard()
        cap_lay = QVBoxLayout(cap_card)
        cap_lay.setContentsMargins(18, 16, 18, 16)
        cap_lay.setSpacing(8)
        cap_heading = QLabel("How Each Module Works")
        cap_heading.setStyleSheet(
            f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;"
        )
        cap_lay.addWidget(cap_heading)
        cap_body = QLabel(
            "1. Parking Space Segmentation (YOLO):\n"
            "Analyzes overhead parking lot video/images against calibrated ROI polygons "
            "to classify each bay as Empty or Occupied in real time.\n\n"
            "2. Entry & Exit Gate Plate Recognition:\n"
            "Detects license plates on gate images or videos, extracts Myanmar plate "
            "numbers, prevents duplicate active entries, and blocks entry if full.\n\n"
            "3. Smart Local Cache (output_videos):\n"
            "Computes a SHA-256 hash for every uploaded video or image so previously "
            "analyzed runs load instantaneously from local disk.\n\n"
            "4. Billing, Event Discounts & Receipts:\n"
            "Calculates 1,000 MMK per 15-minute block, applies active promotional or "
            "holiday event discounts, and generates printable payment receipts."
        )
        cap_body.setWordWrap(True)
        cap_body.setStyleSheet(f"color: {TEXT_DARK}; font-size: 12px;")
        cap_lay.addWidget(cap_body, 1)
        about_cards_row.addWidget(cap_card, 1)

        guide_card = ShadowCard()
        guide_lay = QVBoxLayout(guide_card)
        guide_lay.setContentsMargins(18, 16, 18, 16)
        guide_lay.setSpacing(8)
        guide_heading = QLabel("Operator Step-by-Step Guide")
        guide_heading.setStyleSheet(
            f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;"
        )
        guide_lay.addWidget(guide_heading)
        guide_body = QLabel(
            "• Dashboard: Monitor live empty/occupied slot counters, inspect the "
            "interactive parking map, preview entry/exit gates, and search records.\n\n"
            "• Camera View: Watch the main parking detection feed, edit ROI polygons, "
            "and upload entry or exit gate images/videos.\n\n"
            "• Controls: Switch between Offline Local Inference and Cloud Kaggle GPU, "
            "select model weights, tune confidence thresholds, and start/stop runs.\n\n"
            "• Payment & Event: Look up completed vehicle sessions, record payment "
            "(Cash, KPay, WavePay, Card), print receipts, and configure event discounts."
        )
        guide_body.setWordWrap(True)
        guide_body.setStyleSheet(f"color: {TEXT_DARK}; font-size: 12px;")
        guide_lay.addWidget(guide_body, 1)
        about_cards_row.addWidget(guide_card, 1)

        about_root.addLayout(about_cards_row)

        # 5. Important Operational Note
        note_card = ShadowCard()
        note_lay = QHBoxLayout(note_card)
        note_lay.setContentsMargins(16, 12, 16, 12)
        note_lay.setSpacing(10)
        note_icon = QLabel("ⓘ")
        note_icon.setStyleSheet(
            f"color: {BLUE_ACCENT}; font-size: 16px; font-weight: 800;"
        )
        note_text = QLabel(
            "Important: A parking-space occupancy change alone does not prove which "
            "specific license plate occupies a particular slot unless paired with "
            "entry and exit gate records."
        )
        note_text.setWordWrap(True)
        note_text.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 12px; font-weight: 600;"
        )
        note_lay.addWidget(note_icon)
        note_lay.addWidget(note_text, 1)
        about_root.addWidget(note_card)

        about_scroll.setWidget(about_container)
        about_outer.addWidget(about_scroll)
        self.content_stack.addWidget(self.about_page)

        
       
        about_root.addStretch(1)
        self.content_stack.addWidget(self.about_page)

        self.event_view = EventView()
        self.event_view.event_changed.connect(self._refresh_parking_views)
        self.content_stack.addWidget(self.event_view)
        self.nav_event.clicked.connect(self._switch_to_event)

        # Dedicated Controls page: reuse the existing inference controls and run actions.
        self.controls_page = QWidget()
        controls_root = QVBoxLayout(self.controls_page)
        controls_root.setContentsMargins(14, 12, 14, 12)
        controls_root.setSpacing(12)
        controls_header = QHBoxLayout()
        controls_title = QLabel("⚙  Controls & Inference")
        controls_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 22px; font-weight: 800;")
        controls_root.addLayout(controls_header)

        # Top EventBanner across pages (parented to each page so Qt never opens an orphan window)
        self._page_event_banners = [
            EventBanner(page),                  # Dashboard
            EventBanner(self.checking_view),    # Camera View
            EventBanner(self.about_page),       # About
            EventBanner(self.controls_page),    # Controls
        ]

        root.insertWidget(0, self._page_event_banners[0])
        if self.checking_view.layout():
            self.checking_view.layout().insertWidget(0, self._page_event_banners[1])
        about_root.insertWidget(0, self._page_event_banners[2])
        controls_root.insertWidget(0, self._page_event_banners[3])

        self._refresh_all_event_banners()


        self.background_widget.night_mode = self.night_mode
        self.sidebar.night_mode = self.night_mode
        self.nav_dashboard.clicked.connect(lambda: self._switch_to_dashboard(False))
        self.nav_checking.clicked.connect(self._switch_to_checking_mode)
        self.nav_payment.clicked.connect(self._switch_to_payment)
        self.nav_controls.clicked.connect(self._switch_to_controls)
        self.nav_about.clicked.connect(self._switch_to_about)

        topbar = QHBoxLayout()
        self.topbar = topbar
        topbar.setSpacing(12)
        brand_panel = QWidget()

        brand_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        brand_row = QHBoxLayout(brand_panel)
        brand_row.setContentsMargins(0, 0, 0, 0)
        brand_row.setSpacing(10)
        icon_box = QLabel()
        icon_box.setFixedSize(52, 52)
        icon_box.setAlignment(Qt.AlignCenter)
        pixmap = QPixmap("parking_icon.png").scaled(34, 34, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        icon_box.setPixmap(pixmap)
        icon_box.setStyleSheet(f"background-color: {BLUE_ACCENT}; color: white; font-size: 28px; font-weight: 800; border-radius: 14px;")

        title_layout = QVBoxLayout()
        title_layout.setSpacing(2)
        title = QLabel("Myanmar Smart Car Parking System")
        title.setWordWrap(True)
        title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 22px; font-weight: 800;")
        subtitle = QLabel("Smart Parking · Smart City")
        subtitle.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 13px;")
        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)
        brand_row.addWidget(icon_box)
        brand_row.addLayout(title_layout, 1)
        topbar.addWidget(brand_panel, 1)

        self.online_chip = QLabel("●  System Online")
        self.online_chip.setAlignment(Qt.AlignCenter)
        self.online_chip.setStyleSheet("background: #E8F7F1; color: #13845F; border: 1px solid #C8EBDD; border-radius: 15px; padding: 8px 12px; font-size: 11px; font-weight: 700;")
        topbar.addWidget(self.online_chip)

        

        self.kpi_empty = KpiCard("parking_icon.png", GREEN_ACCENT, GREEN_BG, "Empty", is_image=True)
        self.kpi_occ = KpiCard("car_icon.png", RED_ACCENT, RED_BG, "Occupied", is_image=True)
        self.kpi_total = KpiCard("total_car_icon.png", "#8B5CF6", "#F5F3FF", "Total", is_image=True)
        self.kpi_fps = KpiCard("fps_icon.png", AMBER_ACCENT, "#FFFBEB", "FPS", is_image=True)
        self.kpi_total.pct_lbl.hide()
        self.kpi_fps.pct_lbl.hide()
        self._kpi_cards = (self.kpi_empty, self.kpi_occ, self.kpi_total, self.kpi_fps)
        for card in self._kpi_cards:
            card.setMinimumHeight(64)
            card.setMinimumWidth(0)
            card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        root.addLayout(topbar)

        # Settings bar directly below the main application header.
        settings_card = ShadowCard()
        self.settings_card = settings_card
        settings_lay = QVBoxLayout(settings_card)
        settings_lay.setContentsMargins(16, 10, 16, 12)
        settings_lay.setSpacing(7)
        ctrl_title = QLabel("⚙  Inference & Control")
        ctrl_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 15px; font-weight: 700;")
        settings_lay.addWidget(ctrl_title)

        controls_row = QGridLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        controls_row.setHorizontalSpacing(10)
        controls_row.setVerticalSpacing(8)
        self.controls_row = controls_row

        mode_box = QVBoxLayout()
        mode_lbl = QLabel("Mode")
        mode_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;")
        mode_box.addWidget(mode_lbl)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        self.btn_img_mode = QPushButton("▧  Image")
        self.btn_img_mode.setObjectName("mode_btn")
        self.btn_img_mode.setCheckable(True)
        self.btn_img_mode.setChecked(True)
        self.btn_vid_mode = QPushButton("▶  Video")
        self.btn_vid_mode.setObjectName("mode_btn")
        self.btn_vid_mode.setCheckable(True)
        self.btn_img_mode.clicked.connect(lambda: self._on_mode_change("image"))
        self.btn_vid_mode.clicked.connect(lambda: self._on_mode_change("video"))
        mode_row.addWidget(self.btn_img_mode)
        mode_row.addWidget(self.btn_vid_mode)
        mode_box.addLayout(mode_row)

        compute_box = QVBoxLayout()
        compute_lbl = QLabel("Compute")
        compute_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;")
        compute_box.addWidget(compute_lbl)
        compute_row = QHBoxLayout()
        compute_row.setSpacing(6)
        self.btn_offline_mode = QPushButton("▣  Offline")
        self.btn_offline_mode.setObjectName("mode_btn")
        self.btn_offline_mode.setCheckable(True)
        self.btn_offline_mode.setChecked(True)
        self.btn_cloud_mode = QPushButton("☁  Cloud")
        self.btn_cloud_mode.setObjectName("mode_btn")
        self.btn_cloud_mode.setCheckable(True)
        self.btn_offline_mode.clicked.connect(lambda: self._set_compute_mode("offline"))
        self.btn_cloud_mode.clicked.connect(lambda: self._set_compute_mode("cloud"))
        compute_row.addWidget(self.btn_offline_mode)
        compute_row.addWidget(self.btn_cloud_mode)
        compute_box.addLayout(compute_row)

        model_box = QVBoxLayout()
        model_lbl = QLabel("Model (.pt)")
        model_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;")
        model_box.addWidget(model_lbl)
        model_row = QHBoxLayout()
        self.model_entry = QLineEdit()
        self.model_entry.setReadOnly(True)
        self.model_entry.setPlaceholderText("Select model")
        browse_m = QPushButton("▾")
        browse_m.setFixedWidth(40)
        browse_m.clicked.connect(self._browse_model)
        model_row.addWidget(self.model_entry, 1)
        model_row.addWidget(browse_m)
        model_box.addLayout(model_row)

        input_box = QVBoxLayout()
        self.input_lbl = QLabel("Input File (Image)")
        self.input_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;")
        input_box.addWidget(self.input_lbl)
        input_row = QHBoxLayout()
        self.input_entry = QLineEdit()
        self.input_entry.setReadOnly(True)
        self.input_entry.setPlaceholderText("Select image or video")
        browse_i = QPushButton("📁")
        browse_i.setFixedWidth(40)
        browse_i.clicked.connect(self._browse_input)
        input_row.addWidget(self.input_entry, 1)
        input_row.addWidget(browse_i)
        input_box.addLayout(input_row)

        conf_box = QVBoxLayout()
        c_lbl = QLabel("Confidence")
        c_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;")
        conf_box.addWidget(c_lbl)
        c_row = QHBoxLayout()

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.00)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setMinimumWidth(85)
        self.conf_spin.setStyleSheet(
            "QDoubleSpinBox { background: white; border: 1px solid #CBD5E1; "
            "border-radius: 6px; padding: 4px 8px; font-weight: 600; }"
        )
        # Add it to your confidence row layout instead of the slider:
        # conf_row.addWidget(self.conf_spin)
        c_row.addWidget(self.conf_spin, 1)
        conf_box.addLayout(c_row)

        self._settings_groups = [mode_box, compute_box, model_box, input_box, conf_box]
        for column, group in enumerate(self._settings_groups):
            controls_row.addLayout(group, 0, column)
            controls_row.setColumnStretch(column, 1)

        settings_lay.addLayout(controls_row)
        root.addWidget(settings_card)

        # Main workspace
        self.content_layout = QHBoxLayout()
        self.content_layout.setSpacing(10)
        root.addLayout(self.content_layout, 1)

        self.left_card = ShadowCard()
        self.left_card.setMinimumHeight(360)
        left_lay = QVBoxLayout(self.left_card)
        left_lay.setContentsMargins(14, 12, 14, 12)
        left_lay.setSpacing(12)

        cam_header = QHBoxLayout()
        self.cam_header = cam_header
        cam_title = QLabel("📹  Live View")
        self.cam_title = cam_title
        cam_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 18px; font-weight: 700;")
        self.roi_btn = QPushButton("Draw ROI")
        self.roi_btn.setObjectName("btn_roi")
        self.roi_btn.clicked.connect(self._toggle_draw_roi)
        self.finish_roi_btn = QPushButton("✓ Finish ROI")
        self.finish_roi_btn.setObjectName("btn_finish_roi")
        self.finish_roi_btn.setToolTip("Close the polygon you are currently drawing and add it as a region")
        self.finish_roi_btn.clicked.connect(self._finish_roi)
        self.finish_roi_btn.setVisible(False)
        self.assign_roi_btn = QPushButton("✓ Assign ROI")
        self.assign_roi_btn.setObjectName("btn_assign")
        self.assign_roi_btn.clicked.connect(self._assign_roi)
        self.assign_roi_btn.setVisible(False)
        self.clear_roi_btn = QPushButton("Clear ROI")
        self.clear_roi_btn.setObjectName("btn_clear_roi")
        self.clear_roi_btn.clicked.connect(self._clear_roi)
        self.clear_roi_btn.setVisible(False)

        self.mode_chip = QLabel("● Camera Online")
        self.mode_chip.setStyleSheet(f"background: {GREEN_BG}; color: {GREEN_ACCENT}; border: 1px solid #A7F3D0; border-radius: 12px; padding: 6px 10px; font-size: 11px; font-weight: 600;")
        cam_header.addWidget(cam_title)
        cam_header.addSpacing(8)
        cam_header.addWidget(self.mode_chip)
        cam_header.addStretch()
        cam_header.addWidget(self.roi_btn)
        cam_header.addWidget(self.finish_roi_btn)
        cam_header.addWidget(self.assign_roi_btn)
        cam_header.addWidget(self.clear_roi_btn)
        left_lay.addLayout(cam_header)

        # Reuse the original ROI controls and callbacks inside Camera View.
        for roi_control in (
            self.roi_btn, self.finish_roi_btn, self.assign_roi_btn, self.clear_roi_btn
        ):
            self.checking_view.roi_toolbar.addWidget(roi_control)
        self.checking_view.roi_toolbar.addStretch(1)

        self.cam_label = QLabel("Select an image or video to begin")
        self.cam_label.setAlignment(Qt.AlignCenter)
        self._apply_live_placeholder_theme()
        self.cam_label.setMinimumSize(160, 100)
        self.cam_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.cam_label.setScaledContents(False)
        self.cam_label.setMouseTracking(True)
        self.cam_label.mousePressEvent = self._on_mouse_press
        left_lay.addWidget(self.cam_label, 1)
        self.content_layout.addWidget(self.left_card, 7)
        # Keep the inference display widget alive internally, but do not show
        # the Main Live View on the Dashboard. Its frames are mirrored into
        # the dedicated Camera View page (camera_live_label).
        self.left_card.hide()

        self.right_wrap = QWidget()
        self.right_wrap.setMinimumWidth(0)
        self.right_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.right_lay = QBoxLayout(QBoxLayout.LeftToRight, self.right_wrap)
        self.right_lay.setContentsMargins(0, 0, 0, 0)
        self.right_lay.setSpacing(6)

        self.map_card = ShadowCard()
        self.map_card.setMinimumHeight(320)
        self.map_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        map_lay = QVBoxLayout(self.map_card)
        map_lay.setContentsMargins(14, 12, 14, 12)
        map_lay.setSpacing(8)
        map_header = QHBoxLayout()
        m_title = QLabel("📍  Parking Map")
        m_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 17px; font-weight: 700;")
        self.btn_toggle_map = QPushButton("⛶")
        self.btn_toggle_map.setFixedSize(30, 30)
        self.btn_toggle_map.setStyleSheet("QPushButton { padding: 0px; border-radius: 8px; background: #F1F5F9; border: 1px solid #E2E8F0; font-size: 15px; }")
        self.btn_toggle_map.clicked.connect(self._toggle_map_size)

        legend = QHBoxLayout()
        self.map_empty_count = QLabel("Empty: —")
        self.map_empty_count.setStyleSheet(f"color: {GREEN_ACCENT}; font-size: 11px; font-weight: 700;")
        self.map_occupied_count = QLabel("Occupied: —")
        self.map_occupied_count.setStyleSheet(f"color: {RED_ACCENT}; font-size: 11px; font-weight: 700;")
        map_header.addWidget(m_title)
        map_header.addWidget(self.btn_toggle_map)
        map_header.addStretch()
        map_header.addWidget(self.map_empty_count)
        map_header.addWidget(self.map_occupied_count)
        map_header.addLayout(legend)
        map_lay.addLayout(map_header)

        self.map_scroll = QScrollArea()
        self.map_scroll.setWidgetResizable(False)
        self.map_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.map_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.map_scroll.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        map_bg = self._map_palette()["background"]
        self.map_scroll.setStyleSheet(f"background: {map_bg}; border-radius: 12px; QScrollBar:horizontal {{ height: 7px; background: #D8E2F0; }} QScrollBar::handle:horizontal {{ background: #8FA1BC; border-radius: 3px; min-width: 24px; }}")
        self.map_label = QLabel()
        self.map_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.map_label.setStyleSheet(f"background: {map_bg};")
        self.map_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.map_scroll.setWidget(self.map_label)
        map_lay.addWidget(self.map_scroll, 1)
        # Dashboard gate views: the parking overview and map remain separate.
        gate_row = QVBoxLayout()
        gate_row.setSpacing(8)
        self.dashboard_gate_labels = {}
        self.dashboard_gate_buttons = {}
        self.dashboard_gate_cards = []
        for gate_name, gate_key, accent, soft_bg in (
            ("Entry Gate View", "entry", GREEN_ACCENT, GREEN_BG),
            ("Exit Gate View", "exit", RED_ACCENT, RED_BG),
        ):
            gate_card = ShadowCard()
            gate_lay = QVBoxLayout(gate_card)
            gate_lay.setContentsMargins(9, 8, 9, 8)
            gate_lay.setSpacing(5)
            gate_header = QHBoxLayout()
            gate_title = QLabel(gate_name)
            gate_title.setStyleSheet(
                f"color: {TEXT_DARK}; font-size: 12px; font-weight: 700;"
            )
            gate_button = QPushButton("＋ Image / Video")
            gate_button.setCursor(Qt.PointingHandCursor)
            gate_button.setStyleSheet(
                f"QPushButton {{ background: {soft_bg}; color: {accent}; "
                f"border: 1px solid {accent}; border-radius: 7px; "
                "padding: 4px 7px; font-size: 10px; font-weight: 700; }"
            )
            gate_button.clicked.connect(
                lambda _checked=False, key=gate_key: self._dashboard_gate_upload(key)
            )
            gate_header.addWidget(gate_title)
            gate_header.addStretch()
           
            gate_lay.addLayout(gate_header)

            preview = QLabel("Select an entry/exit image or video")
            preview.setAlignment(Qt.AlignCenter)
            preview.setMinimumHeight(92)
            preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            preview.setStyleSheet(
                f"background: #F1F5F9; color: {TEXT_MUTED}; "
                "border: 1px solid #DCE3EC; border-radius: 9px; "
                "font-size: 10px; padding: 4px;"
            )
            gate_lay.addWidget(preview, 1)
            self.dashboard_gate_labels[gate_key] = preview
            self.dashboard_gate_buttons[gate_key] = gate_button
            gate_row.addWidget(gate_card, 1)
            self.dashboard_gate_cards.append(gate_card)

        gate_row.addStretch(0)
        self.right_lay.addWidget(self.map_card, 2)
        self.right_lay.addLayout(gate_row, 1)
        self.content_layout.addWidget(self.right_wrap, 5)

        self.lower_layout = QHBoxLayout()
        self.lower_layout.setSpacing(10)

        self.list_card = ShadowCard()
        self.list_card.setMinimumHeight(280)
        self.list_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        list_lay = QVBoxLayout(self.list_card)
        list_lay.setContentsMargins(16, 12, 16, 12)
        list_lay.setSpacing(6)
        self.list_header = QGridLayout()
        self.list_header.setHorizontalSpacing(8)
        self.list_header.setVerticalSpacing(4)
        l_title = QLabel("🗄  Parking Records Database")
        self.list_title = l_title
        l_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 16px; font-weight: 700;")
        self.search_entry = QLineEdit()
        self.search_entry.setPlaceholderText("⌕  Search license plate...")
        self.search_entry.setFixedWidth(190)
        self.search_entry.textChanged.connect(self._load_dashboard_records)
        self.empty_only_check = QCheckBox("Empty only")
        self.empty_only_check.hide()

        self.btn_clear_dashboard = QPushButton("Clear Records")
        self.btn_clear_dashboard.setCursor(Qt.PointingHandCursor)
        self.btn_clear_dashboard.setStyleSheet(
            f"QPushButton {{ background: #F1F5F9; color: {TEXT_DARK}; "
            "border: 1px solid #CBD5E1; border-radius: 8px; "
            "padding: 6px 12px; font-size: 11px; font-weight: 600; }}"
            "QPushButton:hover { background: #E2E8F0; }"
        )
        self.btn_clear_dashboard.clicked.connect(self._clear_dashboard_records)

        self.list_header.addWidget(l_title, 0, 0)
        self.list_header.addWidget(self.search_entry, 0, 1)
        self.list_header.addWidget(self.btn_clear_dashboard, 0, 2)
        self.list_header.setColumnStretch(0, 1)
        list_lay.addLayout(self.list_header)

        # The old slot table is retained but hidden so existing detection code
        # can continue updating its internal data without showing slot assignments.
        self.table = QTableWidget(0, 3)
        self.table.hide()

        self.records_table = QTableWidget(0, 7)
        self.records_table.setHorizontalHeaderLabels(
            [
                "No.",
                "Plate Number",
                "Entry Time",
                "Exit Time",
                "Duration",
                "Price",
                "Status",
            ]
        )

        self.records_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.records_table.verticalHeader().setVisible(False)
        self.records_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.records_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.records_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.records_table.setShowGrid(False)
        self.records_table.setAlternatingRowColors(True)
        self.records_table.setMinimumHeight(190)
        list_lay.addWidget(self.records_table, 1)
        self.lower_layout.addWidget(self.list_card, 1)

        self.kpi_panel = QWidget()
        self.kpi_panel.setMinimumWidth(0)
        self.kpi_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._kpi_layout = QGridLayout(self.kpi_panel)
        self._kpi_layout.setContentsMargins(0, 0, 0, 0)
        self._kpi_layout.setHorizontalSpacing(7)
        self._kpi_layout.setVerticalSpacing(7)
        for index, card in enumerate(self._kpi_cards):
            self._kpi_layout.addWidget(card, 0, index)
            self._kpi_layout.setColumnStretch(index, 1)
        self._kpi_layout.setRowStretch(0, 1)
        # Put the 4 KPI cards on the same row as the ROI buttons, pushed to the right
        self.kpi_panel.setParent(self.checking_view)
        self.kpi_panel.setMinimumHeight(0)
        self.kpi_panel.setMaximumHeight(64)
        self.kpi_panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self._kpi_layout.setContentsMargins(0, 0, 0, 0)
        self._kpi_layout.setHorizontalSpacing(6)
        self._kpi_layout.setVerticalSpacing(0)

        for index, card in enumerate(self._kpi_cards):
            self._kpi_layout.addWidget(card, 0, index)
            card.setMinimumWidth(86)
            card.setMinimumHeight(48)
            card.setMaximumHeight(60)
            card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            card.layout().setContentsMargins(8, 4, 8, 4)
            card.layout().setSpacing(5)
            card.pct_lbl.hide()
            self._kpi_layout.setColumnStretch(index, 0)

        self.checking_view.roi_toolbar.addWidget(
            self.kpi_panel, 0, Qt.AlignRight | Qt.AlignVCenter
        )
        # Place the four compact KPI cards inside the Main Parking Live View card.
        
        
        self.summary_column = QWidget()
        self.summary_layout = QVBoxLayout(self.summary_column)
        self.summary_layout.setContentsMargins(0, 0, 0, 0)
        self.summary_layout.setSpacing(9)
        # KPI cards are shown on Camera View rather than the Dashboard.
       
        root.addLayout(self.lower_layout)

        actions_card = ShadowCard()
        self.actions_card = actions_card
        actions_lay = QGridLayout(actions_card)
        actions_lay.setContentsMargins(10, 10, 10, 10)
        actions_lay.setHorizontalSpacing(7)
        actions_lay.setVerticalSpacing(5)
        self.actions_lay = actions_lay
        actions_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        actions_card.setMinimumHeight(76)
        actions_title = QLabel("Run")
        actions_title.setStyleSheet(f"color: {TEXT_DARK}; font-size: 12px; font-weight: 700;")
        self._action_widgets = [actions_title]

        self.reset_btn = QPushButton("↻  Reset")
        self.reset_btn.setObjectName("btn_reset")
        self.reset_btn.clicked.connect(self._reset_tracking)
        self.start_btn = QPushButton("▶  Start")
        self.start_btn.setObjectName("btn_start")
        self.start_btn.clicked.connect(self._start_inference)
        self.stop_btn = QPushButton("■  Stop")
        self.stop_btn.setObjectName("btn_stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_inference)
        self._action_widgets.extend([self.reset_btn, self.start_btn, self.stop_btn])
        self.last_result_btn = QPushButton("◷  Last Result")
        self.last_result_btn.setObjectName("btn_reset")
        self.last_result_btn.setToolTip("Play the most recently saved Kaggle result without running inference again")
        self.last_result_btn.clicked.connect(self._play_last_result)
        self._action_widgets.append(self.last_result_btn)
        for column, widget in enumerate(self._action_widgets):
            actions_lay.addWidget(widget, 0, column)
        self.summary_layout.addWidget(actions_card)

        controls_root.addWidget(self.settings_card)
        controls_root.addWidget(self.actions_card)
        controls_root.addWidget(self.checking_view.system_status_card)
        controls_root.addStretch(1)
        self.content_stack.addWidget(self.controls_page)

        status_row = QHBoxLayout()
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet(f"color: {GREEN_ACCENT}; font-size: 12px;")
        self.status_lbl = QLabel("Ready")
        self.status_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        status_row.addWidget(self.status_dot)
        status_row.addWidget(self.status_lbl)
        status_row.addStretch()
        self.status_lbl.setWordWrap(True)

        

        # Display the Camera View footer at the bottom of Dashboard.
        root.addWidget(self.checking_view.footer_card)

        self._apply_responsive_layout()

        QTimer.singleShot(0, self._load_dashboard_records)

    def _apply_responsive_layout(self):
        if not hasattr(self, "content_layout"):
            return
        width = max(320, self.width())
        phone = width < 620
        compact = width < 900

        self.sidebar.setVisible(not phone)
        if phone:
            self.page_layout.setContentsMargins(8, 8, 8, 8)
            self.page_layout.setSpacing(8)
            self.topbar.setSpacing(6)
            self.online_chip.hide()
        else:
            self.page_layout.setContentsMargins(14, 12, 14, 12)
            self.page_layout.setSpacing(10)
            self.topbar.setSpacing(12)
            self.online_chip.show()

        for group in self._settings_groups:
            self.controls_row.removeItem(group)
        for column in range(5):
            self.controls_row.setColumnStretch(column, 0)
        if phone:
            for row, group in enumerate(self._settings_groups):
                self.controls_row.addLayout(group, row, 0, 1, 2)
            self.controls_row.setColumnStretch(0, 1)
        elif compact:
            positions = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]
            for group, (row, col) in zip(self._settings_groups, positions):
                span = 2 if group is self._settings_groups[-1] else 1
                self.controls_row.addLayout(group, row, col, 1, span)
            self.controls_row.setColumnStretch(0, 1)
            self.controls_row.setColumnStretch(1, 1)
        else:
            for column, group in enumerate(self._settings_groups):
                self.controls_row.addLayout(group, 0, column)
                self.controls_row.setColumnStretch(column, 1 if column != 3 else 2)

        self.content_layout.setDirection(QBoxLayout.TopToBottom if compact else QBoxLayout.LeftToRight)
        self.right_lay.setDirection(QBoxLayout.TopToBottom if compact else QBoxLayout.LeftToRight)
        if compact:
            self.content_layout.setStretch(0, 1)
            self.content_layout.setStretch(1, 1)
            self.left_card.setMinimumHeight(300 if phone else 340)
            self.right_wrap.setMinimumHeight(280 if phone else 300)
            self.map_card.setMinimumHeight(520 if self.map_maximized else int(max(220, self.right_wrap.width()) * 2 / 3))
            self.cam_label.setMinimumSize(140, 100)
        else:
            self.content_layout.setStretch(0, 7)
            self.content_layout.setStretch(1, 5)
            self.left_card.setMinimumHeight(360)
            self.right_wrap.setMinimumHeight(0)
            self.map_card.setMinimumHeight(560 if self.map_maximized else int(max(300, self.right_wrap.width() * 0.75) * 2 / 3))
            self.cam_label.setMinimumSize(160, 100)

        self.lower_layout.setDirection(QBoxLayout.TopToBottom if phone else QBoxLayout.LeftToRight)
        self.lower_layout.setStretch(0, 1)
       
        self.list_card.setMinimumHeight(280 if not phone else 260)
        available_right_width = max(320, self.right_wrap.width())
        if compact:
            map_width = max(220, available_right_width)
            gate_side = map_width
        else:
            map_width = max(300, int(available_right_width * 0.75))
            gate_side = max(180, int(available_right_width * 0.25))
        if not self.map_maximized:
            self.map_card.setMinimumHeight(int(map_width * 2 / 3))
        for gate_card in getattr(self, "dashboard_gate_cards", []):
            gate_card.setMinimumHeight(gate_side)
            gate_card.setMaximumHeight(gate_side)

        self.kpi_panel.setMinimumHeight(0)
        self.kpi_panel.setMaximumHeight(64)
        for idx, card in enumerate(self._kpi_cards):
            card_layout = card.layout()
            icon = card_layout.itemAt(0).widget() if card_layout and card_layout.count() else None
            card_layout.setContentsMargins(6 if compact else 8, 4, 6 if compact else 8, 4)
            card_layout.setSpacing(4)
            if icon:
                icon.setFixedSize(22 if compact else 24, 22 if compact else 24)
            card.setMinimumWidth(72 if compact else 86)
            card.setMinimumHeight(46)
            card.setMaximumHeight(60)
        

        if phone:
            self.mode_chip.hide()
            title_color = "#E8EEF8" if self.night_mode else TEXT_DARK
            self.cam_title.setStyleSheet(f"color: {title_color}; font-size: 16px; font-weight: 700;")
            self.left_card.layout().setContentsMargins(10, 10, 10, 10)
            self.search_entry.setFixedWidth(110)
        else:
            self.mode_chip.show()
            title_color = "#E8EEF8" if self.night_mode else TEXT_DARK
            self.cam_title.setStyleSheet(f"color: {title_color}; font-size: 18px; font-weight: 700;")
            self.left_card.layout().setContentsMargins(18, 16, 18, 16)
            self.search_entry.setFixedWidth(190)

        
        for widget in (self.list_title, self.search_entry, self.empty_only_check):
            self.list_header.removeWidget(widget)
        self.list_header.addWidget(self.list_title, 0, 0)
        self.list_header.addWidget(self.search_entry, 0, 1)
        if phone:
            self.list_header.addWidget(self.empty_only_check, 1, 0, 1, 2)
        else:
            self.list_header.addWidget(self.empty_only_check, 0, 2)

        for widget in self._action_widgets:
            self.actions_lay.removeWidget(widget)
        if phone:
            self.actions_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.actions_card.setMinimumHeight(120)
            self.actions_lay.addWidget(self._action_widgets[0], 0, 0, 1, 2)
            self.actions_lay.addWidget(self.reset_btn, 1, 0)
            self.actions_lay.addWidget(self.start_btn, 1, 1)
            self.actions_lay.addWidget(self.stop_btn, 2, 0)
            self.actions_lay.addWidget(self.last_result_btn, 2, 1)
        else:
            self.actions_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            for column, widget in enumerate(self._action_widgets):
                self.actions_lay.addWidget(widget, 0, column)
                if column > 0:
                    widget.setMinimumHeight(44)
                    self.actions_lay.setColumnStretch(column, 1)

        if not self.is_playing and not self._cloud_playing:
            QTimer.singleShot(0, self._render_cam)
        QTimer.singleShot(0, self._draw_layout)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "content_layout"):
            self._apply_responsive_layout()

    def _vsep(self):
        s = QFrame(); s.setFrameShape(QFrame.VLine); s.setStyleSheet(f"color: #E2E8F0; background: #E2E8F0;"); s.setFixedWidth(1); return s

    def _set_status(self, msg, color=GREEN_ACCENT):
        if self.night_mode:
            color = {
                GREEN_ACCENT: "#34D399", RED_ACCENT: "#FB7185",
                AMBER_ACCENT: "#FBBF24", BLUE_ACCENT: "#A6B7FF",
            }.get(color, color)
        self.status_dot.setStyleSheet(f"color: {color}; font-size: 14px;")
        self.status_lbl.setText(msg)

        # Update the Parking Segmentation box (ignore entry/exit gate OCR messages)
        if hasattr(self, "checking_view") and hasattr(self.checking_view, "set_segmentation_status"):
            clean_msg = msg.lstrip("✓✗⚠▶⏹☁● ").strip()
            low = clean_msg.lower()

            if "gate" in low or "plate recognition" in low:
                return

            if "queue" in low or "uploading" in low or "connecting" in low:
                seg_title = "Kaggle Kernel Queued"
            elif "kaggle" in low or "playing" in low or "running" in low or "starting" in low:
                seg_title = "Kaggle Kernel Running"
            elif "complete" in low or "finished" in low or "loaded" in low:
                seg_title = "Segmentation Complete"
            elif "stop" in low or "reset" in low:
                seg_title = "Segmentation Stopped"
            elif "error" in low or "failed" in low or "select" in low:
                seg_title = "Segmentation Attention"
            else:
                seg_title = "Parking Segmentation"

            self.checking_view.set_segmentation_status(seg_title, clean_msg)

    def _set_mode_chip(self, text, kind):
        if kind == "green":
            bg, fg, border = (("#17382F", "#34D399", "#2A6853") if self.night_mode
                              else (GREEN_BG, GREEN_ACCENT, "#A7F3D0"))
        elif kind == "red":
            bg, fg, border = (("#40242B", "#FB7185", "#77414D") if self.night_mode
                              else (RED_BG, RED_ACCENT, "#FECACA"))
        else:
            bg, fg, border = (("#293754", "#A6B7FF", "#47588A") if self.night_mode
                              else (BLUE_BG, BLUE_ACCENT, "#BFDBFE"))
        self.mode_chip.setText(text)
        self.mode_chip.setStyleSheet(
            f"background: {bg}; color: {fg}; border: 1px solid {border}; "
            "border-radius: 12px; padding: 6px 10px; font-size: 11px; font-weight: 600;"
        )

    def _on_key(self, event):
        if event.key() == Qt.Key_F5: self._start_inference()
        elif event.key() == Qt.Key_Escape: self._stop_inference()
        else: super().keyPressEvent(event)
            
    def _toggle_map_size(self):
        self.map_maximized = not self.map_maximized
        self.map_card.setMinimumHeight(560 if self.map_maximized else 320)
        self.btn_toggle_map.setText("↙" if self.map_maximized else "⛶")
        QTimer.singleShot(0, self._apply_responsive_layout)

    def _toggle_draw_roi(self):
        if self.is_playing:
            self._set_status("⚠ Stop video before drawing ROI", AMBER_ACCENT)
            return

        if self.drawing_roi:
            self.drawing_roi = False
            self.current_points = []
            self.pending_roi_pts = None
            self.roi_btn.setText("Add ROI" if self.active_rois else "Draw ROI")
            self.assign_roi_btn.setVisible(False)
            self.finish_roi_btn.setVisible(False)
            self.clear_roi_btn.setVisible(bool(self.active_rois))
            self.cam_label.setCursor(Qt.ArrowCursor)
            if hasattr(self, "checking_view"):
                self.checking_view.camera_live_label.setCursor(Qt.ArrowCursor)
            self._set_status("ROI drawing cancelled", AMBER_ACCENT)
        else:
            self.drawing_roi = True
            self.current_points = []
            self.pending_roi_pts = None
            self.roi_btn.setText("Cancel ROI")
            self.assign_roi_btn.setVisible(False)
            self.finish_roi_btn.setVisible(True)
            self.clear_roi_btn.setVisible(bool(self.active_rois))
            self.cam_label.setCursor(Qt.CrossCursor)
            if hasattr(self, "checking_view"):
                self.checking_view.camera_live_label.setCursor(Qt.CrossCursor)
            self._set_status(
                f"Draw ROI {len(self.active_rois) + 1}: left-click points; "
                "press '✓ Finish ROI' (or right-click) to close the polygon.",
                AMBER_ACCENT
            )
        self._render_cam()

    def _finish_roi(self):
        if not self.drawing_roi:
            self._set_status("⚠ Click 'Draw ROI' first, then place points", AMBER_ACCENT)
            return

        if len(self.current_points) < 3:
            self._set_status("⚠ Need at least 3 points to form an ROI", RED_ACCENT)
            return

        if self._orig_frame_size[0] <= 0 or self._display_img_rect.width() <= 0:
            self._set_status("⚠ No valid image area for ROI", RED_ACCENT)
            return

        scale_x = self._orig_frame_size[0] / self._display_img_rect.width()
        scale_y = self._orig_frame_size[1] / self._display_img_rect.height()
        mapped_pts = [
            [int((pt.x() - self._display_img_rect.left()) * scale_x),
             int((pt.y() - self._display_img_rect.top()) * scale_y)]
            for pt in self.current_points
        ]
        self.pending_roi_pts = np.array(mapped_pts, dtype=np.int32)
        self.drawing_roi = False
        self.roi_btn.setText("Add ROI")
        self.finish_roi_btn.setVisible(False)
        self.assign_roi_btn.setVisible(True)
        self.clear_roi_btn.setVisible(bool(self.active_rois))
        self.cam_label.setCursor(Qt.ArrowCursor)
        if hasattr(self, "checking_view"):
            self.checking_view.camera_live_label.setCursor(Qt.ArrowCursor)
        self._set_status("Click '✓ Assign ROI' to add this region; repeat to add more.", AMBER_ACCENT)
        self._render_cam()

    def _on_mouse_press(self, event):
        if not self.drawing_roi:
            return
        click_pos = event.pos()
        if not self._display_img_rect.contains(click_pos):
            return

        if event.button() == Qt.LeftButton:
            self.current_points.append(QPoint(click_pos.x(), click_pos.y()))
            self._render_cam()
        elif event.button() == Qt.RightButton:
            self._finish_roi()

    def _on_camera_live_mouse_press(self, event):
        """Map clicks on Camera View's live label to the displayed image rect."""
        if not self.drawing_roi:
            return
        label = self.checking_view.camera_live_label
        if self._orig_frame_size[0] <= 0 or self._orig_frame_size[1] <= 0:
            return

        # Compute where the aspect-fitted image sits inside camera_live_label
        orig_w, orig_h = self._orig_frame_size
        lbl_w, lbl_h = label.width(), label.height()
        if lbl_w <= 0 or lbl_h <= 0:
            return

        scale = min(lbl_w / orig_w, lbl_h / orig_h)
        disp_w = int(round(orig_w * scale))
        disp_h = int(round(orig_h * scale))
        left = (lbl_w - disp_w) // 2
        top = (lbl_h - disp_h) // 2
        img_rect = QRect(left, top, disp_w, disp_h)

        # Keep _display_img_rect in sync with Camera View so _finish_roi maps accurately
        self._display_img_rect = img_rect

        pos = event.pos()
        if not img_rect.contains(pos):
            return

        if event.button() == Qt.LeftButton:
            self.current_points.append(QPoint(pos.x(), pos.y()))
            self._render_cam()
        elif event.button() == Qt.RightButton:
            self._finish_roi()

        

    def _assign_roi(self):
        if self.pending_roi_pts is None or len(self.pending_roi_pts) < 3:
            self._set_status("⚠ Draw a valid polygon before assigning it", RED_ACCENT)
            return

        self.active_rois.append(self.pending_roi_pts.copy())
        self.pending_roi_pts = None
        self.current_points = []
        self.assign_roi_btn.setVisible(False)
        self.finish_roi_btn.setVisible(False)
        self.clear_roi_btn.setVisible(True)
        self.roi_btn.setText("Add ROI")
        self._sync_roi_with_latest_video()
        self._set_status(
            f"✓ ROI {len(self.active_rois)} added. Add another region or press START.",
            GREEN_ACCENT
        )
        self._render_cam()
        self._draw_layout()

    def _clear_roi(self):
        self.active_rois = []
        self.pending_roi_pts = None
        self.current_points = []
        self.drawing_roi = False
        self.roi_btn.setText("Draw ROI")
        self._sync_roi_with_latest_video()
        self.assign_roi_btn.setVisible(False)
        self.finish_roi_btn.setVisible(False)
        self.clear_roi_btn.setVisible(False)
        self.cam_label.setCursor(Qt.ArrowCursor)
        if hasattr(self, "checking_view"):
            self.checking_view.camera_live_label.setCursor(Qt.ArrowCursor)
        self._set_status("ROIs cleared — detecting full frame", GREEN_ACCENT)
        self._render_cam()
        self._draw_layout()

    def _burn_rois_to_video(self, src_video_path, dst_video_path, rois):
        cap = cv2.VideoCapture(src_video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open source video: {src_video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        orig_w, orig_h = self._orig_frame_size
        sx = (width / orig_w) if orig_w > 0 else 1.0
        sy = (height / orig_h) if orig_h > 0 else 1.0

        os.makedirs(os.path.dirname(dst_video_path), exist_ok=True)
        writer = cv2.VideoWriter(
            dst_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

        bgr_palette = [
            (11, 158, 245),
            (212, 182, 6),
            (250, 139, 167),
            (182, 114, 244),
            (22, 204, 132),
        ]

        polys = []
        for idx, roi in enumerate(rois):
            pts = np.asarray(roi, dtype=np.float32).reshape(-1, 2)
            if len(pts) >= 2:
                scaled_pts = np.column_stack([pts[:, 0] * sx, pts[:, 1] * sy]).astype(np.int32)
                polys.append((idx, scaled_pts.reshape((-1, 1, 2))))

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if polys:
                    overlay = frame.copy()
                    for idx, poly in polys:
                        color = bgr_palette[idx % len(bgr_palette)]
                        if len(poly) >= 3:
                            cv2.fillPoly(overlay, [poly], color)
                        cv2.polylines(
                            frame, [poly], isClosed=len(poly) >= 3,
                            color=color, thickness=2, lineType=cv2.LINE_AA
                        )
                        x0, y0 = int(poly[0][0][0]), int(poly[0][0][1])
                        cv2.putText(
                            frame, f"ROI {idx + 1}",
                            (max(4, x0), max(18, y0 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
                        )
                    cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)
                writer.write(frame)
        finally:
            cap.release()
            writer.release()

        return dst_video_path

    def _sync_roi_with_latest_video(self):
        from pathlib import Path
        from kaggle_bridge.result_cache import attach_roi_to_latest, latest_result

        recent = self._last_cloud_result or latest_result()
        if not recent:
            return

        raw_video = recent.get("raw_video") or recent.get("video") or recent.get("media")
        if not raw_video or not os.path.isfile(raw_video):
            return

        roi_payload = [roi.astype(int).tolist() for roi in self.active_rois]
        raw_path = Path(raw_video)
        roi_out_path = str(raw_path.with_name(f"{raw_path.stem}_with_roi{raw_path.suffix}"))

        if roi_payload:
            rendered = self._burn_rois_to_video(raw_video, roi_out_path, roi_payload)
            attach_roi_to_latest(roi_payload, rendered)
            updated = latest_result()
            if updated:
                self._last_cloud_result = updated
        elif raw_video != recent.get("video"):
            attach_roi_to_latest([], raw_video)
            updated = latest_result()
            if updated:
                self._last_cloud_result = updated

    def _available_spaces_count(self):
        """Return the latest model-confirmed empty-space count, or None if not analyzed."""
        if not self.latest_parking_data:
            return None
        return sum(1 for item in self.latest_parking_data if item.get("status") == "EMPTY")


    def _dashboard_gate_upload(self, gate):
        """Upload an Entry/Exit image or video; recognize plates from sampled video captures."""
        if gate == "entry":
            available = self._available_spaces_count()
            if available is None:
                QMessageBox.warning(
                    self, "Parking Availability Unknown",
                    "Run parking-space detection first. The system cannot confirm available spaces yet, so the entry plate will not be recorded."
                )
                return
            if available <= 0:
                QMessageBox.warning(
                    self, "Parking Full",
                    "There are no available spaces. Entry plate recognition and recording have been blocked."
                )
                return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select {gate.capitalize()} Gate Image or Video",
            "",
            "Media (*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv *.m4v *.webm)"
        )
        if not file_path:
            return

        suffix = os.path.splitext(file_path)[1].lower()
        is_video = suffix in {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
        if is_video:
            cap = cv2.VideoCapture(file_path)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                self._set_status(f"Could not read the {gate} gate video", RED_ACCENT)
                return
            self._start_dashboard_gate_video_preview(gate, file_path)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
            pix = QPixmap.fromImage(image)
        else:
            pix = QPixmap(file_path)

        preview = self.dashboard_gate_labels.get(gate)
        if preview and not pix.isNull():
            preview.setPixmap(pix.scaled(preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        button = self.dashboard_gate_buttons.get(gate)
        if button:
            button.setEnabled(False)
            button.setText("Processing video…" if is_video else "Processing…")
        self._set_status(
            f"Scanning {gate} gate video frames for a plate…" if is_video
            else f"Sending {gate} gate capture to Kaggle GPU for plate recognition…",
            BLUE_ACCENT,
        )

        def worker():
            try:
                result = self.checking_view._recognize_gate_media(file_path, gate=gate)
                self.checking_view.plate_job_finished.emit(gate, result)
            except Exception as exc:
                self.checking_view.plate_job_failed.emit(gate, str(exc))
            finally:
                self._ui_queue.append(("gate_button_enable", gate, None))

        threading.Thread(target=worker, daemon=True).start()

    def _start_dashboard_gate_video_preview(self, gate, video_path):
        old_timer = self.dashboard_gate_video_timers.get(gate)
        if old_timer:
            old_timer.stop()
        old_cap = self.dashboard_gate_video_caps.get(gate)
        if old_cap:
            old_cap.release()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self._set_status(f"Could not open {gate} gate video preview", RED_ACCENT)
            return
        timer = QTimer(self)
        timer.timeout.connect(lambda key=gate: self._advance_dashboard_gate_video(key))
        self.dashboard_gate_video_caps[gate] = cap
        self.dashboard_gate_video_timers[gate] = timer
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        timer.start(max(20, int(1000 / min(fps, 30.0))))

    def _stop_dashboard_gate_video_preview(self, gate):
        timer = self.dashboard_gate_video_timers.pop(gate, None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()
        cap = self.dashboard_gate_video_caps.pop(gate, None)
        if cap is not None:
            cap.release()

    def _advance_dashboard_gate_video(self, gate):
        cap = self.dashboard_gate_video_caps.get(gate)
        label = self.dashboard_gate_labels.get(gate)
        if cap is None or label is None:
            return
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            timer = self.dashboard_gate_video_timers.get(gate)
            if timer:
                timer.stop()
            cap.release()
            self.dashboard_gate_video_caps.pop(gate, None)
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        label.setPixmap(
            QPixmap.fromImage(image).scaled(
                label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )

    
    def _update_camera_view_preview(self):
        """Mirror the main parking inference frame into Camera View."""
        if (
            not hasattr(self, "checking_view")
            or not hasattr(self.checking_view, "camera_live_label")
        ):
            return

        with self._lock:
            frame = (
                None if self._latest_frame is None
                else self._latest_frame.copy()
            )

        if frame is None:
            return

        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape

            image = QImage(
                rgb.data,
                w,
                h,
                ch * w,
                QImage.Format_RGB888
            ).copy()

            # Store the latest frame and use the common rendering function.
            self._cam_pixmap = QPixmap.fromImage(image)

            self._render_cam()

        except Exception as exc:
            print(f"Camera View preview error: {exc}")

    def _clear_dashboard_records(self):
        """Clear records and refresh all parking views."""
        self.checking_view._clear_records()

    def _refresh_parking_views(self):
        self._refresh_all_event_banners()
        self._load_dashboard_records()
        if hasattr(self, "payment_view"):
            self.payment_view.load_records()

    def _load_dashboard_records(self):
        """Load parking transactions into the Dashboard database table."""
        self._refresh_all_event_banners()

        if not hasattr(self, "records_table") or not hasattr(self, "checking_view"):
            return

        query = (
            self.search_entry.text()
            if hasattr(self, "search_entry")
            else ""
        ).strip().upper()

        conn = sqlite3.connect(self.checking_view.db_path)
        cur = conn.cursor()

        cur.execute(
            """
            SELECT
                id,
                plate,
                entry_time,
                exit_time,
                duration,
                fee,
                COALESCE(payment_status, 'UNPAID')
            FROM records
            WHERE UPPER(plate) LIKE ?
            ORDER BY id DESC
            LIMIT 300
            """,
            (f"%{query}%",)
        )

        rows = cur.fetchall()
        conn.close()

        self.records_table.setRowCount(0)

        for index, (rec_id, plate, entry_t, exit_t, duration, fee, payment_status) in enumerate(rows, start=1):

            row = self.records_table.rowCount()
            self.records_table.insertRow(row)

            # Preserve the existing dynamic parking duration calculation.
            display_duration = duration or "—"

            if not exit_t and entry_t:
                try:
                    entered_at = datetime.strptime(
                        entry_t,
                        "%b %d, %Y %I:%M:%S %p"
                    )

                    elapsed_minutes = max(
                        0,
                        int(
                            (datetime.now() - entered_at).total_seconds() // 60
                        )
                    )

                    hours, minutes = divmod(elapsed_minutes, 60)

                    display_duration = (
                        f"{hours}h {minutes}m"
                        if hours
                        else f"{minutes}m"
                    )

                except Exception:
                    display_duration = "In progress"

            elif exit_t and duration:
                digits = "".join(ch for ch in str(duration) if ch.isdigit())
                if digits:
                    total_minutes = int(digits)
                    if total_minutes >= 60:
                        hours, minutes = divmod(total_minutes, 60)
                        display_duration = f"{hours}h {minutes}m"

            # Format the parking fee and apply event discount if eligible.
            matched_event = None
            discount = 0
            orig_fee = int(fee or 0)
            if exit_t and fee is not None:
                orig_fee, discount, final_fee, matched_event = compute_record_pricing(
                    fee, duration, entry_t, exit_t
                )
                display_fee = f"{final_fee:,} MMK"
            elif fee is not None:
                display_fee = f"{orig_fee:,} MMK"
            else:
                display_fee = "—"

            # Display the actual payment status from SQLite.
            display_status = (payment_status or "UNPAID").upper()

            values = [
                str(index),
                plate or "—",
                entry_t or "—",
                exit_t or "Currently parked",
                display_duration,
                display_fee,
                display_status,
            ]

            for col, value in enumerate(values):

                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignCenter)

                # Plate number emphasis.
                if col == 1:
                    item.setFont(QFont("Segoe UI", 10, QFont.Bold))

                # Currently parked indicator.
                if col == 3 and not exit_t:
                    item.setForeground(QColor(AMBER_ACCENT))

                # Persistent glow for event-discounted prices.
                if col == 5 and matched_event is not None:
                    pct = float(matched_event.get("discount_percent", 0.0) or 0.0)
                    tip = (
                        f"{matched_event['name']} Event ({pct:g}% off) | "
                        f"Original: {orig_fee:,} MMK | Discount: -{discount:,} MMK"
                    )
                    apply_table_price_glow(item, True, tip)

                # Payment status color.
                if col == 6:
                    item.setFont(QFont("Segoe UI", 9, QFont.Bold))

                    if display_status == "PAID":
                        item.setForeground(QColor(GREEN_ACCENT))
                    else:
                        item.setForeground(QColor(RED_ACCENT))

                self.records_table.setItem(row, col, item)

        # Keep the Dashboard footer count synchronized with the database.
        if hasattr(self.checking_view, "lbl_footer_count"):
            self.checking_view.lbl_footer_count.setText(
                f"📊  Total Records: {len(rows)}"
            )

    def _on_filter_changed(self):
        # Kept for compatibility with the old segmentation table; the visible
        # dashboard search now filters parking transactions by plate number.
        self._update_stats(None, self.latest_parking_data)
        self._load_dashboard_records()

    def _set_compute_mode(self, mode):
        self.compute_mode = mode
        self.btn_offline_mode.setChecked(mode == "offline")
        self.btn_cloud_mode.setChecked(mode == "cloud")
        if mode == "cloud":
            self._set_status("☁ Cloud mode selected — video inference will run on Kaggle GPU", BLUE_ACCENT)
            self._set_mode_chip("● Kaggle Cloud", "blue")
            self.model_entry.setText("nangkyawtkaythwe/new-model (Kaggle T4)")
        else:
            self._set_status("Offline mode selected — inference will run on this PC", GREEN_ACCENT)
            self._set_mode_chip("● Offline", "green")

    def _on_mode_change(self, mode):
        self.mode = mode
        if mode == "image":
            self.btn_img_mode.setChecked(True); self.btn_vid_mode.setChecked(False)
            self.input_lbl.setText("Input File (Image)"); self._set_mode_chip("● Image Mode", "blue")
        else:
            self.btn_img_mode.setChecked(False); self.btn_vid_mode.setChecked(True)
            self.input_lbl.setText("Input File (Video)"); self._set_mode_chip("● Video Mode", "red")
        self.input_path = ""; self.input_entry.setText(""); self._clear_roi(); self._reset_ui()

    def _reset_ui(self):
        self.kpi_empty.set_value(0, 0); self.kpi_occ.set_value(0, 0); self.kpi_total.set_value(0); self.kpi_fps.set_value("0.0")
        self.table.setRowCount(0); self.latest_parking_data = []
        with self._lock:
            self.slot_registry = []
            self.next_id = 1
            self.mapping_initialized = False
        self._show_empty_map("Parking layout appears after inference\nSelect a model and input, then press Start")

    def _reset_tracking(self):
        with self._lock:
            self.slot_registry = []
            self.mapping_initialized = False
        self.latest_parking_data = []
        self._show_empty_map("Tracking reset\nRun inference to rebuild the parking layout")
        self._set_status("Tracking reset", AMBER_ACCENT)

    def _browse_model(self):
        file, _ = QFileDialog.getOpenFileName(self, "Select YOLO Model", "", "PyTorch Model (*.pt)")
        if not file: return
        self.model_path = file; self.model_entry.setText(os.path.basename(file))
        self._set_status(f"Loading model: {os.path.basename(file)}...", AMBER_ACCENT); self.start_btn.setEnabled(False)
        def _load():
            try:
                self.model = YOLO(file)
                with self._lock:
                    self.slot_registry = []; self.next_id = 1; self.mapping_initialized = False
                self.latest_parking_data = []
                self._ui_queue.append(("status", f"✓ Model loaded: {os.path.basename(file)}", GREEN_ACCENT))
                self._ui_queue.append(("enable_start", None, None))
            except Exception as e:
                self._ui_queue.append(("status", f"✗ Model load failed: {e}", RED_ACCENT))
                self._ui_queue.append(("enable_start", None, None))
        threading.Thread(target=_load, daemon=True).start()

    def _browse_input(self):
        ext = "Images (*.jpg *.jpeg *.png *.bmp *.webp)" if self.mode == "image" else "Videos (*.mp4 *.avi *.mov *.mkv)"
        file, _ = QFileDialog.getOpenFileName(self, f"Select {self.mode.capitalize()}", "", ext)
        if file:
            self.input_path = file; self.input_entry.setText(os.path.basename(file))
            self._set_status(f"{self.mode.capitalize()} loaded"); self._clear_roi()
            if self.mode == "image": self._show_image_preview(file)

    def _show_image_preview(self, path):
        try:
            self._set_cam_array(np.array(Image.open(path).convert("RGB")), QImage.Format_RGB888)
        except Exception as e:
            self._set_status(f"Preview error: {e}", RED_ACCENT)

    def _start_inference(self):
        if self.compute_mode == "cloud":
            if not self.input_path:
                self._set_status("⚠ Select input video file first", AMBER_ACCENT)
                return
            self._start_cloud_inference()
            return
        
        if not self.model_path or not self.input_path:
            self._set_status("⚠ Select model and input file first", AMBER_ACCENT)
            return
        conf = float(self.conf_spin.value())
        self._reset_ui()
        self._show_empty_map("Detecting parking spaces…")
        self.cam_label.clear()
        self._locked_cam_size = self.cam_label.size()
        self._cam_target_size = self._locked_cam_size
        self.start_btn.setEnabled(False); self.roi_btn.setEnabled(False)
        self.assign_roi_btn.setVisible(False); self.clear_roi_btn.setEnabled(False)

        try:
            if self.model is None:
                self._set_status("Loading model...", AMBER_ACCENT); QApplication.processEvents()
                self.model = YOLO(self.model_path)

            if self.mode == "image":
                self._set_status("Running inference...", AMBER_ACCENT); QApplication.processEvents()
                self._run_image(conf, 1)
                self._set_status("✓ Image inference complete", GREEN_ACCENT)
                self.start_btn.setEnabled(True); self.roi_btn.setEnabled(True); self.clear_roi_btn.setEnabled(True)
                self._locked_cam_size = None
            else:
                self._set_status("Starting video inference...", AMBER_ACCENT); QApplication.processEvents()
                self._run_video(conf, 1)
        except Exception as e:
            self._set_status(f"✗ Error: {str(e)}", RED_ACCENT)
            self.start_btn.setEnabled(True); self.roi_btn.setEnabled(True); self.clear_roi_btn.setEnabled(True)
            self._locked_cam_size = None

    def _start_cloud_inference(self):
        if self.mode != "video":
            self._set_status("Cloud mode currently supports video files. Choose Video mode.", AMBER_ACCENT)
            return
        if not self.input_path:
            self._set_status("Select a video first", AMBER_ACCENT)
            return
        try:
            from kaggle_bridge.kaggle_runner import KaggleRunner
        except Exception as exc:
            self._set_status(f"Kaggle bridge import failed: {exc}", RED_ACCENT)
            return

        self._cloud_stop_requested = False
        self._cloud_playing = False
        self._reset_ui()
        self._show_empty_map("Uploading video and detecting parking spaces…")
        self.cam_label.setText("Connecting to Kaggle GPU…")
        self._locked_cam_size = self.cam_label.size()
        self._cam_target_size = self._locked_cam_size
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.roi_btn.setEnabled(False)
        self.clear_roi_btn.setEnabled(False)
        self.last_result_btn.setEnabled(False)
        conf = float(self.conf_spin.value())
        roi_payload = [roi.astype(int).tolist() for roi in self.active_rois]

        def log_callback(message):
            self._ui_queue.append(("status", str(message), BLUE_ACCENT))

        def progress_callback(pct, message):
            self._ui_queue.append(("status", f"Kaggle {pct}% — {message}", BLUE_ACCENT))

        def worker():
            try:
                runner = KaggleRunner(
                    self.input_path,
                    conf=conf,
                    start_id=1,
                    on_log=log_callback,
                    on_progress=progress_callback,
                    should_stop=lambda: self._cloud_stop_requested,
                    rois=roi_payload,
                )
                result = runner.run()
                self._ui_queue.append(("cloud_result", result, None))
            except Exception as exc:
                self._ui_queue.append(("cloud_error", str(exc), None))

        threading.Thread(target=worker, daemon=True).start()

    def _play_last_result(self):
        try:
            from kaggle_bridge.result_cache import latest_result
            result = latest_result()
        except Exception as exc:
            self._set_status(f"Could not read result cache: {exc}", RED_ACCENT)
            return
        if not result:
            self._set_status("No saved Kaggle result yet", AMBER_ACCENT)
            return
        self._display_cloud_result(result, from_cache=True)

    def _display_cloud_result(self, result, from_cache=False):
        media_path = result.get("video") or result.get("media")
        if not media_path or not os.path.isfile(media_path):
            self._set_status("The saved result video could not be found", RED_ACCENT)
            return
        self._last_cloud_result = result
        slots = []
        occupied_ids = set()
        timeline_events = []
        try:
            import json
            slots_path = result.get("slots")
            timeline_path = result.get("timeline")
            if slots_path and os.path.isfile(slots_path):
                with open(slots_path, "r", encoding="utf-8") as fh:
                    slots = json.load(fh)
            if timeline_path and os.path.isfile(timeline_path):
                with open(timeline_path, "r", encoding="utf-8") as fh:
                    timeline_data = json.load(fh)
                changes = (timeline_data.get("changes", [])
                           if isinstance(timeline_data, dict)
                           else timeline_data if isinstance(timeline_data, list) else [])

                probe = cv2.VideoCapture(media_path)
                timeline_fps = (
                    (timeline_data.get("fps") if isinstance(timeline_data, dict) else None)
                    or probe.get(cv2.CAP_PROP_FPS) or 24.0
                )
                frame_count = int(probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                probe.release()
                duration = frame_count / timeline_fps if frame_count else 0.0
                for index, change in enumerate(changes):
                    if not isinstance(change, dict):
                        continue
                    raw_occ = change.get("occ", change.get("occupied_ids", change.get("occupied", [])))
                    if raw_occ is None:
                        raw_occ = []
                    elif isinstance(raw_occ, (int, float)):
                        raw_occ = [raw_occ]
                    elif isinstance(raw_occ, str):
                        raw_occ = [part.strip() for part in raw_occ.split(",") if part.strip()]
                    try:
                        event_occ = {int(value) for value in raw_occ}
                    except (TypeError, ValueError):
                        event_occ = set()

                    raw_frame = next((change[key] for key in
                                      ("f", "frame", "frame_idx", "frame_index", "frame_number", "frame_no", "frame_id")
                                      if change.get(key) is not None), None)
                    raw_time = next((change[key] for key in
                                     ("time", "timestamp", "timestamp_seconds", "time_seconds", "seconds", "elapsed", "ts", "t")
                                     if change.get(key) is not None), None)
                    try:
                        event_time = (float(raw_time) if raw_time is not None
                                      else float(raw_frame) / timeline_fps if raw_frame is not None
                                      else duration * index / max(1, len(changes) - 1))
                    except (TypeError, ValueError):
                        event_time = duration * index / max(1, len(changes) - 1)
                    timeline_events.append({"time": max(0.0, event_time), "occ": event_occ})
                timeline_events.sort(key=lambda event: event["time"])

            if not timeline_events:
                occupied_ids = {
                    int(slot.get("id", -1)) for slot in slots
                    if int(slot.get("cls", 0)) == 1
                }
            self.slot_registry = []
            self.latest_parking_data = []
            for slot in slots:
                restored = dict(slot)
                restored["cls"] = 1 if int(slot.get("id", -1)) in occupied_ids else 0
                restored.setdefault("roi_group", 0)
                self.slot_registry.append(restored)
                self.latest_parking_data.append({
                    "id": restored["id"],
                    "cls": restored["cls"],
                    "status": "OCCUPIED" if restored["cls"] == 1 else "EMPTY",
                    "cx": restored.get("cx", 0), "cy": restored.get("cy", 0),
                    "x1": restored.get("x1", 0), "y1": restored.get("y1", 0),
                    "x2": restored.get("x2", 0), "y2": restored.get("y2", 0),
                    "idx": -1,
                })
            self.next_id = max((int(slot.get("id", 0)) for slot in self.slot_registry), default=0) + 1
            self.mapping_initialized = bool(self.slot_registry)
            if self.slot_registry:
                self._update_stats(None, self.latest_parking_data, (result.get("summary") or {}).get("processing_fps"))
                self._draw_layout()
        except Exception as exc:
            self._set_status(f"Result video loaded; map metadata unavailable: {exc}", AMBER_ACCENT)

        self._cloud_stop_requested = False
        self._cloud_playing = True
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.roi_btn.setEnabled(False)
        self.clear_roi_btn.setEnabled(False)
        self.last_result_btn.setEnabled(True)
        self.cam_label.setText("Playing saved Kaggle result…")
        self._locked_cam_size = self.cam_label.size()
        self._cam_target_size = self._locked_cam_size
        label = "Playing last saved result" if from_cache or result.get("cached") else "Kaggle inference complete — playing result"
        self._set_status(label, GREEN_ACCENT)

        def playback():
            cap = cv2.VideoCapture(media_path)
            if not cap.isOpened():
                self._ui_queue.append(("cloud_error", "Could not open the downloaded result video", None))
                return
            fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            delay = max(0.001, 1.0 / min(fps, 30.0))
            frame_index = 0
            event_index = 0
            current_occupied = set()
            if not timeline_events:
                current_occupied = set(occupied_ids)
            playback_fps = (result.get("summary") or {}).get("processing_fps", fps)
            while self._cloud_playing and not self._cloud_stop_requested:
                ok, frame = cap.read()
                if not ok:
                    break
                elapsed = frame_index / fps
                while (event_index < len(timeline_events)
                       and timeline_events[event_index]["time"] <= elapsed):
                    current_occupied = set(timeline_events[event_index]["occ"])
                    event_index += 1
                frame_status = []
                for slot in self.slot_registry:
                    slot_id = int(slot.get("id", -1))
                    is_occupied = slot_id in current_occupied
                    frame_status.append({
                        "id": slot_id,
                        "cls": int(is_occupied),
                        "status": "OCCUPIED" if is_occupied else "EMPTY",
                        "cx": slot.get("cx", 0), "cy": slot.get("cy", 0),
                        "x1": slot.get("x1", 0), "y1": slot.get("y1", 0),
                        "x2": slot.get("x2", 0), "y2": slot.get("y2", 0),
                        "idx": -1,
                    })
                with self._lock:
                    self._latest_frame = frame
                    self._latest_frame_data = (None, frame_status, playback_fps)
                frame_index += 1
                time.sleep(delay)
            cap.release()
            self._ui_queue.append(("cloud_play_done", None, None))

        threading.Thread(target=playback, daemon=True).start()

    def _run_image(self, conf, start_id):
        result = self.model(self.input_path, conf=conf)[0]
        result = self._filter_roi(result)
        self.latest_parking_data = self.process_detections(result, start_id)
        img = result.orig_img.copy()
        overlay = img.copy()
        color_map = {0: (16, 185, 129), 1: (68, 68, 239)}
        border_map = {0: (5, 150, 105), 1: (40, 40, 200)}

        for det in self.latest_parking_data:
            color = color_map.get(det["cls"], (0, 0, 0))
            border = border_map.get(det["cls"], (0, 0, 0))
            idx = det.get("idx", -1)
            if result.masks is not None and idx != -1 and idx < len(result.masks.xy):
                mask = result.masks.xy[idx].astype(np.int32)
                if len(mask) >= 3:
                    cv2.fillPoly(overlay, [mask], color)
                    cv2.polylines(img, [mask], isClosed=True, color=border, thickness=2, lineType=cv2.LINE_AA)
                else:
                    x1, y1, x2, y2 = map(int, (det["x1"], det["y1"], det["x2"], det["y2"]))
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
                    cv2.rectangle(img, (x1, y1), (x2, y2), border, 2)
            else:
                x1, y1, x2, y2 = map(int, (det["x1"], det["y1"], det["x2"], det["y2"]))
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
                    cv2.rectangle(img, (x1, y1), (x2, y2), border, 2)

        cv2.addWeighted(overlay, 0.40, img, 0.60, 0, img)
        self._draw_slot_id_labels(img, self.latest_parking_data)

        self._set_cam_array(img, QImage.Format_BGR888)
        self._draw_layout()
        self._update_stats(result, self.latest_parking_data)
        slot_count = len(self.latest_parking_data)
        occ = sum(1 for d in self.latest_parking_data if d["status"] == "OCCUPIED")
        self._set_status(f"✓ Image inference complete — {slot_count} slots ({occ} occupied)", GREEN_ACCENT)

    def _run_video(self, conf, start_id):
        self.cap = cv2.VideoCapture(self.input_path)
        if not self.cap.isOpened(): 
            self._set_status("✗ Could not open video file", RED_ACCENT)
            self.start_btn.setEnabled(True); self.roi_btn.setEnabled(True); self.clear_roi_btn.setEnabled(True)
            self._locked_cam_size = None
            return
        
        self.is_playing = True
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._frame_times = []
        self._set_status("▶ Playing video...", AMBER_ACCENT)
        threading.Thread(target=self._process_video, args=(conf, 1), daemon=True).start()

    def _process_video(self, conf, start_id):
        try:
            frame_count = 0
            process_every_n_frames = 4

            while self.is_playing and self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    break

                frame_count += 1
                if frame_count % process_every_n_frames != 0:
                    continue

                results = self.model(frame, conf=conf, verbose=False, stream=True, imgsz=416)

                for result in results:
                    if not self.is_playing:
                        break

                    result = self._filter_roi(result)
                    data = self.process_detections(result, start_id)

                    now = time.time()
                    self._frame_times.append(now)
                    self._frame_times = [t for t in self._frame_times if now - t < 1.5]

                    if now - self._last_update_time > 0.15:
                        self._last_update_time = now

                        img = result.orig_img.copy()
                        overlay = img.copy()

                        for det in data:
                            x1, y1, x2, y2 = map(int, (det["x1"], det["y1"], det["x2"], det["y2"]))
                            if x2 <= x1 or y2 <= y1:
                                continue

                            if det["status"] == "EMPTY":
                                fill_color = (16, 185, 129)
                                border_color = (5, 150, 105)
                            else:
                                fill_color = (68, 68, 239)
                                border_color = (40, 40, 200)

                            idx = det.get("idx", -1)
                            poly = None
                            if (idx != -1 and result.masks is not None
                                    and idx < len(result.masks.xy)):
                                candidate = result.masks.xy[idx].astype(np.int32)
                                if len(candidate) >= 3:
                                    poly = candidate

                            if poly is not None:
                                cv2.fillPoly(overlay, [poly], fill_color)
                                cv2.polylines(img, [poly], True, border_color, 2, cv2.LINE_AA)
                            elif idx != -1:
                                cv2.rectangle(overlay, (x1, y1), (x2, y2), fill_color, -1)
                                cv2.rectangle(img, (x1, y1), (x2, y2), border_color, 2)
                            else:
                                cv2.rectangle(img, (x1, y1), (x2, y2), (210, 220, 235), 1)

                        cv2.addWeighted(overlay, 0.40, img, 0.60, 0, img)
                        self._draw_slot_id_labels(img, data)

                        if not self.is_playing:
                            break

                        self._latest_frame = img.copy()
                        if len(self._frame_times) > 1:
                            span = self._frame_times[-1] - self._frame_times[0]
                            fps = len(self._frame_times) / max(span, 0.001)
                        else:
                            fps = 0.0
                        self._latest_frame_data = (result, data, fps)

            self._ui_queue.append(("video_done", None, None))
        except Exception as e:
            print(f"Error in video thread: {e}")
            self._ui_queue.append(("status", f"✗ Video Error: {str(e)}", RED_ACCENT))
            self._ui_queue.append(("video_done", None, None))

    def _point_in_active_rois(self, x, y):
        if not self.active_rois:
            return True
        point = (float(x), float(y))
        return any(cv2.pointPolygonTest(poly, point, False) >= 0 for poly in self.active_rois)

    def _filter_roi(self, result):
        if not self.active_rois or result.boxes is None:
            return result

        keep = []
        for i, box in enumerate(result.boxes):
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if self._point_in_active_rois(cx, cy):
                keep.append(i)

        if hasattr(result.boxes, "data"):
            result.boxes.data = result.boxes.data[keep]
        if result.masks is not None:
            result.masks.data = result.masks.data[keep]
            result.masks.__dict__.pop("xy", None)
            result.masks.__dict__.pop("xyn", None)
        return result

    def _box_from_mask_or_xyxy(self, result, idx):
        try:
            box = result.boxes[idx]
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            if x2 > x1 and y2 > y1:
                return int(x1), int(y1), int(x2), int(y2)
        except Exception:
            pass
        if result.masks is not None and idx < len(result.masks.xy):
            pts = result.masks.xy[idx]
            if len(pts) > 0:
                return (int(pts[:, 0].min()), int(pts[:, 1].min()),
                        int(pts[:, 0].max()), int(pts[:, 1].max()))
        return 0, 0, 0, 0

    def _class_is_occupied(self, class_id):
        names = getattr(self.model, "names", None)
        try:
            if isinstance(names, dict):
                name = str(names.get(int(class_id), names.get(str(int(class_id)), ""))).strip().lower()
            elif names is not None:
                name = str(names[int(class_id)]).strip().lower()
            else:
                name = ""
        except (IndexError, KeyError, TypeError, ValueError):
            name = ""

        normalized = name.replace("_", " ").replace("-", " ")
        if any(word in normalized for word in
               ("empty", "vacant", "available", "free", "not occupied", "unoccupied")):
            return False
        if any(word in normalized for word in
               ("occupied", "parked", "full", "taken", "busy", "vehicle", "car")):
            return True
        return int(class_id) == 1

    def process_detections(self, result, start_id):
        boxes = result.boxes
        if not self.mapping_initialized and boxes is not None:
            detections = []
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = self._box_from_mask_or_xyxy(result, i)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                roi_group = next(
                    (roi_index for roi_index, roi in enumerate(self.active_rois)
                     if cv2.pointPolygonTest(roi, (float(cx), float(cy)), False) >= 0),
                    0
                )
                raw_cls = int(box.cls[0].item())
                detections.append({"idx": i, "cx": cx, "cy": cy, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "cls": int(self._class_is_occupied(raw_cls)), "roi_group": roi_group})
            if detections:
                heights = sorted(max(1, d["y2"] - d["y1"]) for d in detections)
                median_h = heights[len(heights) // 2]
                row_tolerance = max(10.0, median_h * 0.60)
                by_y = sorted(detections, key=lambda d: (d["cy"], d["cx"]))
                detection_rows = []
                row_centers = []
                for detection in by_y:
                    if not detection_rows or abs(detection["cy"] - row_centers[-1]) > row_tolerance:
                        detection_rows.append([detection])
                        row_centers.append(float(detection["cy"]))
                    else:
                        detection_rows[-1].append(detection)
                        row_centers[-1] = sum(item["cy"] for item in detection_rows[-1]) / len(detection_rows[-1])
                detections = []
                for row in detection_rows:
                    detections.extend(sorted(row, key=lambda d: (d["cx"], d["cy"])))

            if detections:
                with self._lock:
                    for det in detections:
                        self.slot_registry.append({"id": self.next_id, "cx": det["cx"], "cy": det["cy"], "x1": det["x1"], "y1": det["y1"], "x2": det["x2"], "y2": det["y2"], "cls": det["cls"], "missed_frames": 0, "roi_group": det.get("roi_group", 0)})
                        self.next_id += 1
                    self.mapping_initialized = True

        candidates = []
        if boxes is not None:
            detection_boxes = [self._box_from_mask_or_xyxy(result, i) for i in range(len(boxes))]
            for slot_index, slot in enumerate(self.slot_registry):
                for det_index, (box, coordinates) in enumerate(zip(boxes, detection_boxes)):
                    x1, y1, x2, y2 = coordinates
                    det_cx, det_cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    slot_w = max(1.0, float(slot["x2"] - slot["x1"]))
                    slot_h = max(1.0, float(slot["y2"] - slot["y1"]))
                    norm_dist = float(np.hypot((det_cx - slot["cx"]) / (slot_w * 0.65),
                                               (det_cy - slot["cy"]) / (slot_h * 0.65)))
                    sx1, sy1, sx2, sy2 = map(float, (slot["x1"], slot["y1"], slot["x2"], slot["y2"]))
                    ix = max(0.0, min(sx2, float(x2)) - max(sx1, float(x1)))
                    iy = max(0.0, min(sy2, float(y2)) - max(sy1, float(y1)))
                    slot_area = max(1.0, (sx2 - sx1) * (sy2 - sy1))
                    overlap = (ix * iy) / slot_area
                    if norm_dist <= 1.5 or overlap >= 0.08:
                        confidence = float(box.conf[0].item()) if getattr(box, "conf", None) is not None else 0.0
                        match_cost = max(0.0, norm_dist - min(0.75, overlap))
                        occupied = int(self._class_is_occupied(int(box.cls[0].item())))
                        candidates.append((match_cost, -confidence, slot_index, det_index, occupied))
        candidates.sort()
        options_by_slot = {i: [] for i in range(len(self.slot_registry))}
        for dist, neg_conf, slot_index, det_index, cls_id in candidates:
            options_by_slot[slot_index].append((dist, neg_conf, det_index, cls_id))
        slot_order = sorted(
            options_by_slot,
            key=lambda i: (len(options_by_slot[i]),
                           options_by_slot[i][0][0] if options_by_slot[i] else float("inf"), i)
        )
        detection_to_slot = {}

        def try_assign(slot_index, visited_detections):
            for dist, _neg_conf, det_index, cls_id in options_by_slot[slot_index]:
                if det_index in visited_detections:
                    continue
                visited_detections.add(det_index)
                previous = detection_to_slot.get(det_index)
                if previous is None or try_assign(previous[0], visited_detections):
                    detection_to_slot[det_index] = (slot_index, dist, cls_id)
                    return True
            return False

        for slot_index in slot_order:
            try_assign(slot_index, set())
        assigned_slots = {
            slot_index: (dist, cls_id, det_index)
            for det_index, (slot_index, dist, cls_id) in detection_to_slot.items()
        }

        id_list = []
        for slot_index, slot in enumerate(self.slot_registry):
            match = assigned_slots.get(slot_index)
            best_idx = -1
            if match is not None:
                _dist, best_cls, best_idx = match
                slot["cls"] = int(best_cls)
                slot["missed_frames"] = 0
            else:
                slot["missed_frames"] = slot.get("missed_frames", 0) + 1
                if slot["missed_frames"] >= 2:
                    slot["cls"] = 0
            if self.active_rois and not self._point_in_active_rois(slot["cx"], slot["cy"]):
                best_idx = -1
            occupied = bool(slot["cls"])
            id_list.append({"id": slot["id"], "status": "OCCUPIED" if occupied else "EMPTY", "cx": slot["cx"], "cy": slot["cy"], "x1": slot["x1"], "y1": slot["y1"], "x2": slot["x2"], "y2": slot["y2"], "cls": int(occupied), "idx": best_idx})
        return sorted(id_list, key=lambda x: x["id"])

    def _set_cam_array(self, arr, img_format=QImage.Format_BGR888):
        if arr is None: return
        h, w, _ = arr.shape
        q_img = QImage(arr.data, w, h, w * 3, img_format).copy()
        self._cam_pixmap = QPixmap.fromImage(q_img)
        self._render_cam()

    def _render_cam(self):
        if not hasattr(self, "_cam_pixmap") or self._cam_pixmap is None:
            return
        lbl = (
            self.checking_view.camera_live_label
            if hasattr(self, "checking_view") and self.content_stack.currentWidget() is self.checking_view
            else self.cam_label
        )

        if lbl is not self.cam_label:
            target = lbl.size()
        elif self._locked_cam_size is not None and self._locked_cam_size.isValid():
            target = self._locked_cam_size
        else:
            size = lbl.size()
            if self._cam_target_size is None or self._cam_target_size != size:
                self._cam_target_size = size
            target = self._cam_target_size

        if not target.isValid() or target.width() <= 0 or target.height() <= 0:
            return

        scaled = self._cam_pixmap.scaled(
            target, Qt.KeepAspectRatio, Qt.FastTransformation
        )
        x = (target.width() - scaled.width()) // 2
        y = (target.height() - scaled.height()) // 2
        self._display_img_rect = QRect(x, y, scaled.width(), scaled.height())
        self._orig_frame_size = (self._cam_pixmap.width(), self._cam_pixmap.height())

        base_pix = QPixmap(target)
        base_pix.fill(Qt.transparent)
        p = QPainter(base_pix)
        p.drawPixmap(x, y, scaled)
        p.setRenderHint(QPainter.Antialiasing)

        if self._display_img_rect.width() > 0 and self._orig_frame_size[0] > 0:
            scale_x = self._display_img_rect.width() / self._orig_frame_size[0]
            scale_y = self._display_img_rect.height() / self._orig_frame_size[1]
            roi_colors = [QColor("#F59E0B"), QColor("#06B6D4"), QColor("#A78BFA"), QColor("#F472B6"), QColor("#84CC16")]

            for index, roi in enumerate(self.active_rois):
                display_pts = [
                    QPoint(self._display_img_rect.left() + int(pt[0] * scale_x),
                           self._display_img_rect.top() + int(pt[1] * scale_y))
                    for pt in roi
                ]
                color = roi_colors[index % len(roi_colors)]
                p.setPen(QPen(color, 2, Qt.SolidLine))
                p.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 28)))
                p.drawPolygon(QPolygon(display_pts))

            if self.current_points:
                p.setPen(QPen(QColor("#F59E0B"), 2, Qt.SolidLine))
                p.setBrush(QBrush(QColor("#F59E0B")))
                for pt in self.current_points:
                    p.drawEllipse(pt, 4, 4)
                if len(self.current_points) > 1:
                    p.drawPolyline(QPolygon(self.current_points))

            if self.pending_roi_pts is not None:
                pending_pts = [
                    QPoint(self._display_img_rect.left() + int(pt[0] * scale_x),
                           self._display_img_rect.top() + int(pt[1] * scale_y))
                    for pt in self.pending_roi_pts
                ]
                p.setPen(QPen(QColor("#F59E0B"), 2, Qt.DashLine))
                p.setBrush(QBrush(QColor(245, 158, 11, 45)))
                p.drawPolygon(QPolygon(pending_pts))

        p.end()
        lbl.setPixmap(base_pix)

    def _draw_slot_id_labels(self, img, data):
        for det in data:
            if det.get("idx", -1) == -1:
                continue
            x1, y1 = int(det.get("x1", 0)), int(det.get("y1", 0))
            x2, y2 = int(det.get("x2", 0)), int(det.get("y2", 0))
            cx, cy = int(det.get("cx", 0)), int(det.get("cy", 0))
            if not cx and not cy and (x2 > x1 or y2 > y1):
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            label = f"#{det['id']}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.42
            thickness = 1
            (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
            tx = max(2, min(img.shape[1] - tw - 4, cx - tw // 2))
            ty = max(th + 4, min(img.shape[0] - 4, cy + th // 2))
            cv2.rectangle(img, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), (24, 34, 48), -1)
            cv2.putText(img, label, (tx, ty), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    def _draw_layout(self):
        if not self.slot_registry:
            self._show_empty_map("Parking layout appears after inference\nSelect a model and input, then press Start")
            return

        current_status = {
            int(item["id"]): item.get("status")
            for item in self.latest_parking_data
            if "id" in item and "status" in item
        }
        for slot in self.slot_registry:
            status = current_status.get(int(slot["id"]))
            slot["_is_occupied"] = (
                status == "OCCUPIED" if status is not None
                else bool(slot.get("cls", 0))
            )

        slots = [slot for slot in self.slot_registry
                 if slot.get("x2", 0) > slot.get("x1", 0)
                 and slot.get("y2", 0) > slot.get("y1", 0)]
        if not slots:
            self._show_empty_map("No valid parking-space boxes were detected")
            return

        if self.active_rois:
            zone_groups = [[] for _ in self.active_rois]
            orientations = []
            for roi_index, roi in enumerate(self.active_rois):
                points = np.asarray(roi).reshape(-1, 2)
                roi_width = float(points[:, 0].max() - points[:, 0].min())
                roi_height = float(points[:, 1].max() - points[:, 1].min())
                orientations.append("wide" if roi_width > roi_height else "tall")
            for slot in slots:
                cx = float(slot.get("cx", (slot["x1"] + slot["x2"]) / 2.0))
                cy = float(slot.get("cy", (slot["y1"] + slot["y2"]) / 2.0))
                slot["roi_group"] = -1
                for roi_index, roi in enumerate(self.active_rois):
                    if cv2.pointPolygonTest(roi, (cx, cy), False) >= 0:
                        slot["roi_group"] = roi_index
                        zone_groups[roi_index].append(slot)
                        break
            groups = [(f"ZONE {index + 1}", members, orientations[index])
                      for index, members in enumerate(zone_groups)]
        else:
            for slot in slots:
                slot["roi_group"] = 0
            groups = [("DETECTED PARKING LAYOUT", slots, "all")]

        palette = self._map_palette()
        viewport = self.map_scroll.viewport()
        viewport_w = max(180, viewport.width() - 8)
        viewport_h = max(140, viewport.height() - 8)
        zone_mode = bool(self.active_rois)
        
        outer_margin, panel_gap = 12, 14

        wide_groups = [group for group in groups if group[2] == "wide"]
        tall_groups = [group for group in groups if group[2] == "tall"]
        
        if not zone_mode:
            wide_panel_h = 0
            canvas_w, canvas_h = viewport_w, viewport_h
        else:
            wide_panel_h = max(190, min(250, viewport_h - 24))
            num_tall = max(1, len(tall_groups))
            if num_tall <= 2:
                min_zone_width = 180
            else:
                available_w = viewport_w - (outer_margin * 2) - ((num_tall - 1) * panel_gap)
                min_zone_width = max(110, available_w // num_tall)
            
            canvas_w = max(
                viewport_w,
                outer_margin * 2 + len(tall_groups) * min_zone_width
                + max(0, len(tall_groups) - 1) * panel_gap,
            )
            wide_stack_h = (len(wide_groups) * wide_panel_h
                            + max(0, len(wide_groups) - 1) * panel_gap)
            tall_band_h = max(190, viewport_h - outer_margin * 2)
            if wide_groups and tall_groups:
                canvas_h = outer_margin * 2 + wide_stack_h + panel_gap + tall_band_h
            elif wide_groups:
                canvas_h = max(viewport_h, outer_margin * 2 + wide_stack_h)
            else:
                canvas_h = max(viewport_h, outer_margin * 2 + tall_band_h)

        panel_specs = []
        if not zone_mode:
            panel_specs.append((groups[0], outer_margin, outer_margin,
                                canvas_w - 2 * outer_margin, canvas_h - 2 * outer_margin))
        else:
            wide_stack_h = (len(wide_groups) * wide_panel_h
                            + max(0, len(wide_groups) - 1) * panel_gap)
            wide_index = 0
            for group in wide_groups:
                x = outer_margin
                y = outer_margin + wide_index * (wide_panel_h + panel_gap)
                panel_specs.append((group, x, y, canvas_w - 2 * outer_margin, wide_panel_h))
                wide_index += 1
                
            tall_y = outer_margin + wide_stack_h + (panel_gap if wide_groups and tall_groups else 0)
            tall_panel_h = max(100, canvas_h - tall_y - outer_margin)
            
            if tall_groups:
                available_width = canvas_w - (2 * outer_margin) - ((len(tall_groups) - 1) * panel_gap)
                tall_panel_w = available_width // len(tall_groups)
                for index, group in enumerate(tall_groups):
                    x = outer_margin + index * (tall_panel_w + panel_gap)
                    panel_specs.append((group, x, tall_y, tall_panel_w, tall_panel_h))

        pixmap = QPixmap(canvas_w, canvas_h)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        gradient = QLinearGradient(0, 0, canvas_w, canvas_h)
        gradient.setColorAt(0.0, QColor(palette["gradient_start"]))
        gradient.setColorAt(0.52, QColor(palette["gradient_mid"]))
        gradient.setColorAt(1.0, QColor(palette["gradient_end"]))
        painter.fillRect(0, 0, canvas_w, canvas_h, gradient)

        dot = QColor(76, 103, 145, 25 if not self.night_mode else 18)
        painter.setPen(QPen(dot, 1))
        for y in range(14, canvas_h, 28):
            for x in range(14, canvas_w, 28):
                painter.drawPoint(x, y)

        for (title, group_slots, _orientation), panel_x, panel_y, panel_w, panel_h in panel_specs:
            if zone_mode:
                shadow_color = QColor(43, 59, 83, 28 if not self.night_mode else 70)
                painter.setBrush(QBrush(shadow_color))
                painter.setPen(Qt.NoPen)
                painter.drawRoundedRect(panel_x + 2, panel_y + 3, panel_w, panel_h, 12, 12)

                panel_gradient = QLinearGradient(panel_x, panel_y, panel_x, panel_y + panel_h)
                if self.night_mode:
                    panel_gradient.setColorAt(0.0, QColor(39, 56, 80, 238))
                    panel_gradient.setColorAt(1.0, QColor(26, 42, 65, 226))
                    panel_outline = QColor(94, 115, 145, 165)
                else:
                    panel_gradient.setColorAt(0.0, QColor(255, 255, 255, 206))
                    panel_gradient.setColorAt(1.0, QColor(246, 250, 255, 166))
                    panel_outline = QColor(255, 255, 255, 232)
                painter.setBrush(QBrush(panel_gradient))
                painter.setPen(QPen(panel_outline, 1.2))
                painter.drawRoundedRect(panel_x, panel_y, panel_w, panel_h, 12, 12)

            title_h, inner = 25, 10
            painter.setPen(QColor(palette["heading"]))
            painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
            painter.drawText(panel_x + inner, panel_y + 3,
                             panel_w - inner * 2, title_h - 2,
                             Qt.AlignLeft | Qt.AlignVCenter,
                             f"{title}  ·  {len(group_slots)} TOTAL  "
                             f"({sum(not s.get('_is_occupied', False) for s in group_slots)} EMPTY / "
                             f"{sum(bool(s.get('_is_occupied', False)) for s in group_slots)} OCCUPIED)")

            content_x = panel_x + inner
            content_y = panel_y + title_h + inner
            content_w = max(30.0, float(panel_w - inner * 2))
            content_h = max(30.0, float(panel_h - title_h - inner * 2))
            if not group_slots:
                painter.setPen(QColor(palette["muted"]))
                painter.setFont(QFont("Segoe UI", 9))
                painter.drawText(int(content_x), int(content_y), int(content_w), int(content_h),
                                 Qt.AlignCenter, "No parking spaces inside this ROI")
                continue

            min_x = min(float(slot["x1"]) for slot in group_slots)
            max_x = max(float(slot["x2"]) for slot in group_slots)
            min_y = min(float(slot["y1"]) for slot in group_slots)
            max_y = max(float(slot["y2"]) for slot in group_slots)
            span_x, span_y = max(1.0, max_x - min_x), max(1.0, max_y - min_y)
            scale = min(content_w / span_x, content_h / span_y)
            layout_w, layout_h = span_x * scale, span_y * scale
            offset_x = content_x + (content_w - layout_w) / 2.0
            offset_y = content_y + (content_h - layout_h) / 2.0

            for slot in group_slots:
                left = offset_x + (float(slot["x1"]) - min_x) * scale
                top = offset_y + (float(slot["y1"]) - min_y) * scale
                right = offset_x + (float(slot["x2"]) - min_x) * scale
                bottom = offset_y + (float(slot["y2"]) - min_y) * scale
                rect_w, rect_h = max(7.0, right - left), max(7.0, bottom - top)
                occupied = slot["_is_occupied"]
                fill = QColor(palette["occupied"] if occupied else palette["empty"])
                border = QColor(palette["occupied_border"] if occupied else palette["empty_border"])
                painter.setBrush(QBrush(fill))
                painter.setPen(QPen(border, 1.3))
                painter.drawRoundedRect(int(round(left)), int(round(top)),
                                        max(1, int(round(rect_w))), max(1, int(round(rect_h))), 3, 3)
                painter.setPen(QColor(palette["label"]))
                painter.setFont(QFont("Segoe UI", max(6, min(10, int(min(rect_w, rect_h) * 0.40))), QFont.Bold))
                painter.drawText(int(round(left)), int(round(top)),
                                 max(1, int(round(rect_w))), max(1, int(round(rect_h))),
                                 Qt.AlignCenter, str(slot["id"]))

        painter.end()
        self.map_label.setFixedSize(canvas_w, canvas_h)
        self.map_label.setPixmap(pixmap)

    def _update_stats(self, result, data, fps=None):
        total = len(data)
        empty = sum(1 for d in data if d["status"] == "EMPTY")
        occ = total - empty
        
        self.kpi_empty.set_value(empty, empty / total if total > 0 else 0)
        self.kpi_occ.set_value(occ, occ / total if total > 0 else 0)
        self.kpi_total.set_value(total)
        if fps is not None:
            self.kpi_fps.set_value(f"{fps:.1f}")
        elif self.mode == "image":
            self.kpi_fps.set_value("IMG")

        self.map_empty_count.setText(f"Empty: {empty}")
        self.map_occupied_count.setText(f"Occupied: {occ}")

        filter_text = self.search_entry.text().strip().lower()
        empty_only = self.empty_only_check.isChecked()
        filtered_data = [
            d for d in data
            if (not empty_only or d["status"] == "EMPTY")
            and (not filter_text or f"#{d['id']}" in filter_text or str(d["id"]) in filter_text or d["status"].lower() in filter_text)
        ]

        self.table.setRowCount(0)
        for row_idx, d in enumerate(filtered_data):
            self.table.insertRow(row_idx)
            item_id = QTableWidgetItem(f"#{d['id']}")
            item_id.setTextAlignment(Qt.AlignCenter)
            item_id.setFont(QFont("Segoe UI", 10, QFont.Bold))
            
            item_status = QTableWidgetItem("● Free" if d["status"] == "EMPTY" else "● Occupied")
            item_status.setTextAlignment(Qt.AlignCenter)
            item_status.setFont(QFont("Segoe UI", 9, QFont.Bold))
            if d["status"] == "EMPTY":
                item_status.setForeground(QColor("#34D399" if self.night_mode else GREEN_ACCENT))
            else:
                item_status.setForeground(QColor("#FB7185" if self.night_mode else RED_ACCENT))

            item_pos = QTableWidgetItem(f"({d['cx']}, {d['cy']})")
            item_pos.setTextAlignment(Qt.AlignCenter)
            item_pos.setForeground(QColor("#B1BDD0" if self.night_mode else TEXT_MUTED))

            self.table.setItem(row_idx, 0, item_id)
            self.table.setItem(row_idx, 1, item_status)
            self.table.setItem(row_idx, 2, item_pos)
            self.table.setRowHeight(row_idx, 32)

    def _stop_inference(self):
        self._cloud_stop_requested = True
        self._cloud_playing = False
        self.is_playing = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.roi_btn.setEnabled(True)
        self.clear_roi_btn.setEnabled(bool(self.active_rois))
        self.last_result_btn.setEnabled(True)
        self._locked_cam_size = None
        self._set_status("■ Stopped", RED_ACCENT)

    def _drain_ui_queue(self):
        with self._lock:
            latest_frame = self._latest_frame
            latest_data = self._latest_frame_data
            self._latest_frame = None
            self._latest_frame_data = None

        if latest_frame is not None and (self.is_playing or self._cloud_playing):
            self._set_cam_array(latest_frame, QImage.Format_BGR888)
            if latest_data is not None:
                res, data, fps = latest_data
                self.latest_parking_data = data
                self._draw_layout()
                now = time.time()
                if now - self._last_slow_update > 0.25:
                    self._last_slow_update = now
                    self._update_stats(res, data, fps)

        while self._ui_queue:
            try:
                msg_type, arg1, arg2 = self._ui_queue.pop(0)
                if msg_type == "status":
                    self._set_status(arg1, arg2)
                elif msg_type == "enable_start":
                    self.start_btn.setEnabled(True)
                elif msg_type == "gate_button_enable":
                    button = self.dashboard_gate_buttons.get(arg1)
                    if button:
                        button.setEnabled(True)
                        button.setText("＋ Image / Video")
                elif msg_type == "cloud_result":
                    self.stop_btn.setEnabled(False)
                    self.last_result_btn.setEnabled(True)
                    self._display_cloud_result(arg1, from_cache=False)
                elif msg_type == "cloud_error":
                    self._cloud_playing = False
                    self.start_btn.setEnabled(True)
                    self.stop_btn.setEnabled(False)
                    self.roi_btn.setEnabled(True)
                    self.clear_roi_btn.setEnabled(bool(self.active_rois))
                    self.last_result_btn.setEnabled(True)
                    self._locked_cam_size = None
                    self._show_empty_map("Cloud inference failed")
                    self._set_status(f"Cloud error: {arg1}", RED_ACCENT)
                elif msg_type == "cloud_play_done":
                    self._cloud_playing = False
                    self.start_btn.setEnabled(True)
                    self.stop_btn.setEnabled(False)
                    self.roi_btn.setEnabled(True)
                    self.clear_roi_btn.setEnabled(bool(self.active_rois))
                    self.last_result_btn.setEnabled(True)
                    self._locked_cam_size = None
                    self._set_status("Result video finished", GREEN_ACCENT)
                elif msg_type == "video_done":
                    self.is_playing = False
                    self.start_btn.setEnabled(True)
                    self.stop_btn.setEnabled(False)
                    self.roi_btn.setEnabled(True)
                    self.clear_roi_btn.setEnabled(bool(self.active_rois))
                    self._locked_cam_size = None
                    self._set_status("✓ Video inference finished", GREEN_ACCENT)
            except Exception as e:
                print(f"Queue error: {e}")

    def closeEvent(self, event):
        self._stop_inference()
        for timer in self.dashboard_gate_video_timers.values():
            timer.stop()
        for cap in self.dashboard_gate_video_caps.values():
            cap.release()
        self._timer.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("Myanmar Smart Car Parking System")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
