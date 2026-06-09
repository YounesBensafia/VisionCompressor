from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QProgressBar,
    QMessageBox,
    QFileDialog,
    QLineEdit,
    QStackedWidget,
    QComboBox,
    QSpinBox,
    QFrame,
    QSizePolicy,
)
from visioncompressor.gui.workers import BlockMatchingWorker, BatchProcessingWorker
import cv2
import os
import numpy as np
from PyQt6.QtCore import Qt, QTimer, QPropertyAnimation, QRect, pyqtProperty
from visioncompressor.core.reconstructor import create_video_from_reconstructed
from matplotlib import pyplot as plt


STYLE = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #f0f6fc;
    font-family: -apple-system, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
}
QPushButton#primary {
    background-color: #238636;
    border: 1px solid rgba(240, 246, 252, 0.1);
    border-radius: 6px;
    padding: 10px 20px;
    font-size: 13px;
    font-weight: 600;
    color: #ffffff;
}
QPushButton#primary:hover {
    background-color: #2ea043;
}
QPushButton#primary:pressed {
    background-color: #238636;
}
QPushButton#primary:disabled {
    background-color: #21262d;
    color: #484f58;
    border-color: #30363d;
}
QPushButton#secondary {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 10px 20px;
    font-size: 13px;
    font-weight: 600;
    color: #f0f6fc;
}
QPushButton#secondary:hover {
    background-color: #30363d;
}
QPushButton#secondary:pressed {
    background-color: #21262d;
}
QPushButton#danger {
    background-color: #da3633;
    border: 1px solid rgba(240, 246, 252, 0.1);
    border-radius: 6px;
    padding: 10px 20px;
    font-size: 13px;
    font-weight: 600;
    color: #ffffff;
}
QPushButton#danger:hover {
    background-color: #f85149;
}
QPushButton#ghost {
    background-color: transparent;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px 16px;
    font-size: 12px;
    color: #8b949e;
}
QPushButton#ghost:hover {
    color: #f0f6fc;
    border-color: #8b949e;
}
QLineEdit {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 10px 12px;
    font-size: 13px;
    color: #f0f6fc;
}
QLineEdit:focus {
    border-color: #58a6ff;
}
QLineEdit:disabled {
    background-color: #161b22;
    color: #484f58;
}
QProgressBar {
    border: 1px solid #30363d;
    border-radius: 6px;
    text-align: center;
    background-color: #21262d;
    height: 8px;
    font-size: 0px;
}
QProgressBar::chunk {
    background-color: #238636;
    border-radius: 6px;
}
QComboBox {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 13px;
    color: #f0f6fc;
    min-width: 120px;
}
QComboBox:hover {
    border-color: #8b949e;
}
QComboBox::drop-down {
    border: none;
    padding-right: 8px;
}
QComboBox QAbstractItemView {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    selection-background-color: #1f6feb;
    color: #f0f6fc;
}
QSpinBox {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 13px;
    color: #f0f6fc;
    min-width: 80px;
}
QSpinBox:focus {
    border-color: #58a6ff;
}
QSpinBox::up-button, QSpinBox::down-button {
    border: none;
    background: transparent;
}
"""


class DropZone(QFrame):
    def __init__(self, label="", parent=None):
        super().__init__(parent)
        self._label = label
        self._image = None
        self._pixmap = None
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setup_ui()

    def setup_ui(self):
        self.setMinimumSize(220, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("""
            DropZone {
                background-color: #161b22;
                border: 2px dashed #30363d;
                border-radius: 12px;
            }
            DropZone:hover {
                border-color: #58a6ff;
                background-color: #1c2128;
            }
        """)
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(8)

        icon_lbl = QLabel("+")
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet("font-size: 32px; color: #8b949e; background: transparent; border: none;")

        self.text_lbl = QLabel(self._label)
        self.text_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text_lbl.setStyleSheet("font-size: 12px; color: #8b949e; background: transparent; border: none;")

        self.hint_lbl = QLabel("Click or drag & drop")
        self.hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint_lbl.setStyleSheet("font-size: 10px; color: #484f58; background: transparent; border: none;")

        layout.addStretch()
        layout.addWidget(icon_lbl)
        layout.addWidget(self.text_lbl)
        layout.addWidget(self.hint_lbl)
        layout.addStretch()
        self.setLayout(layout)

    def set_image(self, image):
        self._image = image
        if image is not None:
            self.setStyleSheet("""
                DropZone {
                    background-color: #161b22;
                    border: 2px solid #238636;
                    border-radius: 12px;
                }
                DropZone:hover {
                    border-color: #2ea043;
                }
            """)
            h, w = image.shape[:2]
            self.text_lbl.setText(f"Loaded: {w}x{h}")
            self.hint_lbl.setText("Click to replace")
            layout = self.layout()
            if layout.count() > 0:
                item = layout.itemAt(1)
                if item and isinstance(item.widget(), QLabel):
                    item.widget().setText("")
        else:
            self.setStyleSheet("""
                DropZone {
                    background-color: #161b22;
                    border: 2px dashed #30363d;
                    border-radius: 12px;
                }
                DropZone:hover {
                    border-color: #58a6ff;
                }
            """)
            self.text_lbl.setText(self._label)
            self.hint_lbl.setText("Click or drag & drop")
            layout = self.layout()
            if layout.count() > 0:
                item = layout.itemAt(1)
                if item and isinstance(item.widget(), QLabel):
                    item.widget().setText("+")

    def get_image(self):
        return self._image

    def mousePressEvent(self, event):
        file_name, _ = QFileDialog.getOpenFileName(
            self, f"Select {self._label}", "", "Images (*.png *.jpg *.jpeg)"
        )
        if file_name:
            img = cv2.imread(file_name)
            if img is not None:
                self.parent_widget()._on_image_dropped(self._get_type(), img)

    def _get_type(self):
        return "source" if "Source" in self._label else "target"

    def parent_widget(self):
        p = self.parent()
        while p and not hasattr(p, '_on_image_dropped'):
            p = p.parent()
        return p

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith(('.png', '.jpg', '.jpeg')):
                img = cv2.imread(path)
                if img is not None:
                    self.parent_widget()._on_image_dropped(self._get_type(), img)
                    break


class Toast(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("""
            background-color: #21262d;
            border: 1px solid #30363d;
            border-radius: 8px;
            padding: 12px 24px;
            font-size: 13px;
            color: #f0f6fc;
        """)
        self.hide()

    def show_message(self, message, duration=2500):
        self.setText(message)
        self.adjustSize()
        parent = self.parent()
        if parent:
            x = (parent.width() - self.width()) // 2
            self.move(x, 20)
        self.show()
        QTimer.singleShot(duration, self.hide)


class ModeCard(QFrame):
    def __init__(self, title, subtitle, icon_char, color, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(f"""
            ModeCard {{
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 12px;
            }}
            ModeCard:hover {{
                border-color: {color};
                background-color: #1c2128;
            }}
        """)
        layout = QVBoxLayout()
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        icon = QLabel(icon_char)
        icon.setStyleSheet(f"font-size: 28px; color: {color}; background: transparent; border: none;")

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #f0f6fc; background: transparent; border: none;")

        sub_lbl = QLabel(subtitle)
        sub_lbl.setStyleSheet(f"font-size: 12px; color: #8b949e; background: transparent; border: none;")
        sub_lbl.setWordWrap(True)

        layout.addWidget(icon)
        layout.addWidget(title_lbl)
        layout.addWidget(sub_lbl)
        layout.addStretch()
        self.setLayout(layout)


class BlockMatchingGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.source_image = None
        self.target_image = None
        self.block_size = 16
        self.threshold = 24
        self.mode = "ycbcr"
        self.worker = None
        self.selection_image = None
        self.hover_pos = None

        self.setStyleSheet(STYLE)
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("VisionCompressor")
        self.setMinimumSize(780, 620)
        self.resize(860, 680)

        self.central = QWidget()
        self.setCentralWidget(self.central)
        main_layout = QVBoxLayout(self.central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.toast = Toast(self.central)

        self.stacked = QStackedWidget()
        main_layout.addWidget(self.stacked)

        self.create_home_page()
        self.create_single_page()
        self.create_batch_page()

        self.stacked.addWidget(self.home_page)
        self.stacked.addWidget(self.single_page)
        self.stacked.addWidget(self.batch_page)

    def toast_at_parent(self, message, duration=2500):
        self.toast.show_message(message, duration)

    # ── HOME PAGE ────────────────────────────────────────────────

    def create_home_page(self):
        self.home_page = QWidget()
        layout = QVBoxLayout(self.home_page)
        layout.setContentsMargins(48, 60, 48, 48)
        layout.setSpacing(0)

        layout.addStretch(2)

        title = QLabel("VisionCompressor")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 36px; font-weight: 800; color: #f0f6fc; background: transparent;")
        layout.addWidget(title)

        subtitle = QLabel("Block-matching image and video compression")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("font-size: 15px; color: #8b949e; margin-top: 8px; background: transparent;")
        layout.addWidget(subtitle)

        layout.addSpacing(48)

        cards = QHBoxLayout()
        cards.setSpacing(20)

        single_card = ModeCard(
            "Single Frame",
            "Compare two images and visualize block-matching results",
            "1:1", "#58a6ff", self
        )
        batch_card = ModeCard(
            "Batch Processing",
            "Process sequences of frames and reconstruct video",
            ">", "#3fb950", self
        )

        single_card.mousePressEvent = lambda e: self._go_to_page(1)
        batch_card.mousePressEvent = lambda e: self._go_to_page(2)

        cards.addWidget(single_card)
        cards.addWidget(batch_card)
        layout.addLayout(cards)

        layout.addStretch(3)

        footer = QLabel("python main.py  ·  python -m visioncompressor.cli --help")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setStyleSheet("font-size: 11px; color: #484f58; background: transparent;")
        layout.addWidget(footer)

    # ── SINGLE FRAME PAGE ────────────────────────────────────────

    def create_single_page(self):
        self.single_page = QWidget()
        layout = QVBoxLayout(self.single_page)
        layout.setContentsMargins(32, 0, 32, 24)
        layout.setSpacing(16)

        # header
        header = QWidget()
        header.setStyleSheet("background: transparent;")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(0, 0, 0, 0)

        back_btn = QPushButton("←  Home")
        back_btn.setObjectName("ghost")
        back_btn.clicked.connect(lambda: self._go_to_page(0))
        h_layout.addWidget(back_btn)

        h_layout.addStretch()

        page_title = QLabel("Single Frame Processing")
        page_title.setStyleSheet("font-size: 20px; font-weight: 700; background: transparent;")
        h_layout.addWidget(page_title)

        h_layout.addStretch()
        h_layout.addSpacing(80)

        layout.addWidget(header)

        # drop zones
        drops = QHBoxLayout()
        drops.setSpacing(20)

        self.source_zone = DropZone("Source Image")
        self.target_zone = DropZone("Target Image")
        drops.addWidget(self.source_zone)
        drops.addWidget(self.target_zone)
        layout.addLayout(drops, 3)

        # controls
        controls = QFrame()
        controls.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 10px; }")
        c_layout = QHBoxLayout(controls)
        c_layout.setContentsMargins(20, 16, 20, 16)
        c_layout.setSpacing(16)

        c_layout.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["YCrCb (standard)", "BGR (full color)", "Y only (luminance)"])
        self.mode_combo.setStyleSheet("min-width: 160px;")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        c_layout.addWidget(self.mode_combo)

        c_layout.addSpacing(16)

        c_layout.addWidget(QLabel("Block:"))
        self.block_spin = QSpinBox()
        self.block_spin.setRange(4, 64)
        self.block_spin.setValue(16)
        self.block_spin.setSingleStep(4)
        self.block_spin.valueChanged.connect(lambda v: setattr(self, 'block_size', v))
        c_layout.addWidget(self.block_spin)

        c_layout.addWidget(QLabel("Threshold:"))
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setRange(1, 500)
        self.threshold_spin.setValue(24)
        self.threshold_spin.valueChanged.connect(lambda v: setattr(self, 'threshold', v))
        c_layout.addWidget(self.threshold_spin)

        c_layout.addStretch()

        self.single_block_btn = QPushButton("Single Block")
        self.single_block_btn.setObjectName("secondary")
        self.single_block_btn.setEnabled(False)
        self.single_block_btn.clicked.connect(self.process_single_block)
        c_layout.addWidget(self.single_block_btn)

        self.all_blocks_btn = QPushButton("Process All")
        self.all_blocks_btn.setObjectName("primary")
        self.all_blocks_btn.setEnabled(False)
        self.all_blocks_btn.clicked.connect(self.process_all_blocks)
        c_layout.addWidget(self.all_blocks_btn)

        layout.addWidget(controls)

        # progress + status
        progress_row = QHBoxLayout()
        progress_row.setSpacing(12)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(False)
        progress_row.addWidget(self.progress_bar, 1)

        self.status_label = QLabel("Load source and target images to begin")
        self.status_label.setStyleSheet("font-size: 12px; color: #8b949e; background: transparent;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        progress_row.addWidget(self.status_label, 2)

        layout.addLayout(progress_row)

    # ── BATCH PAGE ────────────────────────────────────────────────

    def create_batch_page(self):
        self.batch_page = QWidget()
        layout = QVBoxLayout(self.batch_page)
        layout.setContentsMargins(32, 0, 32, 24)
        layout.setSpacing(16)

        header = QWidget()
        header.setStyleSheet("background: transparent;")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(0, 0, 0, 0)

        back_btn = QPushButton("←  Home")
        back_btn.setObjectName("ghost")
        back_btn.clicked.connect(lambda: self._go_to_page(0))
        h_layout.addWidget(back_btn)

        h_layout.addStretch()

        page_title = QLabel("Batch Processing")
        page_title.setStyleSheet("font-size: 20px; font-weight: 700; background: transparent;")
        h_layout.addWidget(page_title)

        h_layout.addStretch()
        h_layout.addSpacing(80)

        layout.addWidget(header)

        # folders card
        folders_card = QFrame()
        folders_card.setStyleSheet("QFrame { background-color: #161b22; border: 1px solid #30363d; border-radius: 10px; }")
        f_layout = QVBoxLayout(folders_card)
        f_layout.setSpacing(16)
        f_layout.setContentsMargins(24, 20, 24, 20)

        f_layout.addWidget(QLabel("Input & Output Folders"))
        f_layout.addWidget(QLabel("Frame files must be numbered (0.png, 1.png, ...)"))
        for lbl in f_layout.findChildren(QLabel):
            lbl.setStyleSheet("background: transparent;")

        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.input_path = QLineEdit()
        self.input_path.setPlaceholderText("Folder containing frame images...")
        self.input_path.textChanged.connect(self._check_batch_ready)
        input_btn = QPushButton("Browse")
        input_btn.setObjectName("secondary")
        input_btn.clicked.connect(lambda: self._browse_folder(self.input_path, "Input"))
        input_row.addWidget(self.input_path, 1)
        input_row.addWidget(input_btn)
        f_layout.addLayout(input_row)

        output_row = QHBoxLayout()
        output_row.setSpacing(8)
        self.output_path = QLineEdit()
        self.output_path.setPlaceholderText("Folder to save results...")
        self.output_path.textChanged.connect(self._check_batch_ready)
        output_btn = QPushButton("Browse")
        output_btn.setObjectName("secondary")
        output_btn.clicked.connect(lambda: self._browse_folder(self.output_path, "Output"))
        output_row.addWidget(self.output_path, 1)
        output_row.addWidget(output_btn)
        f_layout.addLayout(output_row)

        # batch params
        params_row = QHBoxLayout()
        params_row.setSpacing(16)
        params_row.addWidget(QLabel("Mode:"))
        self.batch_mode_combo = QComboBox()
        self.batch_mode_combo.addItems(["YCrCb (standard)", "BGR (full color)", "Y only (luminance)"])
        params_row.addWidget(self.batch_mode_combo)
        params_row.addSpacing(8)
        params_row.addWidget(QLabel("Block:"))
        self.batch_block_spin = QSpinBox()
        self.batch_block_spin.setRange(4, 64)
        self.batch_block_spin.setValue(16)
        self.batch_block_spin.setSingleStep(4)
        params_row.addWidget(self.batch_block_spin)
        params_row.addSpacing(8)
        params_row.addWidget(QLabel("Threshold:"))
        self.batch_threshold_spin = QSpinBox()
        self.batch_threshold_spin.setRange(1, 500)
        self.batch_threshold_spin.setValue(24)
        params_row.addWidget(self.batch_threshold_spin)
        params_row.addStretch()
        f_layout.addLayout(params_row)

        layout.addWidget(folders_card)

        # progress
        self.batch_progress = QProgressBar()
        self.batch_progress.setTextVisible(False)
        self.batch_status = QLabel("Ready")
        self.batch_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.batch_status.setStyleSheet("font-size: 12px; color: #8b949e; background: transparent;")
        layout.addWidget(self.batch_progress)
        layout.addWidget(self.batch_status)

        # action buttons
        actions = QHBoxLayout()
        actions.setSpacing(12)

        self.process_frames_btn = QPushButton("Process All Frames")
        self.process_frames_btn.setObjectName("primary")
        self.process_frames_btn.setEnabled(False)
        self.process_frames_btn.clicked.connect(self.process_frames)
        actions.addWidget(self.process_frames_btn)

        self.create_video_btn = QPushButton("Create Video")
        self.create_video_btn.setObjectName("danger")
        self.create_video_btn.setEnabled(True)
        self.create_video_btn.clicked.connect(self.create_video)
        actions.addWidget(self.create_video_btn)

        actions.addStretch()
        layout.addLayout(actions)

        layout.addStretch()

    # ── NAVIGATION ────────────────────────────────────────────────

    def _go_to_page(self, index):
        self.stacked.setCurrentIndex(index)
        self.toast.hide()

    def _on_mode_changed(self, idx):
        mapping = {0: "ycbcr", 1: "bgr", 2: "y_only"}
        self.mode = mapping.get(idx, "ycbcr")

    def _on_image_dropped(self, img_type, image):
        if img_type == "source":
            self.source_image = image
            self.source_zone.set_image(image)
        else:
            self.target_image = image
            self.target_zone.set_image(image)
        self._check_images()

    def _check_images(self):
        if self.source_image is not None and self.target_image is not None:
            if self.source_image.shape == self.target_image.shape:
                self.single_block_btn.setEnabled(True)
                self.all_blocks_btn.setEnabled(True)
                self.status_label.setText("Ready to process")
            else:
                QMessageBox.warning(self, "Dimension Mismatch",
                    "Source and target images must have the same dimensions.")
                self.source_image = None
                self.target_image = None
                self.source_zone.set_image(None)
                self.target_zone.set_image(None)

    # ── BATCH HELPERS ─────────────────────────────────────────────

    def _browse_folder(self, line_edit, label):
        folder = QFileDialog.getExistingDirectory(self, f"Select {label} Folder")
        if folder:
            line_edit.setText(folder)

    def _check_batch_ready(self):
        ready = bool(self.input_path.text() and self.output_path.text())
        self.process_frames_btn.setEnabled(ready)

    # ── SINGLE PROCESSING ─────────────────────────────────────────

    def process_single_block(self):
        if self.source_image is None or self.target_image is None:
            return
        self.selection_image = self.target_image.copy()
        cv2.namedWindow("Select Block")
        cv2.setMouseCallback("Select Block", self._mouse_move)
        display = self._draw_grid(self.target_image)
        cv2.imshow("Select Block", display)
        self.status_label.setText("Click a block in the image window...")

    def process_all_blocks(self):
        if self.source_image is None or self.target_image is None:
            return
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.single_block_btn.setEnabled(False)
        self.all_blocks_btn.setEnabled(False)
        self.status_label.setText("Processing all blocks...")

        self.worker = BlockMatchingWorker(
            self.source_image, self.target_image, self.block_size, True
        )
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.finished.connect(self._on_all_blocks_finished)
        self.worker.start()

    def _draw_grid(self, image):
        grid = image.copy()
        h, w = image.shape[:2]
        for x in range(0, w, self.block_size):
            cv2.line(grid, (x, 0), (x, h), (128, 128, 128), 1)
        for y in range(0, h, self.block_size):
            cv2.line(grid, (0, y), (w, y), (128, 128, 128), 1)
        if self.hover_pos:
            x, y = self.hover_pos
            x = (x // self.block_size) * self.block_size
            y = (y // self.block_size) * self.block_size
            cv2.rectangle(grid, (x, y),
                          (x + self.block_size, y + self.block_size),
                          (0, 255, 0), 2)
        return grid

    def _mouse_move(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.hover_pos = (x, y)
            if self.selection_image is not None:
                cv2.imshow("Select Block", self._draw_grid(self.target_image))
        elif event == cv2.EVENT_LBUTTONDOWN:
            cv2.destroyWindow("Select Block")
            self.worker = BlockMatchingWorker(
                self.source_image, self.target_image, self.block_size, False
            )
            self.worker.set_selected_point((x, y))
            self.worker.finished.connect(self._on_single_block_finished)
            self.worker.start()
            self.status_label.setText("Processing selected block...")

    def _on_single_block_finished(self, result):
        mv, residual, reconstructed_block, coords = result
        if mv is not None:
            x, y = coords
            orig = self.target_image[y:y+self.block_size, x:x+self.block_size]
            self._show_results(orig, residual, reconstructed_block)
            self.status_label.setText(f"Motion vector ({x}, {y}): {mv}")
            self.toast_at_parent(f"Motion vector: {mv}")
        self.worker = None

    def _on_all_blocks_finished(self, result):
        _, residual_image, reconstructed_image, _ = result
        self._show_results_full(residual_image, reconstructed_image)
        self.progress_bar.setVisible(False)
        self.single_block_btn.setEnabled(True)
        self.all_blocks_btn.setEnabled(True)
        self.status_label.setText("Processing completed!")
        self.toast_at_parent("All blocks processed successfully!")
        self.worker = None

    def _show_results(self, original_block, residual, reconstructed_block):
        plt.figure(figsize=(15, 5))
        plt.subplot(131)
        plt.imshow(cv2.cvtColor(original_block, cv2.COLOR_BGR2RGB))
        plt.title("Original Block"); plt.axis("off")
        plt.subplot(132)
        rd = cv2.cvtColor(cv2.convertScaleAbs(residual), cv2.COLOR_YCrCb2RGB)
        rd = cv2.cvtColor(rd, cv2.COLOR_RGB2GRAY)
        plt.imshow(rd, cmap="gray")
        plt.title("Residual"); plt.axis("off")
        plt.subplot(133)
        plt.imshow(cv2.cvtColor(reconstructed_block, cv2.COLOR_BGR2RGB))
        plt.title("Reconstructed Block"); plt.axis("off")
        plt.show()

    def _show_results_full(self, residual_image, reconstructed_image):
        rd = cv2.cvtColor(cv2.convertScaleAbs(residual_image), cv2.COLOR_YCrCb2RGB)
        rd = cv2.cvtColor(rd, cv2.COLOR_RGB2GRAY)
        cv2.imwrite("residual_image.png", rd)
        cv2.imwrite("reconstructed_image.png", reconstructed_image)
        plt.figure(figsize=(10, 5))
        plt.subplot(121)
        plt.imshow(rd, cmap="gray")
        plt.title("Residual Image"); plt.axis("off")
        plt.subplot(122)
        plt.imshow(cv2.cvtColor(reconstructed_image, cv2.COLOR_BGR2RGB))
        plt.title("Reconstructed Image"); plt.axis("off")
        plt.show()

    # ── BATCH PROCESSING ──────────────────────────────────────────

    def process_frames(self):
        input_folder = self.input_path.text()
        output_folder = self.output_path.text()

        self.process_frames_btn.setEnabled(False)
        self.batch_status.setText("Processing frames...")
        self.batch_progress.setValue(0)

        idx = self.batch_mode_combo.currentIndex()
        mode = {0: "ycbcr", 1: "bgr", 2: "y_only"}[idx]
        self.batch_worker = BatchProcessingWorker(
            input_folder, output_folder,
            self.batch_block_spin.value(), self.batch_threshold_spin.value(), mode
        )
        self.batch_worker.progress.connect(self._update_batch_progress)
        self.batch_worker.finished.connect(self._on_batch_finished)
        self.batch_worker.error.connect(self._on_batch_error)
        self.batch_worker.start()

    def _update_batch_progress(self, info):
        pct, text = info
        self.batch_progress.setValue(pct)
        self.batch_status.setText(text)

    def _on_batch_finished(self):
        self.batch_status.setText("Processing completed successfully!")
        self.batch_progress.setValue(100)
        self.process_frames_btn.setEnabled(True)
        self.create_video_btn.setEnabled(True)
        self.batch_worker = None
        self.toast_at_parent("Batch processing complete!")

    def _on_batch_error(self, msg):
        self.batch_status.setText(f"Error: {msg}")
        self.process_frames_btn.setEnabled(True)
        self.batch_worker = None
        QMessageBox.critical(self, "Error", msg)

    def create_video(self):
        output_folder = self.output_path.text()
        reconstructed = os.path.join(output_folder, "reconstructed")
        video_path = os.path.join(output_folder, "reconstructed_video.avi")
        create_video_from_reconstructed(reconstructed, video_path, fps=30)
        self.toast_at_parent(f"Video saved as {video_path}")
