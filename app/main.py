try:
    import pyi_splash # type: ignore
except ImportError:
    pyi_splash = None

import sys, os, traceback, time, json, subprocess
from datetime import datetime
from types import SimpleNamespace

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot, QTimer, QSize
from PySide6.QtGui import QFont, QTextCursor, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QTextEdit
)

from TalkNet_ASD.utils.helpers import cleanup_run_resources, get_resource_path, terminate_process_tree
from TalkNet_ASD.utils.ratios import DEFAULT_RATIO, ratio_names, ratio_setting, saved_ratio_names

CONFIG_PATH = os.path.join(
    os.path.expanduser("~"),
    "TalkNetUI",
    "params.json"
)

DEFAULT_PARAMS = {
    "fps": 25,
    "panDeadzoneWidth": 0.125,
    "panResponse": 0.95,
    "faceCropScale": 0.4,
    "faceDetDownscale": 0.6,
    "minFaceSizePx": 1,
    "minAvgFaceSizeRatio": 0.65,
    "faceEmbeddingSimThreshold": 0.35,
    "outputDir": "outputs",
    "startSec": 0,
    "durationSec": 0,
    "minShotDurationSec": 1.5,
    "numWorkers": 6,
    "resourceMode": "balanced",
    "minFreeRamGb": 2.0,
    "useGpuFaceDetection": True,
    "torchGpuMemoryFraction": 0.85,
    "minTrackFrames": 3,
    "maxMissedDetSec": 5.0,
    "premiereMaxPixelError": 20,
    "premiereEmaAlpha": 0.08,
    "blurCheck": False,
    "debug": False,
    "ratio": DEFAULT_RATIO,
    "sceneFaces9x16": False,
    "sceneFaces1x1": True,
    "sceneFaces4x5": True,
    "sceneFaceMaxDistance9x16": 1.0,
    "sceneFaceMaxDistance1x1Ui": 1.0,
    "sceneFaceMaxDistance4x5Ui": 1.0,
    "sceneFaceOutsideMaxDistance9x16": 1.0,
    "sceneFaceOutsideMaxDistance1x1Ui": 1.0,
    "panDeadzoneWidth1x1Enabled": True,
    "panDeadzoneWidth1x1": 0.15,
    "panResponse1x1Enabled": False,
    "panResponse1x1": 0.95,
    "premiereMaxPixelError1x1Enabled": False,
    "premiereMaxPixelError1x1": 20,
    "premiereEmaAlpha1x1Enabled": False,
    "premiereEmaAlpha1x1": 0.08,
    "minShotDurationSec1x1Enabled": False,
    "minShotDurationSec1x1": 1.5,
    "sceneFaceOutsideMaxDistance4x5Ui": 1.0,
    "panDeadzoneWidth4x5Enabled": True,
    "panDeadzoneWidth4x5": 0.15,
    "panResponse4x5Enabled": False,
    "panResponse4x5": 0.95,
    "premiereMaxPixelError4x5Enabled": False,
    "premiereMaxPixelError4x5": 20,
    "premiereEmaAlpha4x5Enabled": False,
    "premiereEmaAlpha4x5": 0.08,
    "minShotDurationSec4x5Enabled": False,
    "minShotDurationSec4x5": 1.5,
}


class NoScrollSpinBox(QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class NoScrollDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class Card(QFrame):
    def __init__(self, title: str, subtitle: str = ""):
        super().__init__()
        self.setObjectName("card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title_label = QLabel(title)
        title_label.setObjectName("cardTitle")
        layout.addWidget(title_label)

        if subtitle:
            subtitle_label = QLabel(subtitle)
            subtitle_label.setObjectName("cardSubtitle")
            subtitle_label.setWordWrap(True)
            layout.addWidget(subtitle_label)

        self.body = QWidget()
        self.body_layout = QGridLayout(self.body)
        self.body_layout.setHorizontalSpacing(16)
        self.body_layout.setVerticalSpacing(12)
        self.body_layout.setContentsMargins(0, 8, 0, 0)

        layout.addWidget(self.body)

def set_windows_app_user_model_id():
    if sys.platform != "win32":
        return

    try:
        import ctypes

        app_id = "KhalilWork.AutoReframer"
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def load_app_icon() -> QIcon:
    icon = QIcon()
    icon_path = get_resource_path("assets/icon.ico")

    if os.path.exists(icon_path):
        for size in (16, 24, 32, 48, 64, 128, 256):
            icon.addFile(icon_path, QSize(size, size))

    return icon

class RunWorker(QObject):
    finished = Signal(int)
    failed = Signal(str)
    log = Signal(str)

    def __init__(self, common_args: dict, input_videos: list[str], batch_id: str | None = None):
        super().__init__()
        self.common_args = common_args
        self.input_videos = input_videos
        self.batch_id = batch_id
        self.process = None
        self.was_cancelled = False

    def cancel(self):
        self.was_cancelled = True
        self._kill_process_tree()

    def _kill_process_tree(self):
        terminate_process_tree(self.process)

    def _cleanup_cancelled_run(self, config: dict):
        output_dir = config.get("outputDir") or "outputs"
        batch_id = config.get("batchId")
        input_videos = config.get("inputVideos") or []
        target_dir = os.path.join(output_dir, batch_id) if batch_id else output_dir

        for path in input_videos:
            input_video = os.path.splitext(os.path.basename(path))[0]
            save_path = os.path.join(target_dir, input_video)
            cleanup_args = SimpleNamespace(
                savePath=save_path,
                pyaviPath=os.path.join(save_path, "pyavi"),
                pyframesPath=os.path.join(save_path, "pyframes"),
                pyworkPath=os.path.join(save_path, "pywork"),
                pycropPath=os.path.join(save_path, "pycrop"),
            )
            cleanup_run_resources(cleanup_args, release_memory=False)

    @Slot()
    def run(self):
        try:
            mode = "single" if len(self.input_videos) == 1 else "batch"
            if mode == "batch" and self.batch_id is None:
                self.batch_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

            config = {
                "mode": mode,
                "inputVideos": self.input_videos,
                "inputVideo": os.path.splitext(os.path.basename(self.input_videos[0]))[0] if mode == "single" else None,
                "batchId": self.batch_id,
                **self.common_args,
            }

            if getattr(sys, "frozen", False):
                cmd = [
                    sys.executable,
                    "--worker",
                    "--config",
                    json.dumps(config, separators=(",", ":")),
                ]
            else:
                cmd = [
                    sys.executable,
                    "-m", "app.main",
                    "--worker",
                    "--config",
                    json.dumps(config, separators=(",", ":")),
                ]

            if self.was_cancelled:
                self._cleanup_cancelled_run(config)
                self.finished.emit(-1)
                return

            popen_kwargs = {}
            if sys.platform == "win32":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 0
                popen_kwargs["creationflags"] = (
                    subprocess.CREATE_NEW_PROCESS_GROUP
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
                popen_kwargs["startupinfo"] = startupinfo
            else:
                popen_kwargs["start_new_session"] = True

            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                **popen_kwargs,
            )

            if self.was_cancelled:
                self._kill_process_tree()

            for line in self.process.stdout:
                self.log.emit(line.rstrip())

            self.process.wait()
            if self.was_cancelled:
                self._cleanup_cancelled_run(config)
            self.finished.emit(0 if self.process.returncode == 0 else (-1 if self.was_cancelled else self.process.returncode))

        except Exception as e:
            error_text = f"Error: {str(e)}\n\n{traceback.format_exc()}"
            self.log.emit(error_text)
            self.failed.emit(error_text)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AutoReframer-Enhanced")
        self.resize(920, 780)

        self._start_time = None
        self._close_after_cancel = False

        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.update_elapsed_time)

        outer = QWidget()
        self.setCentralWidget(outer)

        main_layout = QVBoxLayout(outer)
        main_layout.setContentsMargins(24, 24, 24, 24)
        main_layout.setSpacing(16)

        self.header_card = self._build_header()
        main_layout.addWidget(self.header_card)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.NoFrame)
        main_layout.addWidget(self.scroll, 1)

        scroll_container = QWidget()
        self.scroll.setWidget(scroll_container)

        self.scroll_layout = QVBoxLayout(scroll_container)
        self.scroll_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_layout.setSpacing(16)

        self.scroll_layout.addWidget(self._build_main_settings_card())
        self.scroll_layout.addWidget(self._build_advanced_card())
        self.scroll_layout.addWidget(self._build_output_card())
        self.scroll_layout.addStretch()

        self.log_card = QFrame()
        self.log_card.setObjectName("card")
        log_layout = QVBoxLayout(self.log_card)

        log_title = QLabel("Logs")
        log_title.setObjectName("cardTitle")
        log_layout.addWidget(log_title)

        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setObjectName("logOutput")
        self.log_output.setMinimumHeight(160)
        self.log_output.setMaximumHeight(200)

        log_layout.addWidget(self.log_output)

        main_layout.addWidget(self.log_card)

        self.footer_card = self._build_footer()
        main_layout.addWidget(self.footer_card)
        self.log_card.setVisible(False)

        self.sceneFaces.stateChanged.connect(self.on_scene_faces_changed)
        self.sceneFaces1x1.stateChanged.connect(self.on_scene_faces_changed)
        self.sceneFaces4x5.stateChanged.connect(self.on_scene_faces_changed)
        self.advanced_toggle.stateChanged.connect(self.on_advanced_toggled)
        self.ratio_9_16.stateChanged.connect(self.on_ratio_changed)
        self.ratio_1_1.stateChanged.connect(self.on_ratio_changed)
        self.ratio_4_5.stateChanged.connect(self.on_ratio_changed)

        self.apply_styles()
        self.load_params()
        self.on_scene_faces_changed()
        self.on_advanced_toggled()
        self.on_ratio_changed()

    def _build_header(self) -> QWidget:
        card = QFrame()
        card.setObjectName("heroCard")

        layout = QHBoxLayout(card)
        layout.setContentsMargins(24, 20, 24, 20)

        left = QVBoxLayout()
        left.setSpacing(4)

        title = QLabel("AutoReframer")
        title.setObjectName("heroTitle")

        subtitle = QLabel("Clean single-video and batch reframing tool")
        subtitle.setObjectName("heroSubtitle")
        subtitle.setWordWrap(True)

        left.addWidget(title)
        left.addWidget(subtitle)

        layout.addLayout(left)
        layout.addStretch()

        self.top_status = QLabel("Ready")
        self.top_status.setObjectName("statusReady")
        self.top_status.setAlignment(Qt.AlignCenter)
        self.top_status.setFixedWidth(110)
        self.top_status.setFixedHeight(34)
        layout.addWidget(self.top_status)

        return card

    def _build_main_settings_card(self) -> QWidget:
        card = Card("Main Settings", "Keep the essentials visible and hide the rest.")
        grid = card.body_layout

        self.inputVideoPath = None
        self.inputVideoPaths = []
        self.inputVideoName = QLabel("None")
        self.inputVideoName.setObjectName("pathDisplay")

        self.browseInputVideoBtn = QPushButton("Browse Videos")
        self.browseInputVideoBtn.clicked.connect(self.browse_input_video)

        input_video_row = QHBoxLayout()
        input_video_row.addWidget(self.inputVideoName, 1)
        input_video_row.addWidget(self.browseInputVideoBtn)

        input_video_widget = QWidget()
        input_video_widget.setLayout(input_video_row)

        self.batchId = QLineEdit()
        self.batchId.setPlaceholderText("Optional")

        self.outputDirPath = "outputs"

        self.outputDirLabel = QLabel(self.outputDirPath)
        self.outputDirLabel.setObjectName("pathDisplay")
        self.browseOutputDirBtn = QPushButton("Browse Folder")
        self.browseOutputDirBtn.clicked.connect(self.browse_output_folder)

        output_dir_row = QHBoxLayout()
        output_dir_row.addWidget(self.outputDirLabel, 1)
        output_dir_row.addWidget(self.browseOutputDirBtn)

        self.outputDirWidget = QWidget()
        self.outputDirWidget.setLayout(output_dir_row)

        self.fps = self.make_spin(1, 240, 25)
        self.panDeadzoneWidth = self.make_double(0.0, 1.0, 3, 0.125)
        self.panResponse = self.make_double(0.0, 1.0, 2, 0.95)
        self.faceCropScale = self.make_double(0.1, 16.0, 2, 0.40)
        self.premiereMaxPixelError = self.make_spin(0, 1000, 20)
        self.premiereEmaAlpha = self.make_double(0.0, 1.0, 3, 0.08)
        self.blurCheck = QCheckBox("Enable CPBD blurriness detection (increases processing time and resource usage)")
        self.debug = QCheckBox("Enable debug output mode")

        self.add_row(grid, 0, "Input Video", input_video_widget, "Select one video for a single run, or multiple videos for a batch run.")
        self.add_row(grid, 1, "Output Folder", self.outputDirWidget, "Directory where outputs are written.")
        self.add_row(grid, 2, "Batch ID", self.batchId, "Optional custom identifier for grouping output.")

        return card

    def _build_advanced_card(self) -> QWidget:
        self.advanced_card = Card("Advanced Settings", "Less-used controls for engineering or special cases.")
        grid = self.advanced_card.body_layout

        self.advanced_toggle = QCheckBox("Show Advanced Settings")
        grid.addWidget(self.advanced_toggle, 0, 0, 1, 2)

        self.advanced_body = QWidget()
        self.advanced_body_layout = QGridLayout(self.advanced_body)
        self.advanced_body_layout.setHorizontalSpacing(16)
        self.advanced_body_layout.setVerticalSpacing(8)
        self.advanced_body_layout.setContentsMargins(0, 4, 0, 0)

        self.bulk_advanced_container = QWidget()
        container_layout = QVBoxLayout(self.bulk_advanced_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(12)
        container_layout.addWidget(self.advanced_body)

        grid.addWidget(self.bulk_advanced_container, 1, 0, 1, 2)

        main_output_dir_path = self.outputDirPath
        main_output_dir_label = self.outputDirLabel
        main_browse_output_dir_btn = self.browseOutputDirBtn
        main_output_dir_widget = self.outputDirWidget

        self.outputDirPath = "outputs"

        self.outputDirLabel = QLabel(self.outputDirPath)
        self.outputDirLabel.setObjectName("pathDisplay")
        self.browseOutputDirBtn = QPushButton("Browse Folder")
        self.browseOutputDirBtn.clicked.connect(self.browse_output_folder)

        output_dir_row = QHBoxLayout()
        output_dir_row.addWidget(self.outputDirLabel, 1)
        output_dir_row.addWidget(self.browseOutputDirBtn)

        self.outputDirWidget = QWidget()
        self.outputDirWidget.setLayout(output_dir_row)

        self.startSec = self.make_spin(0, 999999, 0)
        self.durationSec = self.make_spin(0, 999999, 0)
        self.minShotDurationSec = self.make_double(0.0, 999999.0, 2, 1.5)
        self.faceDetDownscale = self.make_double(0.1, 2.0, 2, 0.6)
        self.minFaceSizePx = self.make_spin(1, 1000, 1)
        self.minAvgFaceSizeRatio = self.make_double(0.0, 1.0, 2, 0.65)
        self.faceEmbeddingSimThreshold = self.make_double(0.0, 1.0, 2, 0.35)
        self.numWorkers = self.make_spin(1, 64, 6)
        self.resourceMode = QComboBox()
        self.resourceMode.addItems(["balanced", "conservative", "performance"])
        self.minFreeRamGb = self.make_double(0.0, 256.0, 1, 2.0)
        self.useGpuFaceDetection = QCheckBox("Use GPU when available")
        self.useGpuFaceDetection.setChecked(True)
        self.torchGpuMemoryFraction = self.make_double(0.0, 1.0, 2, 0.85)
        self.minTrackFrames = self.make_spin(3, 100000, 3)
        self.maxMissedDetSec = self.make_double(0.0, 999999.0, 2, 5)
        self.outputDirPath = main_output_dir_path
        self.outputDirLabel = main_output_dir_label
        self.browseOutputDirBtn = main_browse_output_dir_btn
        self.outputDirWidget = main_output_dir_widget

        self.add_row(self.advanced_body_layout, 0, "FPS (1-240)", self.fps, "Frames per second used for processing.")
        self.add_row(self.advanced_body_layout, 1, "Pan Deadzone Width (0-1)", self.panDeadzoneWidth, "Face can move inside this zone before camera pans.")
        self.add_row(self.advanced_body_layout, 2, "Pan Response (0-1)", self.panResponse, "Higher values follow faster.")
        self.add_row(self.advanced_body_layout, 3, "Face Crop Scale (>=0.1)", self.faceCropScale, "How much to expand the face crop.")
        self.add_row(self.advanced_body_layout, 4, "Start Time (sec)", self.startSec, "Start time of the segment to process.")
        self.add_row(self.advanced_body_layout, 5, "Duration (sec, 0 = full)", self.durationSec, "Use 0 to process the full video (disables 'Start Time' parameter).")
        self.add_row(self.advanced_body_layout, 6, "Min Shot Duration (>=0)", self.minShotDurationSec, "Minimum allowed shot length in seconds.")
        self.add_row(self.advanced_body_layout, 7, "Face Det Downscale (0.1-2.0)", self.faceDetDownscale, "Downscale for face detection (speed/accuracy tradeoff).")
        self.add_row(self.advanced_body_layout, 8, "Min Face Size (px)", self.minFaceSizePx, "Minimum face size in pixels to accept.")
        self.add_row(self.advanced_body_layout, 9, "Min Avg Face Size Ratio (0-1)", self.minAvgFaceSizeRatio, "Minimum face size relative to the average tracked face size.")
        self.add_row(self.advanced_body_layout, 10, "Face Embedding Sim Threshold (0-1)", self.faceEmbeddingSimThreshold, "Minimum face embedding similarity used when IOU tracking fails.")
        self.add_row(self.advanced_body_layout, 11, "Premiere Max Pixel Error", self.premiereMaxPixelError, "Max pixel deviation for Premiere keyframes.")
        self.add_row(self.advanced_body_layout, 12, "Premiere EMA Alpha", self.premiereEmaAlpha, "Smoothing alpha for Premiere output.")
        self.add_row(self.advanced_body_layout, 13, "Workers (1-64)", self.numWorkers, "Parallel workers used by the pipeline to extract the video frames.")
        self.add_row(self.advanced_body_layout, 14, "Resource Mode", self.resourceMode, "Balanced keeps moderate safeguards, conservative backs off more aggressively, performance minimizes throttling.")
        self.add_row(self.advanced_body_layout, 15, "Min Free RAM to Keep (GB)", self.minFreeRamGb, "If free RAM drops below this target, heavy stages wait briefly and worker usage is reduced.")
        self.add_row(self.advanced_body_layout, 16, "Use GPU for Face Detection", self.useGpuFaceDetection, "Turn this off to force InsightFace face detection onto the CPU.")
        self.add_row(self.advanced_body_layout, 17, "PyTorch GPU Memory Fraction", self.torchGpuMemoryFraction, "Target fraction of total GPU memory reserved for PyTorch in this process. Use 0 to leave PyTorch uncapped.")
        self.add_row(self.advanced_body_layout, 18, "Min Track Frames (>=3)", self.minTrackFrames, "Minimum frames required to keep a face track.")
        self.add_row(self.advanced_body_layout, 19, "Max Missed Det (sec, >=0)", self.maxMissedDetSec, "Maximum gap before a track is terminated.")

        advanced_flags = QWidget()
        advanced_flags_layout = QVBoxLayout(advanced_flags)
        advanced_flags_layout.setContentsMargins(0, 0, 0, 0)
        advanced_flags_layout.setSpacing(6)
        advanced_flags_layout.addWidget(self.blurCheck)
        advanced_flags_layout.addWidget(self.debug)

        self.add_row(self.advanced_body_layout, 20, "Processing Options", advanced_flags, "Optional processing diagnostics and checks.")

        self.overrides_card_1x1 = self._build_ratio_overrides_card("1:1", "1x1")
        self.overrides_card_4x5 = self._build_ratio_overrides_card("4:5", "4x5")
        container_layout.addWidget(self.overrides_card_1x1)
        container_layout.addWidget(self.overrides_card_4x5)

        self.bulk_advanced_container.setVisible(False)
        return self.advanced_card

    def _build_output_card(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        card_9_16 = Card("9:16", "Controls used for vertical output.")
        grid_9_16 = card_9_16.body_layout

        self.ratio_9_16 = QCheckBox("Enable 9:16")
        self.sceneFaces9x16 = QCheckBox("Fit all or most faces in crop")
        self.sceneFaceMaxDistance9x16 = self.make_double(0.0, 10.0, 2, 1.00)
        self.sceneFaceOutsideMaxDistance9x16 = self.make_double(0.0, 10.0, 2, 1.00)

        self.add_row(grid_9_16, 0, "Output", self.ratio_9_16, "Enable 9:16 output.")
        grid_9_16.addWidget(self._label("Scene Faces"), 1, 0)
        grid_9_16.addWidget(self.sceneFaces9x16, 1, 1)
        self.add_row(
            grid_9_16,
            2,
            "Scene Face Max Distance (>=0)",
            self.sceneFaceMaxDistance9x16,
            "Maximum face-group spread to try fitting in the crop, as a crop width ratio."
        )
        self.add_row(
            grid_9_16,
            3,
            "Outside Face Max Distance (>=0)",
            self.sceneFaceOutsideMaxDistance9x16,
            "Maximum center spread for outside scene faces that spoke in the scene, as a crop width ratio."
        )

        card_1_1 = Card("1:1", "Controls used for square output.")
        grid_1_1 = card_1_1.body_layout

        self.ratio_1_1 = QCheckBox("Enable 1:1")
        self.sceneFaces1x1 = QCheckBox("Fit all or most faces in crop")
        self.sceneFaces1x1.setChecked(True)
        self.sceneFaceMaxDistance1x1Ui = self.make_double(0.0, 10.0, 2, 1.00)
        self.sceneFaceOutsideMaxDistance1x1Ui = self.make_double(0.0, 10.0, 2, 1.00)

        self.add_row(grid_1_1, 0, "Output", self.ratio_1_1, "Enable 1:1 output.")
        grid_1_1.addWidget(self._label("Scene Faces"), 1, 0)
        grid_1_1.addWidget(self.sceneFaces1x1, 1, 1)
        self.add_row(
            grid_1_1,
            2,
            "Scene Face Max Distance (>=0)",
            self.sceneFaceMaxDistance1x1Ui,
            "Maximum face-group spread to try fitting in the crop, as a crop width ratio."
        )
        self.add_row(
            grid_1_1,
            3,
            "Outside Face Max Distance (>=0)",
            self.sceneFaceOutsideMaxDistance1x1Ui,
            "Maximum center spread for outside scene faces that spoke in the scene, as a crop width ratio."
        )

        card_4_5 = Card("4:5", "Controls used for 4:5 portrait output.")
        grid_4_5 = card_4_5.body_layout

        self.ratio_4_5 = QCheckBox("Enable 4:5")
        self.sceneFaces4x5 = QCheckBox("Fit all or most faces in crop")
        self.sceneFaces4x5.setChecked(True)
        self.sceneFaceMaxDistance4x5Ui = self.make_double(0.0, 10.0, 2, 1.00)
        self.sceneFaceOutsideMaxDistance4x5Ui = self.make_double(0.0, 10.0, 2, 1.00)

        self.add_row(grid_4_5, 0, "Output", self.ratio_4_5, "Enable 4:5 output.")
        grid_4_5.addWidget(self._label("Scene Faces"), 1, 0)
        grid_4_5.addWidget(self.sceneFaces4x5, 1, 1)
        self.add_row(
            grid_4_5,
            2,
            "Scene Face Max Distance (>=0)",
            self.sceneFaceMaxDistance4x5Ui,
            "Maximum face-group spread to try fitting in the crop, as a crop width ratio."
        )
        self.add_row(
            grid_4_5,
            3,
            "Outside Face Max Distance (>=0)",
            self.sceneFaceOutsideMaxDistance4x5Ui,
            "Maximum center spread for outside scene faces that spoke in the scene, as a crop width ratio."
        )

        self.sceneFaces = self.sceneFaces9x16
        self.sceneFaceMaxDistance = self.sceneFaceMaxDistance9x16

        layout.addWidget(card_9_16)
        layout.addWidget(card_1_1)
        layout.addWidget(card_4_5)

        return container

    def _build_ratio_overrides_card(self, name: str, suffix: str) -> QWidget:
        """Build the override rows for one ratio. The controls become attributes such as panResponse1x1."""
        overrides_card = QWidget()
        layout = QVBoxLayout(overrides_card)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)

        title = QLabel(f"{name} Ratio Overrides")
        title.setObjectName("cardTitle")
        layout.addWidget(title)

        subtitle = QLabel("Optional settings used only when more than one output ratio is selected. Leave a checkbox off to reuse the regular value above.")
        subtitle.setObjectName("cardSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        body = QWidget()
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)
        grid.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(body)

        panDeadzoneWidthEnabled, panDeadzoneWidth = self.make_override_double(0.0, 1.0, 2, 0.15)
        panResponseEnabled, panResponse = self.make_override_double(0.0, 1.0, 2, 0.95)
        premiereMaxPixelErrorEnabled, premiereMaxPixelError = self.make_override_spin(0, 1000, 20)
        premiereEmaAlphaEnabled, premiereEmaAlpha = self.make_override_double(0.0, 1.0, 3, 0.08)
        minShotDurationSecEnabled, minShotDurationSec = self.make_override_double(0.0, 999999.0, 2, 1.5)
        panDeadzoneWidthEnabled.setChecked(True)

        for param, checkbox, box in (
            ("panDeadzoneWidth", panDeadzoneWidthEnabled, panDeadzoneWidth),
            ("panResponse", panResponseEnabled, panResponse),
            ("premiereMaxPixelError", premiereMaxPixelErrorEnabled, premiereMaxPixelError),
            ("premiereEmaAlpha", premiereEmaAlphaEnabled, premiereEmaAlpha),
            ("minShotDurationSec", minShotDurationSecEnabled, minShotDurationSec),
        ):
            setattr(self, f"{param}{suffix}Enabled", checkbox)
            setattr(self, f"{param}{suffix}", box)

        self.add_row(
            grid,
            0,
            f"Pan Deadzone Width {name}",
            self.override_row(panDeadzoneWidthEnabled, panDeadzoneWidth),
            f"Custom {name} dead-zone width. Disabled means reuse the regular value."
        )
        self.add_row(
            grid,
            1,
            f"Pan Response {name}",
            self.override_row(panResponseEnabled, panResponse),
            f"Custom {name} camera response. Disabled means reuse the regular value."
        )
        self.add_row(
            grid,
            2,
            f"Premiere Max Pixel Error {name}",
            self.override_row(premiereMaxPixelErrorEnabled, premiereMaxPixelError),
            f"Custom {name} Premiere keyframe error limit. Disabled means reuse the regular value."
        )
        self.add_row(
            grid,
            3,
            f"Premiere EMA Alpha {name}",
            self.override_row(premiereEmaAlphaEnabled, premiereEmaAlpha),
            f"Custom {name} Premiere smoothing alpha. Disabled means reuse the regular value."
        )
        self.add_row(
            grid,
            4,
            f"Min Shot Duration {name}",
            self.override_row(minShotDurationSecEnabled, minShotDurationSec),
            f"Custom {name} minimum shot duration. Disabled means reuse the regular value."
        )
        overrides_card.setVisible(False)
        return overrides_card

    def _build_footer(self) -> QWidget:
        footer = QFrame()
        footer.setObjectName("footerCard")

        outer_layout = QVBoxLayout(footer)
        outer_layout.setContentsMargins(22, 18, 22, 18)
        outer_layout.setSpacing(12)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(4)

        self.status = QLabel("Ready")
        self.status.setObjectName("footerStatus")

        self.hint = QLabel("The Auto Reframer is ready to start processing your video.")
        self.hint.setObjectName("footerHint")
        self.hint.setWordWrap(True)

        left.addWidget(self.status)
        left.addWidget(self.hint)

        top_row.addLayout(left)
        top_row.addStretch()

        self.start_btn = QPushButton("Start Processing")
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setFixedHeight(46)
        self.start_btn.clicked.connect(self.run)

        self.defaults_btn = QPushButton("Reset Defaults")
        self.defaults_btn.setCursor(Qt.PointingHandCursor)
        self.defaults_btn.setFixedHeight(46)
        self.defaults_btn.clicked.connect(self.return_defaults)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("cancel")
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.setFixedHeight(46)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_run)

        buttons_layout = QVBoxLayout()
        buttons_layout.setSpacing(10)

        buttons_row = QHBoxLayout()
        buttons_row.setSpacing(10)
        buttons_row.addWidget(self.cancel_btn)
        buttons_row.addWidget(self.defaults_btn)
        buttons_row.addWidget(self.start_btn)

        self.show_logs_checkbox = QCheckBox("Show Logs")
        self.show_logs_checkbox.setChecked(False)
        self.show_logs_checkbox.toggled.connect(self.show_logs)

        buttons_layout.addLayout(buttons_row)
        buttons_layout.addWidget(self.show_logs_checkbox, alignment=Qt.AlignRight)

        top_row.addLayout(buttons_layout, 0)

        self.time_label = QLabel("00:00")
        self.time_label.setObjectName("timeLabel")
        self.time_label.setAlignment(Qt.AlignRight)
        self.time_label.setVisible(False)

        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        self.progress.setObjectName("runProgress")

        outer_layout.addLayout(top_row)
        outer_layout.addWidget(self.time_label)
        outer_layout.addWidget(self.progress)

        return footer

    def add_row(self, grid, row: int, label_text: str, widget: QWidget, tooltip: str = ""):
        label = self._label(label_text)
        if tooltip:
            label.setToolTip(tooltip)
            widget.setToolTip(tooltip)
        grid.addWidget(label, row, 0)
        grid.addWidget(widget, row, 1)

    def _label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("fieldLabel")
        return label

    def make_spin(self, minimum: int, maximum: int, value: int) -> NoScrollSpinBox:
        box = NoScrollSpinBox()
        box.setRange(minimum, maximum)
        box.setValue(value)
        return box

    def make_double(self, minimum: float, maximum: float, decimals: int, value: float) -> NoScrollDoubleSpinBox:
        box = NoScrollDoubleSpinBox()
        box.setRange(minimum, maximum)
        box.setDecimals(decimals)
        box.setValue(value)
        box.setSingleStep(0.1)
        return box
    
    def make_override_spin(self, minimum: int, maximum: int, value: int) -> tuple[QCheckBox, NoScrollSpinBox]:
        checkbox = QCheckBox("Use custom")
        box = self.make_spin(minimum, maximum, value)
        box.setEnabled(False)
        checkbox.toggled.connect(box.setEnabled)
        checkbox.toggled.connect(self.update_override_states)
        return checkbox, box

    def make_override_double(self, minimum: float, maximum: float, decimals: int, value: float) -> tuple[QCheckBox, NoScrollDoubleSpinBox]:
        checkbox = QCheckBox("Use custom")
        box = self.make_double(minimum, maximum, decimals, value)
        box.setEnabled(False)
        checkbox.toggled.connect(box.setEnabled)
        checkbox.toggled.connect(self.update_override_states)
        return checkbox, box

    def override_row(self, checkbox: QCheckBox, value_widget: QWidget) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(checkbox)
        layout.addWidget(value_widget, 1)
        return row

    def get_override_value(self, ratio_checkbox: QCheckBox, checkbox: QCheckBox, value_widget: QWidget):
        several_ratios = len(ratio_names(self.get_selected_ratio())) > 1
        if not several_ratios or not ratio_checkbox.isChecked() or not checkbox.isChecked():
            return None
        return value_widget.value()

    def get_selected_ratio(self) -> str | None:
        checkboxes = {"9:16": self.ratio_9_16, "1:1": self.ratio_1_1, "4:5": self.ratio_4_5}
        return ratio_setting([name for name, checkbox in checkboxes.items() if checkbox.isChecked()])

    def get_scene_faces_args(self) -> dict:
        controls = {
            "9:16": ("", self.sceneFaces9x16, self.sceneFaceMaxDistance9x16, self.sceneFaceOutsideMaxDistance9x16),
            "1:1": ("1x1", self.sceneFaces1x1, self.sceneFaceMaxDistance1x1Ui, self.sceneFaceOutsideMaxDistance1x1Ui),
            "4:5": ("4x5", self.sceneFaces4x5, self.sceneFaceMaxDistance4x5Ui, self.sceneFaceOutsideMaxDistance4x5Ui),
        }
        selected = ratio_names(self.get_selected_ratio())
        enabled = [name for name in selected if controls[name][1].isChecked()]
        scene_faces_args = {
            "sceneFaces": bool(enabled),
            "sceneFaceMaxDistance1x1": None,
            "sceneFaceOutsideMaxDistance1x1": None,
            "sceneFaceMaxDistance4x5": None,
            "sceneFaceOutsideMaxDistance4x5": None,
        }

        # A single ratio uses its own distances as the regular values.
        regular = selected[0] if len(selected) == 1 else "9:16"
        _, _, max_distance, outside_max_distance = controls[regular]
        scene_faces_args["sceneFaceMaxDistance"] = max_distance.value()
        scene_faces_args["sceneFaceOutsideMaxDistance"] = outside_max_distance.value()

        # sceneFaces covers the whole run, so a distance of 0 turns it off for one ratio.
        if len(selected) > 1 and enabled:
            for name in selected:
                suffix, _, max_distance, outside_max_distance = controls[name]
                scene_faces_args[f"sceneFaceMaxDistance{suffix}"] = max_distance.value() if name in enabled else 0
                scene_faces_args[f"sceneFaceOutsideMaxDistance{suffix}"] = outside_max_distance.value() if name in enabled else 0

        return scene_faces_args

    def shorten_path(self, path: str, max_len: int = None) -> str:
        if not path:
            return "None"

        BASE = r"D:\KhalilWork\AutoReframer\Auto-Framer-old\version 2.0\AutoReframer_2.0"

        if max_len is None:
            max_len = len(BASE)

        if len(path) <= max_len:
            return path

        return path[:max_len - 3] + "..."
    
    def browse_input_video(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Input Video(s)",
            "",
            "Video Files (*.mp4 *.mov *.mkv *.avi *.webm);;All Files (*)"
        )

        if paths:
            self.inputVideoPaths = paths
            self.inputVideoPath = paths[0]

            if len(paths) == 1:
                label = os.path.basename(paths[0])
                tooltip = paths[0]
            else:
                label = f"{len(paths)} videos selected"
                tooltip = "\n".join(paths)

            self.inputVideoName.setText(self.shorten_path(label))
            self.inputVideoName.setToolTip(tooltip)


    def browse_output_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select Output Folder")

        if path:
            self.outputDirPath = path
            self.outputDirLabel.setText(self.shorten_path(path))
            self.outputDirLabel.setToolTip(self.outputDirPath)

    def update_override_states(self):
        required_attrs = [
            "panDeadzoneWidth1x1Enabled",
            "panDeadzoneWidth1x1",
            "panResponse1x1Enabled",
            "panResponse1x1",
            "premiereMaxPixelError1x1Enabled",
            "premiereMaxPixelError1x1",
            "premiereEmaAlpha1x1Enabled",
            "premiereEmaAlpha1x1",
            "minShotDurationSec1x1Enabled",
            "minShotDurationSec1x1",
            "panDeadzoneWidth4x5Enabled",
            "panDeadzoneWidth4x5",
            "panResponse4x5Enabled",
            "panResponse4x5",
            "premiereMaxPixelError4x5Enabled",
            "premiereMaxPixelError4x5",
            "premiereEmaAlpha4x5Enabled",
            "premiereEmaAlpha4x5",
            "minShotDurationSec4x5Enabled",
            "minShotDurationSec4x5",
        ]
        if not all(hasattr(self, attr) for attr in required_attrs):
            return

        controls = [
            (self.panDeadzoneWidth1x1Enabled, self.panDeadzoneWidth1x1),
            (self.panResponse1x1Enabled, self.panResponse1x1),
            (self.premiereMaxPixelError1x1Enabled, self.premiereMaxPixelError1x1),
            (self.premiereEmaAlpha1x1Enabled, self.premiereEmaAlpha1x1),
            (self.minShotDurationSec1x1Enabled, self.minShotDurationSec1x1),
            (self.panDeadzoneWidth4x5Enabled, self.panDeadzoneWidth4x5),
            (self.panResponse4x5Enabled, self.panResponse4x5),
            (self.premiereMaxPixelError4x5Enabled, self.premiereMaxPixelError4x5),
            (self.premiereEmaAlpha4x5Enabled, self.premiereEmaAlpha4x5),
            (self.minShotDurationSec4x5Enabled, self.minShotDurationSec4x5),
        ]

        for checkbox, value_widget in controls:
            value_widget.setEnabled(checkbox.isEnabled() and checkbox.isChecked())

    def on_scene_faces_changed(self):
        ratio_9_16_enabled = self.ratio_9_16.isChecked()
        ratio_1_1_enabled = self.ratio_1_1.isChecked()
        ratio_4_5_enabled = self.ratio_4_5.isChecked()

        self.sceneFaces9x16.setEnabled(ratio_9_16_enabled)
        self.sceneFaces1x1.setEnabled(ratio_1_1_enabled)
        self.sceneFaces4x5.setEnabled(ratio_4_5_enabled)
        self.sceneFaceMaxDistance9x16.setEnabled(ratio_9_16_enabled and self.sceneFaces9x16.isChecked())
        self.sceneFaceMaxDistance1x1Ui.setEnabled(ratio_1_1_enabled and self.sceneFaces1x1.isChecked())
        self.sceneFaceMaxDistance4x5Ui.setEnabled(ratio_4_5_enabled and self.sceneFaces4x5.isChecked())
        self.sceneFaceOutsideMaxDistance9x16.setEnabled(ratio_9_16_enabled and self.sceneFaces9x16.isChecked())
        self.sceneFaceOutsideMaxDistance1x1Ui.setEnabled(ratio_1_1_enabled and self.sceneFaces1x1.isChecked())
        self.sceneFaceOutsideMaxDistance4x5Ui.setEnabled(ratio_4_5_enabled and self.sceneFaces4x5.isChecked())

        self.update_override_states()

    def on_ratio_changed(self):
        several_ratios = len(ratio_names(self.get_selected_ratio())) > 1
        show_overrides = several_ratios and self.advanced_toggle.isChecked()

        if hasattr(self, "overrides_card_4x5"):
            self.overrides_card_1x1.setVisible(show_overrides and self.ratio_1_1.isChecked())
            self.overrides_card_4x5.setVisible(show_overrides and self.ratio_4_5.isChecked())

        self.update_override_states()
        self.on_scene_faces_changed()

    def on_advanced_toggled(self):
        self.bulk_advanced_container.setVisible(self.advanced_toggle.isChecked())
        self.on_ratio_changed()

    def set_status(self, text: str, kind: str):
        self.status.setText(text)
        self.top_status.setText(text)

        self.top_status.setObjectName(kind)
        self.top_status.style().unpolish(self.top_status)
        self.top_status.style().polish(self.top_status)
        self.top_status.update()

    def set_running_ui(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.defaults_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        if (running):
            self.log_card.setVisible(True)
            self.show_logs_checkbox.setChecked(True)
            self.log_output.clear()

        widgets = [
            self.batchId,
            self.fps,
            self.panDeadzoneWidth,
            self.panResponse,
            self.faceCropScale,
            self.advanced_toggle,
            self.outputDirWidget,
            self.browseInputVideoBtn,
            self.startSec,
            self.durationSec,
            self.minShotDurationSec,
            self.faceDetDownscale,
            self.minFaceSizePx,
            self.minAvgFaceSizeRatio,
            self.faceEmbeddingSimThreshold,
            self.premiereMaxPixelError,
            self.premiereEmaAlpha,
            self.numWorkers,
            self.minTrackFrames,
            self.maxMissedDetSec,
            self.blurCheck,
            self.debug,
            self.ratio_9_16,
            self.ratio_1_1,
            self.ratio_4_5,
            self.sceneFaces,
            self.sceneFaces1x1,
            self.sceneFaces4x5,
            self.sceneFaceMaxDistance9x16,
            self.sceneFaceMaxDistance1x1Ui,
            self.sceneFaceMaxDistance4x5Ui,
            self.sceneFaceOutsideMaxDistance9x16,
            self.sceneFaceOutsideMaxDistance1x1Ui,
            self.panDeadzoneWidth1x1Enabled,
            self.panDeadzoneWidth1x1,
            self.panResponse1x1Enabled,
            self.panResponse1x1,
            self.premiereMaxPixelError1x1Enabled,
            self.premiereMaxPixelError1x1,
            self.premiereEmaAlpha1x1Enabled,
            self.premiereEmaAlpha1x1,
            self.minShotDurationSec1x1Enabled,
            self.minShotDurationSec1x1,
            self.sceneFaceOutsideMaxDistance4x5Ui,
            self.panDeadzoneWidth4x5Enabled,
            self.panDeadzoneWidth4x5,
            self.panResponse4x5Enabled,
            self.panResponse4x5,
            self.premiereMaxPixelError4x5Enabled,
            self.premiereMaxPixelError4x5,
            self.premiereEmaAlpha4x5Enabled,
            self.premiereEmaAlpha4x5,
            self.minShotDurationSec4x5Enabled,
            self.minShotDurationSec4x5,
        ]

        for widget in widgets:
            widget.setEnabled(not running)

        if running:
            self.progress.setVisible(True)
            self.progress.setRange(0, 0)
            self.sceneFaceMaxDistance.setEnabled(False)
            self.sceneFaceMaxDistance1x1Ui.setEnabled(False)
            self.sceneFaceMaxDistance4x5Ui.setEnabled(False)
            self.sceneFaceOutsideMaxDistance9x16.setEnabled(False)
            self.sceneFaceOutsideMaxDistance1x1Ui.setEnabled(False)
            self.sceneFaceOutsideMaxDistance4x5Ui.setEnabled(False)
            self.browseInputVideoBtn.setEnabled(False)
            self.inputVideoName.setEnabled(False)
        else:
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            self.progress.setVisible(False)
            self.on_scene_faces_changed()
            self.on_ratio_changed()

    @Slot(int)
    def on_run_finished(self, returncode: int):
        self.timer.stop()

        total_seconds = int(time.time() - self._start_time) if self._start_time else 0

        hours = total_seconds // 3600
        minutes = total_seconds // 60
        seconds = total_seconds

        self.set_running_ui(False)
        self.time_label.setVisible(False)
        self.time_label.setText("00:00")

        if returncode == 0:
            self.set_status("Done", "statusDone")
            self.status.setText("Done")
            self.hint.setText(
                f"Finished processing.\nTook {hours}h {minutes % 60}m {seconds % 60}s"
            )
        elif returncode == -1:
            self.set_status("Cancelled", "statusError")
            self.status.setText("Cancelled")
            self.hint.setText(f"Stopped after {seconds}s")
        else:
            self.set_status("Error", "statusError")
            self.status.setText(f"Error (code {returncode})")
            self.hint.setText(
                f"Failed after {seconds}s"
            )

    @Slot(str)
    def on_run_failed(self, error_text: str):
        self.timer.stop()

        total_seconds = int(time.time() - self._start_time) if self._start_time else 0

        self.set_running_ui(False)
        self.time_label.setVisible(False)
        self.time_label.setText("00:00")
        self.set_status("Error", "statusError")
        self.status.setText("Error")
        self.hint.setText(f"Failed after {total_seconds}s")

        print(error_text)

    def format_time(self, seconds: int) -> str:
        h = seconds // 3600
        m = (seconds % 3600) // 60
        s = seconds % 60

        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        else:
            return f"{m:02d}:{s:02d}"
        
    def cancel_run(self):
        if hasattr(self, "worker"):
            self.worker.cancel()

        self.set_status("Cancelling...", "statusRunning")
        self.status.setText("Cancelling...")
        self.hint.setText("Stopping process...")

    def _run_is_active(self) -> bool:
        thread = getattr(self, "_worker_thread", None)
        if thread is None:
            return False

        try:
            return thread.isRunning()
        except (AttributeError, RuntimeError):
            return False

    def _clear_run_refs(self):
        self._worker_thread = None
        self.worker = None

    def closeEvent(self, event):
        if self._run_is_active():
            event.ignore()

            if not self._close_after_cancel:
                self._close_after_cancel = True
                thread = getattr(self, "_worker_thread", None)
                if thread is not None:
                    thread.finished.connect(self.close)

                self.cancel_run()
                self.hint.setText("Stopping process before closing...")

                if not self._run_is_active():
                    QTimer.singleShot(0, self.close)
            return

        event.accept()
    
    def update_elapsed_time(self):
        if self._start_time is None:
            return

        elapsed = int(time.time() - self._start_time)
        self.time_label.setText(self.format_time(elapsed))

    def save_params(self):
        os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
        data = self.get_all_params()

        with open(CONFIG_PATH, "w") as f:
            json.dump(data, f, indent=4)

    def load_params(self):
        try:
            if not os.path.exists(CONFIG_PATH):
                self.apply_default_params()
                return
            with open(CONFIG_PATH, "r") as f:
                data = json.load(f)
            self.set_all_params(data)
        except Exception as e:
            print("Failed to load params:", e)

    def get_all_params(self):
        return {
            "inputVideos": self.inputVideoPaths,
            "fps": self.fps.value(),
            "panDeadzoneWidth": self.panDeadzoneWidth.value(),
            "panResponse": self.panResponse.value(),
            "faceCropScale": self.faceCropScale.value(),
            "faceDetDownscale": self.faceDetDownscale.value(),
            "minFaceSizePx": self.minFaceSizePx.value(),
            "minAvgFaceSizeRatio": self.minAvgFaceSizeRatio.value(),
            "faceEmbeddingSimThreshold": self.faceEmbeddingSimThreshold.value(),

            "outputDir": self.outputDirPath,

            "startSec": self.startSec.value(),
            "durationSec": self.durationSec.value(),
            "minShotDurationSec": self.minShotDurationSec.value(),

            "numWorkers": self.numWorkers.value(),
            "resourceMode": self.resourceMode.currentText(),
            "minFreeRamGb": self.minFreeRamGb.value(),
            "useGpuFaceDetection": self.useGpuFaceDetection.isChecked(),
            "torchGpuMemoryFraction": self.torchGpuMemoryFraction.value(),
            "minTrackFrames": self.minTrackFrames.value(),
            "maxMissedDetSec": self.maxMissedDetSec.value(),

            "premiereMaxPixelError": self.premiereMaxPixelError.value(),
            "premiereEmaAlpha": self.premiereEmaAlpha.value(),

            "blurCheck": self.blurCheck.isChecked(),
            "debug": self.debug.isChecked(),
            "ratio": self.get_selected_ratio(),
            "sceneFaces9x16": self.sceneFaces9x16.isChecked(),
            "sceneFaceMaxDistance9x16": self.sceneFaceMaxDistance9x16.value(),
            "sceneFaceOutsideMaxDistance9x16": self.sceneFaceOutsideMaxDistance9x16.value(),
            "sceneFaces1x1": self.sceneFaces1x1.isChecked(),
            "sceneFaceMaxDistance1x1Ui": self.sceneFaceMaxDistance1x1Ui.value(),
            "sceneFaceOutsideMaxDistance1x1Ui": self.sceneFaceOutsideMaxDistance1x1Ui.value(),
            "sceneFaces4x5": self.sceneFaces4x5.isChecked(),
            "sceneFaceMaxDistance4x5Ui": self.sceneFaceMaxDistance4x5Ui.value(),
            "sceneFaceOutsideMaxDistance4x5Ui": self.sceneFaceOutsideMaxDistance4x5Ui.value(),

            "panDeadzoneWidth1x1Enabled": self.panDeadzoneWidth1x1Enabled.isChecked(),
            "panDeadzoneWidth1x1": self.panDeadzoneWidth1x1.value(),
            "panResponse1x1Enabled": self.panResponse1x1Enabled.isChecked(),
            "panResponse1x1": self.panResponse1x1.value(),
            "premiereMaxPixelError1x1Enabled": self.premiereMaxPixelError1x1Enabled.isChecked(),
            "premiereMaxPixelError1x1": self.premiereMaxPixelError1x1.value(),
            "premiereEmaAlpha1x1Enabled": self.premiereEmaAlpha1x1Enabled.isChecked(),
            "premiereEmaAlpha1x1": self.premiereEmaAlpha1x1.value(),
            "minShotDurationSec1x1Enabled": self.minShotDurationSec1x1Enabled.isChecked(),
            "minShotDurationSec1x1": self.minShotDurationSec1x1.value(),
            "panDeadzoneWidth4x5Enabled": self.panDeadzoneWidth4x5Enabled.isChecked(),
            "panDeadzoneWidth4x5": self.panDeadzoneWidth4x5.value(),
            "panResponse4x5Enabled": self.panResponse4x5Enabled.isChecked(),
            "panResponse4x5": self.panResponse4x5.value(),
            "premiereMaxPixelError4x5Enabled": self.premiereMaxPixelError4x5Enabled.isChecked(),
            "premiereMaxPixelError4x5": self.premiereMaxPixelError4x5.value(),
            "premiereEmaAlpha4x5Enabled": self.premiereEmaAlpha4x5Enabled.isChecked(),
            "premiereEmaAlpha4x5": self.premiereEmaAlpha4x5.value(),
            "minShotDurationSec4x5Enabled": self.minShotDurationSec4x5Enabled.isChecked(),
            "minShotDurationSec4x5": self.minShotDurationSec4x5.value(),
        }
    
    def set_all_params(self, data):
        self.inputVideoPaths = data.get("inputVideos", [])
        self.inputVideoPath = self.inputVideoPaths[0] if self.inputVideoPaths else None
        if len(self.inputVideoPaths) == 1:
            self.inputVideoName.setText(self.shorten_path(os.path.basename(self.inputVideoPaths[0])))
            self.inputVideoName.setToolTip(self.inputVideoPaths[0])
        elif len(self.inputVideoPaths) > 1:
            self.inputVideoName.setText(f"{len(self.inputVideoPaths)} videos selected")
            self.inputVideoName.setToolTip("\n".join(self.inputVideoPaths))
        else:
            self.inputVideoName.setText("None")
            self.inputVideoName.setToolTip("")

        self.fps.setValue(data.get("fps", DEFAULT_PARAMS["fps"]))
        self.panDeadzoneWidth.setValue(data.get("panDeadzoneWidth", DEFAULT_PARAMS["panDeadzoneWidth"]))
        self.panResponse.setValue(data.get("panResponse", DEFAULT_PARAMS["panResponse"]))
        self.faceCropScale.setValue(data.get("faceCropScale", DEFAULT_PARAMS["faceCropScale"]))
        self.faceDetDownscale.setValue(data.get("faceDetDownscale", DEFAULT_PARAMS["faceDetDownscale"]))
        self.minFaceSizePx.setValue(data.get("minFaceSizePx", DEFAULT_PARAMS["minFaceSizePx"]))
        self.minAvgFaceSizeRatio.setValue(data.get("minAvgFaceSizeRatio", DEFAULT_PARAMS["minAvgFaceSizeRatio"]))
        self.faceEmbeddingSimThreshold.setValue(data.get("faceEmbeddingSimThreshold", DEFAULT_PARAMS["faceEmbeddingSimThreshold"]))

        self.outputDirPath = data.get("outputDir", DEFAULT_PARAMS["outputDir"])
        self.outputDirLabel.setText(self.shorten_path(self.outputDirPath))
        self.outputDirLabel.setToolTip(self.outputDirPath)

        self.startSec.setValue(data.get("startSec", DEFAULT_PARAMS["startSec"]))
        self.durationSec.setValue(data.get("durationSec", DEFAULT_PARAMS["durationSec"]))
        self.minShotDurationSec.setValue(data.get("minShotDurationSec", DEFAULT_PARAMS["minShotDurationSec"]))

        self.numWorkers.setValue(data.get("numWorkers", DEFAULT_PARAMS["numWorkers"]))
        self.resourceMode.setCurrentText(data.get("resourceMode", DEFAULT_PARAMS["resourceMode"]))
        self.minFreeRamGb.setValue(data.get("minFreeRamGb", DEFAULT_PARAMS["minFreeRamGb"]))
        self.useGpuFaceDetection.setChecked(data.get("useGpuFaceDetection", DEFAULT_PARAMS["useGpuFaceDetection"]))
        self.torchGpuMemoryFraction.setValue(data.get("torchGpuMemoryFraction", DEFAULT_PARAMS["torchGpuMemoryFraction"]))
        self.minTrackFrames.setValue(data.get("minTrackFrames", DEFAULT_PARAMS["minTrackFrames"]))
        self.maxMissedDetSec.setValue(data.get("maxMissedDetSec", DEFAULT_PARAMS["maxMissedDetSec"]))

        self.premiereMaxPixelError.setValue(data.get("premiereMaxPixelError", DEFAULT_PARAMS["premiereMaxPixelError"]))
        self.premiereEmaAlpha.setValue(data.get("premiereEmaAlpha", DEFAULT_PARAMS["premiereEmaAlpha"]))

        self.blurCheck.setChecked(data.get("blurCheck", DEFAULT_PARAMS["blurCheck"]))
        self.debug.setChecked(data.get("debug", DEFAULT_PARAMS["debug"]))
        ratios = saved_ratio_names(data.get("ratio"))

        self.ratio_9_16.setChecked("9:16" in ratios)
        self.ratio_1_1.setChecked("1:1" in ratios)
        self.ratio_4_5.setChecked("4:5" in ratios)
        legacy_scene_faces = data.get("sceneFaces", DEFAULT_PARAMS["sceneFaces9x16"])
        legacy_scene_face_distance = data.get("sceneFaceMaxDistance", DEFAULT_PARAMS["sceneFaceMaxDistance9x16"])
        legacy_1x1_distance = data.get("sceneFaceMaxDistance1x1", legacy_scene_face_distance)
        legacy_scene_face_outside_distance = data.get("sceneFaceOutsideMaxDistance", DEFAULT_PARAMS["sceneFaceOutsideMaxDistance9x16"])
        legacy_1x1_outside_distance = data.get("sceneFaceOutsideMaxDistance1x1", legacy_scene_face_outside_distance)
        self.sceneFaces9x16.setChecked(data.get("sceneFaces9x16", data.get("sceneFace9x16", legacy_scene_faces)))
        self.sceneFaceMaxDistance9x16.setValue(data.get("sceneFaceMaxDistance9x16", legacy_scene_face_distance))
        self.sceneFaceOutsideMaxDistance9x16.setValue(data.get("sceneFaceOutsideMaxDistance9x16", legacy_scene_face_outside_distance))
        self.sceneFaces1x1.setChecked(data.get("sceneFaces1x1", data.get("sceneFace1x1", DEFAULT_PARAMS["sceneFaces1x1"])))
        self.sceneFaceMaxDistance1x1Ui.setValue(data.get("sceneFaceMaxDistance1x1Ui", legacy_1x1_distance))
        self.sceneFaceOutsideMaxDistance1x1Ui.setValue(data.get("sceneFaceOutsideMaxDistance1x1Ui", legacy_1x1_outside_distance))
        self.sceneFaces4x5.setChecked(data.get("sceneFaces4x5", DEFAULT_PARAMS["sceneFaces4x5"]))
        self.sceneFaceMaxDistance4x5Ui.setValue(data.get("sceneFaceMaxDistance4x5Ui", DEFAULT_PARAMS["sceneFaceMaxDistance4x5Ui"]))
        self.sceneFaceOutsideMaxDistance4x5Ui.setValue(data.get("sceneFaceOutsideMaxDistance4x5Ui", DEFAULT_PARAMS["sceneFaceOutsideMaxDistance4x5Ui"]))

        self.panDeadzoneWidth1x1Enabled.setChecked(data.get("panDeadzoneWidth1x1Enabled", DEFAULT_PARAMS["panDeadzoneWidth1x1Enabled"]))
        self.panDeadzoneWidth1x1.setValue(data.get("panDeadzoneWidth1x1", DEFAULT_PARAMS["panDeadzoneWidth1x1"]))
        self.panResponse1x1Enabled.setChecked(data.get("panResponse1x1Enabled", DEFAULT_PARAMS["panResponse1x1Enabled"]))
        self.panResponse1x1.setValue(data.get("panResponse1x1", DEFAULT_PARAMS["panResponse1x1"]))
        self.premiereMaxPixelError1x1Enabled.setChecked(data.get("premiereMaxPixelError1x1Enabled", DEFAULT_PARAMS["premiereMaxPixelError1x1Enabled"]))
        self.premiereMaxPixelError1x1.setValue(data.get("premiereMaxPixelError1x1", DEFAULT_PARAMS["premiereMaxPixelError1x1"]))
        self.premiereEmaAlpha1x1Enabled.setChecked(data.get("premiereEmaAlpha1x1Enabled", DEFAULT_PARAMS["premiereEmaAlpha1x1Enabled"]))
        self.premiereEmaAlpha1x1.setValue(data.get("premiereEmaAlpha1x1", DEFAULT_PARAMS["premiereEmaAlpha1x1"]))
        self.minShotDurationSec1x1Enabled.setChecked(data.get("minShotDurationSec1x1Enabled", DEFAULT_PARAMS["minShotDurationSec1x1Enabled"]))
        self.minShotDurationSec1x1.setValue(data.get("minShotDurationSec1x1", DEFAULT_PARAMS["minShotDurationSec1x1"]))
        self.panDeadzoneWidth4x5Enabled.setChecked(data.get("panDeadzoneWidth4x5Enabled", DEFAULT_PARAMS["panDeadzoneWidth4x5Enabled"]))
        self.panDeadzoneWidth4x5.setValue(data.get("panDeadzoneWidth4x5", DEFAULT_PARAMS["panDeadzoneWidth4x5"]))
        self.panResponse4x5Enabled.setChecked(data.get("panResponse4x5Enabled", DEFAULT_PARAMS["panResponse4x5Enabled"]))
        self.panResponse4x5.setValue(data.get("panResponse4x5", DEFAULT_PARAMS["panResponse4x5"]))
        self.premiereMaxPixelError4x5Enabled.setChecked(data.get("premiereMaxPixelError4x5Enabled", DEFAULT_PARAMS["premiereMaxPixelError4x5Enabled"]))
        self.premiereMaxPixelError4x5.setValue(data.get("premiereMaxPixelError4x5", DEFAULT_PARAMS["premiereMaxPixelError4x5"]))
        self.premiereEmaAlpha4x5Enabled.setChecked(data.get("premiereEmaAlpha4x5Enabled", DEFAULT_PARAMS["premiereEmaAlpha4x5Enabled"]))
        self.premiereEmaAlpha4x5.setValue(data.get("premiereEmaAlpha4x5", DEFAULT_PARAMS["premiereEmaAlpha4x5"]))
        self.minShotDurationSec4x5Enabled.setChecked(data.get("minShotDurationSec4x5Enabled", DEFAULT_PARAMS["minShotDurationSec4x5Enabled"]))
        self.minShotDurationSec4x5.setValue(data.get("minShotDurationSec4x5", DEFAULT_PARAMS["minShotDurationSec4x5"]))
        self.on_ratio_changed()
        self.on_scene_faces_changed()

    def apply_default_params(self):
        self.inputVideoPath = None
        self.inputVideoPaths = []
        self.inputVideoName.setText("None")
        self.inputVideoName.setToolTip("")

        self.fps.setValue(DEFAULT_PARAMS["fps"])
        self.panDeadzoneWidth.setValue(DEFAULT_PARAMS["panDeadzoneWidth"])
        self.panResponse.setValue(DEFAULT_PARAMS["panResponse"])
        self.faceCropScale.setValue(DEFAULT_PARAMS["faceCropScale"])
        self.faceDetDownscale.setValue(DEFAULT_PARAMS["faceDetDownscale"])
        self.minFaceSizePx.setValue(DEFAULT_PARAMS["minFaceSizePx"])
        self.minAvgFaceSizeRatio.setValue(DEFAULT_PARAMS["minAvgFaceSizeRatio"])
        self.faceEmbeddingSimThreshold.setValue(DEFAULT_PARAMS["faceEmbeddingSimThreshold"])


        self.outputDirPath = DEFAULT_PARAMS["outputDir"]
        self.outputDirLabel.setText(self.shorten_path(self.outputDirPath))
        self.outputDirLabel.setToolTip(self.outputDirPath)

        self.startSec.setValue(DEFAULT_PARAMS["startSec"])
        self.durationSec.setValue(DEFAULT_PARAMS["durationSec"])
        self.minShotDurationSec.setValue(DEFAULT_PARAMS["minShotDurationSec"])

        self.numWorkers.setValue(DEFAULT_PARAMS["numWorkers"])
        self.resourceMode.setCurrentText(DEFAULT_PARAMS["resourceMode"])
        self.minFreeRamGb.setValue(DEFAULT_PARAMS["minFreeRamGb"])
        self.useGpuFaceDetection.setChecked(DEFAULT_PARAMS["useGpuFaceDetection"])
        self.torchGpuMemoryFraction.setValue(DEFAULT_PARAMS["torchGpuMemoryFraction"])
        self.minTrackFrames.setValue(DEFAULT_PARAMS["minTrackFrames"])
        self.maxMissedDetSec.setValue(DEFAULT_PARAMS["maxMissedDetSec"])

        self.premiereMaxPixelError.setValue(DEFAULT_PARAMS["premiereMaxPixelError"])
        self.premiereEmaAlpha.setValue(DEFAULT_PARAMS["premiereEmaAlpha"])

        self.debug.setChecked(DEFAULT_PARAMS["debug"])
        self.blurCheck.setChecked(DEFAULT_PARAMS["blurCheck"])
        default_ratios = ratio_names(DEFAULT_PARAMS["ratio"])
        self.ratio_9_16.setChecked("9:16" in default_ratios)
        self.ratio_1_1.setChecked("1:1" in default_ratios)
        self.ratio_4_5.setChecked("4:5" in default_ratios)
        self.sceneFaces9x16.setChecked(DEFAULT_PARAMS["sceneFaces9x16"])
        self.sceneFaceMaxDistance9x16.setValue(DEFAULT_PARAMS["sceneFaceMaxDistance9x16"])
        self.sceneFaceOutsideMaxDistance9x16.setValue(DEFAULT_PARAMS["sceneFaceOutsideMaxDistance9x16"])
        self.sceneFaces1x1.setChecked(DEFAULT_PARAMS["sceneFaces1x1"])
        self.sceneFaceMaxDistance1x1Ui.setValue(DEFAULT_PARAMS["sceneFaceMaxDistance1x1Ui"])
        self.sceneFaceOutsideMaxDistance1x1Ui.setValue(DEFAULT_PARAMS["sceneFaceOutsideMaxDistance1x1Ui"])
        self.sceneFaces4x5.setChecked(DEFAULT_PARAMS["sceneFaces4x5"])
        self.sceneFaceMaxDistance4x5Ui.setValue(DEFAULT_PARAMS["sceneFaceMaxDistance4x5Ui"])
        self.sceneFaceOutsideMaxDistance4x5Ui.setValue(DEFAULT_PARAMS["sceneFaceOutsideMaxDistance4x5Ui"])

        self.panDeadzoneWidth1x1Enabled.setChecked(DEFAULT_PARAMS["panDeadzoneWidth1x1Enabled"])
        self.panDeadzoneWidth1x1.setValue(DEFAULT_PARAMS["panDeadzoneWidth1x1"])
        self.panResponse1x1Enabled.setChecked(DEFAULT_PARAMS["panResponse1x1Enabled"])
        self.panResponse1x1.setValue(DEFAULT_PARAMS["panResponse1x1"])
        self.premiereMaxPixelError1x1Enabled.setChecked(DEFAULT_PARAMS["premiereMaxPixelError1x1Enabled"])
        self.premiereMaxPixelError1x1.setValue(DEFAULT_PARAMS["premiereMaxPixelError1x1"])
        self.premiereEmaAlpha1x1Enabled.setChecked(DEFAULT_PARAMS["premiereEmaAlpha1x1Enabled"])
        self.premiereEmaAlpha1x1.setValue(DEFAULT_PARAMS["premiereEmaAlpha1x1"])
        self.minShotDurationSec1x1Enabled.setChecked(DEFAULT_PARAMS["minShotDurationSec1x1Enabled"])
        self.minShotDurationSec1x1.setValue(DEFAULT_PARAMS["minShotDurationSec1x1"])
        self.panDeadzoneWidth4x5Enabled.setChecked(DEFAULT_PARAMS["panDeadzoneWidth4x5Enabled"])
        self.panDeadzoneWidth4x5.setValue(DEFAULT_PARAMS["panDeadzoneWidth4x5"])
        self.panResponse4x5Enabled.setChecked(DEFAULT_PARAMS["panResponse4x5Enabled"])
        self.panResponse4x5.setValue(DEFAULT_PARAMS["panResponse4x5"])
        self.premiereMaxPixelError4x5Enabled.setChecked(DEFAULT_PARAMS["premiereMaxPixelError4x5Enabled"])
        self.premiereMaxPixelError4x5.setValue(DEFAULT_PARAMS["premiereMaxPixelError4x5"])
        self.premiereEmaAlpha4x5Enabled.setChecked(DEFAULT_PARAMS["premiereEmaAlpha4x5Enabled"])
        self.premiereEmaAlpha4x5.setValue(DEFAULT_PARAMS["premiereEmaAlpha4x5"])
        self.minShotDurationSec4x5Enabled.setChecked(DEFAULT_PARAMS["minShotDurationSec4x5Enabled"])
        self.minShotDurationSec4x5.setValue(DEFAULT_PARAMS["minShotDurationSec4x5"])
        self.on_ratio_changed()
        self.on_scene_faces_changed()

    def return_defaults(self):
        self.apply_default_params()
        self.set_status("Ready", "statusReady")
        self.status.setText("Ready")
        self.hint.setText("Defaults restored. Review settings, then start processing.")
    
    def show_logs(self, checked: bool):
        self.log_card.setVisible(checked)

    def add_log_line(self, text):
        self.log_output.append(text)

        doc = self.log_output.document()
        max_lines = 250

        if doc.blockCount() > max_lines:
            cursor = self.log_output.textCursor()
            cursor.movePosition(QTextCursor.Start)
            cursor.select(QTextCursor.BlockUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()

    def run(self):
        try:
            self.save_params()

            selected_ratio = self.get_selected_ratio()
            if selected_ratio is None:
                raise ValueError("Output Ratio is required. Choose 9:16, 1:1, 4:5, or several of them.")

            input_videos = list(self.inputVideoPaths)
            if not input_videos:
                raise ValueError("Input Video is required. Select one or more videos.")

            common_args = dict(
                outputDir=self.outputDirPath or None,
                fps=self.fps.value(),
                startSec=self.startSec.value(),
                durationSec=self.durationSec.value(),
                panDeadzoneWidth=self.panDeadzoneWidth.value(),
                panResponse=self.panResponse.value(),
                faceCropScale=self.faceCropScale.value(),
                minShotDurationSec=self.minShotDurationSec.value(),
                faceDetDownscale=self.faceDetDownscale.value(),
                minFaceSizePx=self.minFaceSizePx.value(),
                minAvgFaceSizeRatio=self.minAvgFaceSizeRatio.value(),
                faceEmbeddingSimThreshold=self.faceEmbeddingSimThreshold.value(),
                premiereMaxPixelError=self.premiereMaxPixelError.value(),
                premiereEmaAlpha=self.premiereEmaAlpha.value(),
                minTrackFrames=self.minTrackFrames.value(),
                maxMissedDetSec=self.maxMissedDetSec.value(),
                numWorkers=self.numWorkers.value(),
                resourceMode=self.resourceMode.currentText(),
                minFreeRamGb=self.minFreeRamGb.value(),
                useGpuFaceDetection=self.useGpuFaceDetection.isChecked(),
                torchGpuMemoryFraction=self.torchGpuMemoryFraction.value(),
                blurCheck=self.blurCheck.isChecked(),
                debug=self.debug.isChecked(),
                ratio=selected_ratio,
                **self.get_scene_faces_args(),
                panDeadzoneWidth1x1=self.get_override_value(self.ratio_1_1, self.panDeadzoneWidth1x1Enabled, self.panDeadzoneWidth1x1),
                panResponse1x1=self.get_override_value(self.ratio_1_1, self.panResponse1x1Enabled, self.panResponse1x1),
                premiereMaxPixelError1x1=self.get_override_value(self.ratio_1_1, self.premiereMaxPixelError1x1Enabled, self.premiereMaxPixelError1x1),
                premiereEmaAlpha1x1=self.get_override_value(self.ratio_1_1, self.premiereEmaAlpha1x1Enabled, self.premiereEmaAlpha1x1),
                minShotDurationSec1x1=self.get_override_value(self.ratio_1_1, self.minShotDurationSec1x1Enabled, self.minShotDurationSec1x1),
                panDeadzoneWidth4x5=self.get_override_value(self.ratio_4_5, self.panDeadzoneWidth4x5Enabled, self.panDeadzoneWidth4x5),
                panResponse4x5=self.get_override_value(self.ratio_4_5, self.panResponse4x5Enabled, self.panResponse4x5),
                premiereMaxPixelError4x5=self.get_override_value(self.ratio_4_5, self.premiereMaxPixelError4x5Enabled, self.premiereMaxPixelError4x5),
                premiereEmaAlpha4x5=self.get_override_value(self.ratio_4_5, self.premiereEmaAlpha4x5Enabled, self.premiereEmaAlpha4x5),
                minShotDurationSec4x5=self.get_override_value(self.ratio_4_5, self.minShotDurationSec4x5Enabled, self.minShotDurationSec4x5),
            )

            batch_id = self.batchId.text().strip() or None
            if len(input_videos) == 1:
                common_args["inputDir"] = os.path.dirname(input_videos[0])
            else:
                common_args["inputVideos"] = input_videos

            self.set_running_ui(True)
            self._start_time = time.time()
            self.time_label.setVisible(True)
            self.timer.start()
            self.set_status("Running...", "statusRunning")
            self.status.setText("Running...")
            self.hint.setText("Processing in background. Please wait until it finishes.")

            self._worker_thread = QThread()
            self.worker = RunWorker(
                common_args=common_args,
                input_videos=input_videos,
                batch_id=batch_id,
            )

            self.worker.moveToThread(self._worker_thread)

            self._worker_thread.started.connect(self.worker.run)
            self.worker.log.connect(self.add_log_line)
            self.worker.finished.connect(self.on_run_finished)
            self.worker.failed.connect(self.on_run_failed)

            self.worker.finished.connect(self._worker_thread.quit)
            self.worker.failed.connect(self._worker_thread.quit)

            self.worker.finished.connect(self.worker.deleteLater)
            self.worker.failed.connect(self.worker.deleteLater)
            self._worker_thread.finished.connect(self._clear_run_refs)
            self._worker_thread.finished.connect(self._worker_thread.deleteLater)

            self._worker_thread.start()

        except Exception as e:
            self.set_status("Error", "statusError")
            self.status.setText(f"Error: {e}")
            self.hint.setText("Fix the input and try again.")
            self.time_label.setVisible(False)
            self.time_label.setText("00:00")
            self.set_running_ui(False)

    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background: #EAF4FF;
            }

            QWidget {
                color: #1C2B4A;
                font-size: 13px;
                font-family: Segoe UI, Inter, Arial;
            }

            QScrollArea {
                border: none;
                background: transparent;
            }

            QScrollArea > QWidget > QWidget {
                background: transparent;
            }

            #heroCard, #footerCard, #card {
                background: #ffffff;
                border: 1px solid #CFE2FF;
                border-radius: 18px;
            }

            #heroTitle {
                font-size: 28px;
                font-weight: 700;
                color: #0B1F8A;
                background: transparent;
            }

            #heroSubtitle, #cardSubtitle, #footerHint {
                color: #5E739B;
                background: transparent;
            }

            #cardTitle {
                font-size: 16px;
                font-weight: 700;
                color: #123C9A;
                background: transparent;
            }

            #fieldLabel {
                font-weight: 600;
                color: #2B4E9D;
                padding-right: 8px;
                background: transparent;
            }

            QLabel {
                background: transparent;
            }

            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background: #F7FBFF;
                border: 1px solid #CFE2FF;
                border-radius: 10px;
                padding: 10px 12px;
                min-height: 18px;
                selection-background-color: #2FA8FF;
            }

            QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {
                border: 1px solid #B6CADC;
                background: #FFFFFF;
            }

            QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
                border: 1px solid #155DFF;
                background: #ffffff;
            }

            QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
                color: #8AA2C8;
                background: #EEF5FF;
                border: 1px solid #D6E5FF;
            }
                           
            QComboBox QAbstractItemView {
                background: #ffffff;
                border: 1px solid #CFE2FF;
                selection-background-color: #155DFF;
                selection-color: #ffffff;
                color: #1C2B4A;
                outline: none;
            }

            QComboBox QAbstractItemView::item {
                padding: 8px 10px;
                background: transparent;
            }

            QComboBox QAbstractItemView::item:hover {
                background: #EAF4FF;
            }

            QComboBox QAbstractItemView::item:selected {
                background: #155DFF;
                color: white;
            }

            QCheckBox {
                spacing: 10px;
                color: #1C2B4A;
                background: transparent;
            }

            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border-radius: 6px;
                border: 1px solid #B7D3FF;
                background: #f8fbfe;
            }

            QCheckBox::indicator:hover {
                border: 1px solid #9FC4FF;
                background: #EEF5FF;
            }

            QCheckBox::indicator:checked {
                background: #2A75FF;
                border: 1px solid #08145A;
            }
                           
            QCheckBox::indicator:checked:hover {
                background: #2A66FF;
            }
                           
            QTextEdit#logOutput {
                color: #ffffff;
                background-color: #0e1116;
                border: 1px solid #2a2f3a;
                border-radius: 10px;
                padding: 8px;
                font-family: Consolas, monospace;
                font-size: 12px;
            }

            QPushButton {
                background: #155DFF;
                border: none;
                border-radius: 12px;
                padding: 10px 18px;
                color: white;
                font-size: 13px;
                font-weight: 700;
            }
                           
            #cancel {
                background: #FF3B3B;
            }

            QPushButton:hover {
                background: #144FE0;
            }
                           
            #cancel:hover {
                background: #E01414;
            }

            QPushButton:pressed {
                background: #123C9A;
            }
                           
            #cancel:pressed {
                background: #9A1212;
            }

            QPushButton:disabled {
                background: #DCE9FF;
                color: #eef3f8;
            }
                           
            #cancel:disabled {
                background: #FF8E8E;
            }
                           
            QProgressBar#runProgress {
                border: none;
                border-radius: 3px;
                background: #DCEBFF;
            }

            QProgressBar#runProgress::chunk {
                border-radius: 3px;
                background: #155DFF;
            }
                           
            QLabel#timeLabel {
                color: #5E739B;
                font-size: 11px;
                font-weight: 500;
            }

            #footerStatus {
                font-size: 15px;
                font-weight: 700;
                color: #0B1F8A;
                background: transparent;
            }

            #statusReady {
                background: #EAF4FF;
                color: #3D5FB3;
                border: 1px solid #CFE2FF;
                border-radius: 17px;
                font-weight: 700;
            }

            #statusRunning {
                background: #DCEBFF;
                color: #155DFF;
                border: 1px solid #9FC4FF;
                border-radius: 17px;
                font-weight: 700;
            }

            #statusDone {
                background: #EEF9F2;
                color: #2F7A4B;
                border: 1px solid #CBE8D5;
                border-radius: 17px;
                font-weight: 700;
            }

            #statusError {
                background: #FFF1F1;
                color: #B14A4A;
                border: 1px solid #F0CACA;
                border-radius: 17px;
                font-weight: 700;
            }
    """)


if __name__ == "__main__":

    if "--worker" in sys.argv:
        from app.runner import main as runner_main
        runner_main()
        sys.exit(0)
        
    set_windows_app_user_model_id()

    app = QApplication(sys.argv)

    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))

    app_icon = load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    window = MainWindow()
    if not app_icon.isNull():
        window.setWindowIcon(app_icon)

    def center_window(widget):
        screen = QApplication.primaryScreen().availableGeometry()
        window_geo = widget.geometry()
        
        x = (screen.width() - window_geo.width()) // 2
        
        widget.move(x, 0)

    center_window(window)
    window.show()
    window.raise_()
    window.activateWindow()

    if pyi_splash:
        pyi_splash.close()


    sys.exit(app.exec())
