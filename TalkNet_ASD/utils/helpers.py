import csv, sys, os, glob, subprocess, pickle, math, io, time, tqdm, torch, cv2, numpy, python_speech_features, copy, gc, ctypes, threading
import signal as process_signal
from contextlib import contextmanager

from shutil import rmtree
from types import SimpleNamespace
from scipy import signal
from scipy.io import wavfile
from scipy.interpolate import interp1d
from insightface.app import FaceAnalysis
import numpy as np

from scenedetect.video_manager import VideoManager
from scenedetect.scene_manager import SceneManager
from scenedetect.stats_manager import StatsManager
from scenedetect.detectors import ContentDetector

from TalkNet_ASD.utils.CPBD import FocusGate
from TalkNet_ASD.utils.premiere import compute_premiere_offsets_error_bounded, compute_premiere_scenes, pixel_to_premiere_horiz
from TalkNet_ASD.talkNet import talkNet

if sys.stderr is None:
    sys.stderr = io.StringIO()


class TeeStream:
    def __init__(self, *streams):
        self.streams = [stream for stream in streams if stream is not None]

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


@contextmanager
def tee_output_to_log(log_path):
    if log_path is None:
        yield
        return

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8", buffering=1) as log_file:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = TeeStream(original_stdout, log_file)
        sys.stderr = TeeStream(original_stderr, log_file)
        try:
            print(f"Debug log: {log_path}", flush=True)
            yield
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


def build_debug_log_path(output_dir, batch_id=None, input_video=None, ratio=None, mode="single", debug_dir=None):
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    target_dir = os.path.join(output_dir or "outputs", batch_id) if batch_id else (output_dir or "outputs")

    if mode == "batch":
        os.makedirs(target_dir, exist_ok=True)
        return os.path.join(target_dir, f"batch_run_{timestamp}.log")

    if debug_dir is None:
        input_name = input_video or "run"
        ratio_name = str(ratio or "unknown").replace(":", ",")
        debug_dir = os.path.join(target_dir, f"{input_name}_debug_({ratio_name})")

    os.makedirs(debug_dir, exist_ok=True)
    return os.path.join(debug_dir, f"run_{timestamp}.log")


def terminate_process_tree(process):
    if process is None or process.poll() is not None:
        return

    pid = process.pid
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(os.getpgid(pid), process_signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception:
            process.terminate()

    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            process.kill()
        else:
            try:
                os.killpg(os.getpgid(pid), process_signal.SIGKILL)
            except Exception:
                process.kill()


def install_signal_handlers(handler):
    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(process_signal, sig_name, None)
        if sig is not None:
            process_signal.signal(sig, handler)


def _windows_hidden_popen_kwargs():
    if sys.platform != "win32":
        return {}

    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = 0
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        "startupinfo": startupinfo,
    }


def run_ffmpeg_command(command, step, retries=3):
    command = [str(part) for part in command]
    last_error = None
    popen_kwargs = _windows_hidden_popen_kwargs()

    for attempt in range(1, retries + 1):
        try:
            return subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                shell=False,
                **popen_kwargs,
            )
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or exc.stdout or "").strip()
            command_text = subprocess.list2cmdline(command)
            message = (
                f"ffmpeg failed during {step} "
                f"(attempt {attempt}/{retries}, exit code {exc.returncode})."
            )
            if stderr:
                message = f"{message}\n{stderr}"
            else:
                message = f"{message}\nCommand: {command_text}"
            last_error = RuntimeError(message)
            if attempt < retries:
                print(f"[WARN] {message}", flush=True)
        except OSError as exc:
            raise RuntimeError(f"Unable to launch ffmpeg during {step}: {exc}") from exc

    raise last_error

def get_video_w_h(flist):
    first_frame = cv2.imread(flist[0])
    frame_h, frame_w = first_frame.shape[:2]
    return frame_h, frame_w

def apply_scene_face_defaults(args):
    """
    Fill in the scene-face options that were not given on the command line, using the app's defaults:
    fit faces in the 1:1 crop, but not in the 9:16 crop.
    """
    by_ratio = args.sceneFaces is None
    distance_given = args.sceneFaceMaxDistance is not None or args.sceneFaceOutsideMaxDistance is not None

    if by_ratio:
        args.sceneFaces = args.ratio != "9:16" or distance_given

    # sceneFaces covers the whole run, so with both ratios a distance of 0 turns it off for 9:16 only.
    only_1x1 = by_ratio and args.ratio == "both" and not distance_given
    if only_1x1:
        if args.sceneFaceMaxDistance1x1 is None:
            args.sceneFaceMaxDistance1x1 = 1.0
        if args.sceneFaceOutsideMaxDistance1x1 is None:
            args.sceneFaceOutsideMaxDistance1x1 = 1.0

    default_distance = 0 if only_1x1 else 1.0
    if args.sceneFaceMaxDistance is None:
        args.sceneFaceMaxDistance = default_distance
    if args.sceneFaceOutsideMaxDistance is None:
        args.sceneFaceOutsideMaxDistance = default_distance

def build_ratio_configs(args):
    if not hasattr(args, "sceneFaceOutsideMaxDistance"):
        args.sceneFaceOutsideMaxDistance = 1.2
    if not hasattr(args, "sceneFaceOutsideMaxDistance1x1"):
        args.sceneFaceOutsideMaxDistance1x1 = None

    args.ratio_config = SimpleNamespace(
        panResponse=args.panResponse,
        panDeadzoneWidth=args.panDeadzoneWidth,
        premiereMaxPixelError=args.premiereMaxPixelError,
        premiereEmaAlpha=args.premiereEmaAlpha,
        minShotDurationSec=args.minShotDurationSec,
        sceneFaceMaxDistance=args.sceneFaceMaxDistance,
        sceneFaceOutsideMaxDistance=args.sceneFaceOutsideMaxDistance,
    )

    args.ratio_config_1x1 = SimpleNamespace(
        panResponse=args.panResponse1x1 if args.panResponse1x1 is not None else args.panResponse,
        panDeadzoneWidth=args.panDeadzoneWidth1x1 if args.panDeadzoneWidth1x1 is not None else args.panDeadzoneWidth,
        premiereMaxPixelError=args.premiereMaxPixelError1x1 if args.premiereMaxPixelError1x1 is not None else args.premiereMaxPixelError,
        premiereEmaAlpha=args.premiereEmaAlpha1x1 if args.premiereEmaAlpha1x1 is not None else args.premiereEmaAlpha,
        minShotDurationSec=args.minShotDurationSec1x1 if args.minShotDurationSec1x1 is not None else args.minShotDurationSec,
        sceneFaceMaxDistance=args.sceneFaceMaxDistance1x1 if args.sceneFaceMaxDistance1x1 is not None else args.sceneFaceMaxDistance,
        sceneFaceOutsideMaxDistance=args.sceneFaceOutsideMaxDistance1x1 if args.sceneFaceOutsideMaxDistance1x1 is not None else args.sceneFaceOutsideMaxDistance,
    )

def open_writer(key, args, writers):
    if key in writers:
        return writers[key]

    filename = f"{key}.csv"
    path = os.path.join(args.debugPath, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    f = open(path, "w", newline="", encoding="utf-8")
    f.seek(0)
    f.truncate(0)
    writer = csv.writer(f)

    writers[key] = {
        "file": f,
        "writer": writer
    }

def get_resource_path(relative_path):
    if getattr(sys, 'frozen', False):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)


def _resource_log(message, writer=None):
    line = f"[Resource] {message}"
    sys.stderr.write(line + "\n")
    if writer:
        writer.writerow((line, ""))


def _available_ram_bytes():
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
        return None

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
        return int(page_size * avail_pages)
    except (AttributeError, ValueError, OSError):
        return None


def _mode_wait_seconds(mode):
    return {
        "performance": 0,
        "balanced": 15,
        "conservative": 45,
    }.get(mode, 15)


def _mode_worker_cap(mode):
    return {
        "performance": None,
        "balanced": 8,
        "conservative": 4,
    }.get(mode, 8)


def _normalized_resource_mode(args):
    mode = str(getattr(args, "resourceMode", "balanced") or "balanced").strip().lower()
    if mode not in {"balanced", "conservative", "performance"}:
        mode = "balanced"
    args.resourceMode = mode
    return mode


def apply_resource_settings(args, writers=None):
    writer = None
    if writers:
        writer = writers.get("face_detection", {}).get("writer")

    mode = _normalized_resource_mode(args)
    args.minFreeRamGb = float(getattr(args, "minFreeRamGb", 2.0) or 0.0)
    args.useGpuFaceDetection = bool(getattr(args, "useGpuFaceDetection", True))
    args.torchGpuMemoryFraction = float(getattr(args, "torchGpuMemoryFraction", 0.85) or 0.0)

    worker_cap = _mode_worker_cap(mode)
    original_workers = int(getattr(args, "numWorkers", 1))
    effective_workers = max(1, original_workers)
    if worker_cap is not None:
        effective_workers = min(effective_workers, worker_cap)

    available_bytes = _available_ram_bytes()
    available_gb = available_bytes / (1024 ** 3) if available_bytes is not None else None
    if available_gb is not None and args.minFreeRamGb > 0 and available_gb < args.minFreeRamGb:
        effective_workers = 1

    if effective_workers != original_workers:
        _resource_log(
            f"Workers adjusted from {original_workers} to {effective_workers} in {mode} mode.",
            writer=writer,
        )
        args.numWorkers = effective_workers

    if mode == "conservative" and getattr(args, "faceDetDownscale", None) is not None:
        conservative_scale = min(float(args.faceDetDownscale), 0.5)
        if conservative_scale != args.faceDetDownscale:
            _resource_log(
                f"Face detection downscale adjusted from {args.faceDetDownscale:.2f} to {conservative_scale:.2f}.",
                writer=writer,
            )
            args.faceDetDownscale = conservative_scale

    if torch.cuda.is_available() and args.torchGpuMemoryFraction > 0:
        fraction = min(max(args.torchGpuMemoryFraction, 0.1), 1.0)
        try:
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            _resource_log(f"Set PyTorch GPU memory fraction to {fraction:.2f}.", writer=writer)
        except Exception as exc:
            _resource_log(f"Could not set PyTorch GPU memory fraction: {exc}", writer=writer)


def wait_for_memory_headroom(args, stage, writers=None):
    writer = None
    if writers:
        writer = writers.get("face_detection", {}).get("writer")

    mode = _normalized_resource_mode(args)
    min_free_ram_gb = float(getattr(args, "minFreeRamGb", 0.0) or 0.0)
    if min_free_ram_gb <= 0:
        return

    timeout = _mode_wait_seconds(mode)
    deadline = time.time() + timeout
    warned = False

    while True:
        available_bytes = _available_ram_bytes()
        if available_bytes is None:
            return

        available_gb = available_bytes / (1024 ** 3)
        if available_gb >= min_free_ram_gb:
            if warned:
                _resource_log(
                    f"{stage}: memory headroom recovered to {available_gb:.2f} GB.",
                    writer=writer,
                )
            return

        if not warned:
            _resource_log(
                f"{stage}: available RAM is {available_gb:.2f} GB, below the {min_free_ram_gb:.2f} GB target.",
                writer=writer,
            )
            warned = True

        if time.time() >= deadline:
            _resource_log(
                f"{stage}: continuing after wait timeout with {available_gb:.2f} GB available RAM.",
                writer=writer,
            )
            return

        time.sleep(1.0)

def fit_scenes_to_frames(args, scene, numFrames):
    """For segment runs: make the scene list cover exactly the extracted frames (0 .. numFrames)."""
    if not getattr(args, 'durationSec', 0) or not scene or numFrames <= 0:
        return scene
    base = scene[0][0] - scene[0][0].get_frames()
    fitted = []
    for s, e in scene:
        start, end = s.get_frames(), min(e.get_frames(), numFrames)
        if start < numFrames and end > start:
            fitted.append([start, end])
    if not fitted:
        fitted = [[0, numFrames]]
    fitted[0][0] = 0
    fitted[-1][1] = numFrames
    return [(base + start, base + end) for start, end in fitted]


def source_fps(args):
    """Real frame rate of the source video (the rate the extracted frames follow). 25 if unknown."""
    cached = getattr(args, '_sourceFps', None)
    if cached is not None:
        return cached
    fps = 25.0
    try:
        cap = cv2.VideoCapture(args.videoPath)
        value = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        if 1.0 < value < 1000.0:
            fps = value
    except Exception:
        pass
    # Treat anything within a hundredth of 25 as exactly 25, which keeps the original arithmetic.
    if abs(fps - 25.0) < 0.01:
        fps = 25.0
    else:
        print(f"Source video is {fps:.3f} fps: speaker audio is aligned using this rate.", flush=True)
    args._sourceFps = fps
    return fps


class BackgroundSceneDetect:
    """Runs scene_detect on a worker thread; result() waits for it, cancel() stops it."""
    def __init__(self, args, threshold):
        self._control = {}
        self._outcome = {}
        self._args = args
        self._threshold = threshold
        self._thread = threading.Thread(target=self._run, name="scene-detect", daemon=True)
        _background_jobs.append(self)
        self._thread.start()

    def _run(self):
        try:
            self._outcome["scene"] = scene_detect(self._args, threshold=self._threshold, control=self._control)
        except BaseException as exc:
            self._outcome["error"] = exc

    def result(self):
        # Wait in short steps so Ctrl+C / cancel is still handled while waiting.
        while self._thread.is_alive():
            self._thread.join(0.2)
        if self in _background_jobs:
            _background_jobs.remove(self)
        if "error" in self._outcome:
            raise self._outcome["error"]
        return self._outcome["scene"]

    def cancel(self):
        self._control["cancelled"] = True
        if self._thread is threading.current_thread():
            return
        # detect_scenes() resets its stop flag when it starts, so keep asking until the thread ends.
        deadline = time.time() + 30
        while self._thread.is_alive() and time.time() < deadline:
            manager = self._control.get("manager")
            if manager is not None:
                manager.stop()
            self._thread.join(0.2)


_background_jobs = []
_crop_cancel = threading.Event()
_active_crop_pools = []

def cancel_background_jobs():
    """Stop scene detection and face-crop workers that are still running (failed or cancelled run)."""
    for job in list(_background_jobs):
        try:
            job.cancel()
        except Exception:
            pass
        if job in _background_jobs:
            _background_jobs.remove(job)
    if _active_crop_pools:
        _crop_cancel.set()
        for pool in list(_active_crop_pools):
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass


def scene_detect(args, threshold=17.0, min_scene_len=5, control=None):
    videoManager = VideoManager([args.videoFilePath])
    statsManager = StatsManager()
    sceneManager = SceneManager(statsManager)
    if control is not None:
        control["manager"] = sceneManager
    sceneManager.add_detector(ContentDetector(threshold=threshold, min_scene_len=min_scene_len))

    baseTimecode = videoManager.get_base_timecode()
    videoManager.set_downscale_factor()

    # When only a segment is processed, detect scenes in that segment only. Frames are extracted
    # for the segment alone, so scene frame numbers must count from the segment start.
    segmentOffset = None
    if getattr(args, 'durationSec', 0):
        segmentStart = baseTimecode + float(args.startSec)
        segmentEnd = baseTimecode + float(args.startSec + args.durationSec)
        videoManager.set_duration(start_time=segmentStart, end_time=segmentEnd)
        segmentOffset = segmentStart.get_frames()

    videoManager.start()
    sceneManager.detect_scenes(frame_source=videoManager)
    if control is not None and control.get("cancelled"):
        videoManager.release()
        raise RuntimeError("Scene detection cancelled.")

    sceneList = sceneManager.get_scene_list(baseTimecode)

    if not sceneList:
        if segmentOffset is None:
            sceneList = [(baseTimecode, videoManager.get_duration())]
        else:
            sceneList = [(segmentStart, segmentEnd)]

    if segmentOffset is not None:
        sceneList = [(baseTimecode + max(0, s.get_frames() - segmentOffset), baseTimecode + max(0, e.get_frames() - segmentOffset))
                     for s, e in sceneList]

    savePath = os.path.join(args.pyworkPath, 'scene.pckl')
    with open(savePath, 'wb') as fil:
        pickle.dump(sceneList, fil)

    sys.stderr.write(
        '"%s" - scenes detected %d\n'
        % (args.videoFilePath, len(sceneList))
    )

    videoManager.release()
    return sceneList

def face_orientation_score(kps):
    """
    Returns 0 when eye and mouth landmarks are clearly flipped, otherwise 1.
    """
    kps = np.asarray(kps, dtype=np.float32)
    if kps.shape != (5, 2) or np.isnan(kps).any() or np.isinf(kps).any():
        return 0.0

    le, re, _, lm, rm = kps

    eye_dist = np.linalg.norm(re - le)

    if eye_dist < 1e-6:
        return 0.0

    return 1.0

def not_real_face(conf, kps, writers=None):
    writer = None
    if writers:
        writer = writers.get("face_check", {}).get("writer")
    kps = np.asarray(kps)

    if conf < 0.35:
        if writer: writer.writerow([f"confidence: {conf}", "is_valid = False", "low_conf"])
        return True
    
    if kps.shape != (5, 2):
        if writer: writer.writerow([f"confidence: {conf}", "is_valid = False", "invalid_kps"])
        return True
    
    if np.isnan(kps).any() or np.isinf(kps).any():
        if writer: writer.writerow([f"confidence: {conf}", "is_valid = False", "nan_or_inf_kps"])
        return True
    
    if writer: writer.writerow([f"confidence: {conf}", "is_valid = True", "valid_face"])
    return False

class _OrderedFrameReader:
    """Reads a known sequence of frame indices ahead of time on worker threads."""
    def __init__(self, flist, indices, workers=4, lookahead=12):
        from concurrent.futures import ThreadPoolExecutor
        self.flist = flist
        self.indices = indices
        self.lookahead = lookahead
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.pending = {}
        self.next_pos = 0
        self._fill()

    def _fill(self):
        while self.next_pos < len(self.indices) and len(self.pending) < self.lookahead:
            idx = self.indices[self.next_pos]
            self.next_pos += 1
            if idx not in self.pending and 0 <= idx < len(self.flist):
                self.pending[idx] = self.pool.submit(cv2.imread, self.flist[idx])

    def read(self, idx):
        future = self.pending.pop(idx, None)
        image = future.result() if future is not None else cv2.imread(self.flist[idx])
        self._fill()
        return image

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.pending.clear()


def inference_video(args, scene, writers=None):

    writer = None
    if writers:
        writer = writers.get("face_detection", {}).get("writer")
    min_avg_face_size_ratio = getattr(args, 'minAvgFaceSizeRatio', 0.65)

    if writer: writer.writerow(("Printed as rows like 'print' function", ""))

    gpu_face_detection = bool(getattr(args, "useGpuFaceDetection", True) and torch.cuda.is_available())
    providers = ['CPUExecutionProvider']
    if gpu_face_detection:
        providers.insert(0, 'CUDAExecutionProvider')

    sys.stderr.write(f"CUDA available: {torch.cuda.is_available()}\n")
    sys.stderr.write(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}\n")
    sys.stderr.write(f"Face detection backend: {'GPU' if gpu_face_detection else 'CPU'}\n")
    if writer: 
        writer.writerow((f"CUDA available: {torch.cuda.is_available()}", ""))
        writer.writerow((f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", ""))
        writer.writerow((f"Face detection backend: {'GPU' if gpu_face_detection else 'CPU'}", ""))

    model_root_path = get_resource_path(".")
    # Only the box, 5 keypoints, confidence and embedding are used downstream, so skip the
    # landmark and gender/age models that would otherwise run on every detected face.
    detector = FaceAnalysis(name="buffalo_l", root=model_root_path, providers=providers, allowed_modules=['detection', 'recognition'])
    detector.prepare(ctx_id=0 if gpu_face_detection else -1, det_size=(640, 640))

    flist = glob.glob(os.path.join(args.pyframesPath, '*.jpg'))
    flist.sort()
    dets = []

    # Decode the frames that will be detected on a few background threads, in order,
    # so the detector is not waiting on JPG decoding.
    wanted = []
    for shot in scene:
        s0, e0 = shot[0].frame_num, shot[1].frame_num
        if e0 < s0:
            continue
        counter = 0
        for f in range(s0, e0):
            if not (counter % 5 != 0 and f != e0 - 1):
                wanted.append(f)
            counter += 1
    frame_reader = _OrderedFrameReader(flist, wanted, workers=max(1, min(4, int(getattr(args, "numWorkers", 1)))))


    try:
        for i, shot in enumerate(scene):
            start = shot[0].frame_num
            end = shot[1].frame_num
            scene_counter = 0

            if end < start:
                continue

            for fidx in range(start, end):
                fname = flist[fidx]

                if (scene_counter % 5 != 0 and fidx != end - 1):

                    dets.append([])
                    if writer: writer.writerow((f"----Skipping for faster computation: {fidx}", ""))
                    scene_counter += 1
                    continue

                image = frame_reader.read(fidx)
                imageNumpy = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                scale = args.faceDetDownscale
                expected_w = int(1920 * scale)
                expected_h = int(1080 * scale)

                h0, w0 = imageNumpy.shape[:2]
                wS = min(w0, expected_w)
                hS = min(h0, expected_h)
                img_small = cv2.resize(imageNumpy, (wS, hS), interpolation=cv2.INTER_LINEAR)
                sx = w0 / float(wS)
                sy = h0 / float(hS)

                faces = detector.get(img_small)
                data = []
                candidates = []

                for face in faces:
                    conf = float(face.det_score)
                    x1, y1, x2, y2 = face.bbox.astype(int)
                    kps_small  = np.asarray(face.kps,  dtype=np.float32)

                    x1f = x1 * sx
                    y1f = y1 * sy
                    x2f = x2 * sx
                    y2f = y2 * sy
                    if x1f < 0 or x2f > (w0 - 1):
                        if writer:
                            writer.writerow((f"Frame: {fidx}", f"Confidence: {conf}", "REJECTED_OUTSIDE_FRAME_X"))
                        continue

                    x1c = np.clip(x1f, 0, w0 - 1)
                    y1c = np.clip(y1f, 0, h0 - 1)
                    x2c = np.clip(x2f, 0, w0 - 1)
                    y2c = np.clip(y2f, 0, h0 - 1)
                    bbox = np.array([x1c, y1c, x2c, y2c], dtype=np.float32)

                    kps_small = np.asarray(face.kps, dtype=np.float32)
                    kps_full = kps_small.copy()
                    kps_full[:, 0] *= sx
                    kps_full[:, 1] *= sy
                    kps_full[:, 0] = np.clip(kps_full[:, 0], 0, w0 - 1)
                    kps_full[:, 1] = np.clip(kps_full[:, 1], 0, h0 - 1)

                    if (not_real_face(conf, kps_full, writers=writers)):
                        if writer: writer.writerow((f"Frame: {fidx}", f"Confidence: {conf}", f"REJECTED"))
                        continue

                    face_size = max(float(x2c - x1c), float(y2c - y1c))
                    embedding = getattr(face, 'normed_embedding', None)
                    if embedding is not None:
                        embedding = np.asarray(embedding, dtype=np.float32)

                    candidates.append({
                        'frame': fidx,
                        'bbox': (bbox).tolist(),
                        'conf': conf,
                        'scene': i,
                        'kps': kps_full,
                        'embedding': embedding,
                        'size': face_size,
                    })

                avg_face_size = float(np.mean([candidate['size'] for candidate in candidates])) if candidates else 0.0
                min_face_size = avg_face_size * min_avg_face_size_ratio
                if writer and candidates:
                    writer.writerow((f"Frame: {fidx}", f"Average face size: {avg_face_size:.2f}", f"Min accepted size: {min_face_size:.2f}"))

                for candidate in candidates:
                    if candidate['size'] < min_face_size:
                        if writer:
                            writer.writerow((f"Frame: {fidx}", f"Confidence: {candidate['conf']}", f"Size: {candidate['size']:.2f}", "REJECTED_BELOW_AVERAGE"))
                        continue

                    if writer:
                        writer.writerow((f"Frame: {fidx}", f"Confidence: {candidate['conf']}", f"Size: {candidate['size']:.2f}", "ACCEPTED"))
                    candidate.pop('size')
                    data.append(candidate)
            
                if writer: writer.writerow((f"----Added detection to all detections for frame: {fidx}", ""))
                dets.append(data)
                scene_counter += 1
                
                sys.stderr.write('"%s"-%05d; %d dets\r' % (args.videoFilePath, fidx, len(dets[-1])))
    finally:
        frame_reader.close()

    savePath = os.path.join(args.pyworkPath,'faces.pckl')
    with open(savePath, 'wb') as fil:
        pickle.dump(dets, fil)
        
    return dets

def bb_intersection_over_union(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def _bbox_center_and_size(face):
    bbox = face.get('bbox')
    if bbox is None:
        return None

    bbox = np.asarray(bbox, dtype=np.float32)
    if bbox.shape[0] != 4 or np.isnan(bbox).any() or np.isinf(bbox).any():
        return None

    x1, y1, x2, y2 = bbox
    width = float(x2 - x1)
    height = float(y2 - y1)
    size = max(width, height)
    if size <= 1e-6:
        return None

    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32), size

def _reasonable_same_face_distance(faceA, faceB):
    center_sizeA = _bbox_center_and_size(faceA)
    center_sizeB = _bbox_center_and_size(faceB)
    if center_sizeA is None or center_sizeB is None:
        return False

    centerA, sizeA = center_sizeA
    centerB, sizeB = center_sizeB
    avg_size = (sizeA + sizeB) * 0.5
    frame_gap = abs(int(faceA.get('frame', 0)) - int(faceB.get('frame', 0)))

    center_distance = float(np.linalg.norm(centerA - centerB))
    max_reasonable_distance = avg_size * (1.5 + (math.sqrt(max(frame_gap, 1)) * 0.75))
    return center_distance <= max_reasonable_distance

def embedding_similarity(faceA, faceB):
    if not _reasonable_same_face_distance(faceA, faceB):
        return None

    embeddingA = faceA.get('embedding')
    embeddingB = faceB.get('embedding')
    if embeddingA is None or embeddingB is None:
        return None

    embeddingA = np.asarray(embeddingA, dtype=np.float32)
    embeddingB = np.asarray(embeddingB, dtype=np.float32)
    norm = np.linalg.norm(embeddingA) * np.linalg.norm(embeddingB)
    if norm <= 1e-6:
        return None

    return float(np.dot(embeddingA, embeddingB) / norm)

def track_shot(args, sceneFaces):
    iouThres  = 0.2
    embeddingSimThres = getattr(args, 'faceEmbeddingSimThreshold', 0.35)
    tracks    = []
        
    while True:
        track = []
        for idx, frameFaces in enumerate(sceneFaces):
            for face in frameFaces:
                if track == []:
                    track.append(face)
                    frameFaces.remove(face)
                elif face['frame'] - track[-1]['frame'] <= (args.maxMissedDetSec * args.fps):
                    iou = bb_intersection_over_union(face['bbox'], track[-1]['bbox'])
                    if iou <= iouThres:
                        similarity = embedding_similarity(face, track[-1])
                        if similarity is None or similarity < embeddingSimThres:
                            continue
                    track.append(face)
                    frameFaces.remove(face)
                else:
                    break
        if track == []:
            break
        elif len(track) > args.minTrackFrames:
            frameNum       = numpy.array([ f['frame'] for f in track ])
            detScores      = numpy.array([ f['conf'] for f in track ])
            bboxes         = numpy.array([numpy.array(f['bbox']) for f in track])
            kps            = numpy.array([numpy.array(f['kps']) for f in track])
            frameI         = numpy.arange(frameNum[0],frameNum[-1]+1)
            detScores_full = np.full(len(frameI), np.nan, dtype=float)
            detScores_full[np.searchsorted(frameI, frameNum)] = detScores
            
            x = detScores_full
            mask = np.isnan(x)
            idx = np.where(~mask, np.arange(len(x)), 0)
            np.maximum.accumulate(idx, out=idx)
            filled = x[idx]

            detScores_full = filled
            bboxesI    = []
            for ij in range(0,4):
                interpfn  = interp1d(frameNum, bboxes[:,ij])
                bboxesI.append(interpfn(frameI))
            bboxesI = numpy.stack(bboxesI, axis=1)

            kpsI = np.empty((len(frameI), 5, 2), dtype=float)
            for kp_i in range(5):
                for xy in range(2):
                    interpfn = interp1d(frameNum, kps[:, kp_i, xy])
                    kpsI[:, kp_i, xy] = interpfn(frameI)

            if max(numpy.mean(bboxesI[:,2]-bboxesI[:,0]), numpy.mean(bboxesI[:,3]-bboxesI[:,1])) > args.minFaceSizePx:
                tracks.append({'frame':frameI,'bbox':bboxesI, "scores": detScores_full, "kps": kpsI})
    return tracks
_frame_cache = {}
_frame_cache_max = 150
# Re-entrant: the Ctrl+C handler runs cleanup on the main thread, which may already hold this lock.
_frame_cache_lock = threading.RLock()

def _read_frame_cached(flist, frame_idx):
    """Read frame with simple LRU-like caching to avoid redundant disk reads across tracks."""
    global _frame_cache
    with _frame_cache_lock:
        cached = _frame_cache.get(frame_idx)
    if cached is not None:
        return cached
    # Decode outside the lock so several tracks can read frames at once.
    image = cv2.imread(flist[frame_idx])
    if image is not None:
        with _frame_cache_lock:
            if frame_idx not in _frame_cache:
                while len(_frame_cache) >= _frame_cache_max:
                    del _frame_cache[next(iter(_frame_cache))]
                _frame_cache[frame_idx] = image
    return image

def clear_frame_cache():
    """Call after all crop_video calls are done to free memory."""
    global _frame_cache
    with _frame_cache_lock:
        _frame_cache.clear()
    with _track_audio_lock:
        _track_audio_cache.update(path=None, rate=None, data=None, failed=False)


def release_run_resources(writers=None, release_memory=True):
    cancel_background_jobs()
    if writers:
        for entry in writers.values():
            try:
                entry["file"].close()
            except Exception:
                pass

    if release_memory:
        clear_frame_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cleanup_run_resources(args, writers=None, release_memory=True):
    release_run_resources(writers=writers, release_memory=release_memory)

    for attr in ("pyaviPath", "pyframesPath", "pyworkPath", "pycropPath", "savePath"):
        path = getattr(args, attr, None)
        if path and os.path.exists(path):
            try:
                rmtree(path)
            except Exception as e:
                print(f"[WARN] Cleanup could not remove {path}: {e}", flush=True)
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

def _padded_crop(image, pad, y0, y1, x0, x1, fill=110):
    """Same pixels as numpy.pad(image, pad, constant=fill)[y0:y1, x0:x1], without copying the whole frame."""
    h, w = image.shape[:2]
    ys, ye, _ = slice(y0, y1).indices(h + 2 * pad)
    xs, xe, _ = slice(x0, x1).indices(w + 2 * pad)
    out_h, out_w = max(ye - ys, 0), max(xe - xs, 0)
    out = numpy.full((out_h, out_w, image.shape[2]), fill, dtype=image.dtype)
    if out_h == 0 or out_w == 0:
        return out
    # Overlap of the requested window with the real image, in image coordinates.
    iy0, iy1 = max(ys - pad, 0), min(ye - pad, h)
    ix0, ix1 = max(xs - pad, 0), min(xe - pad, w)
    if iy1 > iy0 and ix1 > ix0:
        oy, ox = iy0 - (ys - pad), ix0 - (xs - pad)
        out[oy:oy + (iy1 - iy0), ox:ox + (ix1 - ix0)] = image[iy0:iy1, ix0:ix1]
    return out


_track_audio_cache = {"path": None, "rate": None, "data": None, "failed": False}
# Re-entrant for the same reason as _frame_cache_lock.
_track_audio_lock = threading.RLock()

def _load_track_audio(path):
    """
    Read the extracted mono wav once per run so track audio can be sliced in-process.
    Returns (None, None) if it cannot be read; that is remembered so it is not retried per track.
    """
    with _track_audio_lock:
        if _track_audio_cache["path"] != path:
            import warnings
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rate, data = wavfile.read(path)
                _track_audio_cache.update(path=path, rate=rate, data=data, failed=False)
            except Exception as exc:
                _track_audio_cache.update(path=path, rate=None, data=None, failed=True)
                print(f"[WARN] Could not load {path} for in-process audio slicing ({exc}); using ffmpeg per track.", flush=True)
        return _track_audio_cache["rate"], _track_audio_cache["data"]


def _write_track_audio(args, audioStart, audioEnd, audioTmp):
    """
    Writes the same samples ffmpeg's -ss/-to slice produces. Returns False when the fast path
    does not apply (unexpected wav format or a range past the end), so the caller uses ffmpeg.
    """
    try:
        rate, data = _load_track_audio(args.audioFilePath)
        if data is None or rate != 16000 or data.ndim != 1 or data.dtype != numpy.int16:
            return False
        start = int(round(float(f"{audioStart:.3f}") * rate))
        end = int(round(float(f"{audioEnd:.3f}") * rate))
        if start < 0 or end > data.shape[0] or end <= start:
            return False
        wavfile.write(audioTmp, rate, data[start:end])
        return True
    except Exception:
        return False


def crop_video(args, flist, track, ffmpeg, cropFile):
    vOut = cv2.VideoWriter(cropFile + 't.avi', cv2.VideoWriter_fourcc(*'XVID'), 25, (224,224))
    try:
        return _crop_video_body(args, flist, track, ffmpeg, cropFile, vOut)
    except BaseException:
        vOut.release()  # do not leave the crop file open if this track fails or is cancelled
        raise


def _replace_with_retry(src, dst, attempts=20, delay=0.1):
    # On Windows a virus scanner or indexer can briefly hold a file that was just closed.
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def _crop_video_body(args, flist, track, ffmpeg, cropFile, vOut):
    dets = {'x':[], 'y':[], 's':[]}
    for det in track['bbox']:
        dets['s'].append(max((det[3]-det[1]), (det[2]-det[0]))/2) 
        dets['y'].append((det[1]+det[3])/2)
        dets['x'].append((det[0]+det[2])/2)
    dets['s'] = signal.medfilt(dets['s'], kernel_size=13)
    dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
    dets['y'] = signal.medfilt(dets['y'], kernel_size=13)
    cs = args.faceCropScale
    for fidx, frame in enumerate(track['frame']):
        if _crop_cancel.is_set():
            vOut.release()
            raise RuntimeError("Face cropping cancelled.")
        bs  = dets['s'][fidx]
        bsi = int(bs * (1 + 2 * cs))
        image = _read_frame_cached(flist, frame)
        if image is None:
            continue
        my = dets['y'][fidx] + bsi
        mx = dets['x'][fidx] + bsi
        face = _padded_crop(image, bsi, int(my-bs), int(my+bs*(1+2*cs)), int(mx-bs*(1+cs)), int(mx+bs*(1+cs)))
        if face.size == 0:
            continue
        vOut.write(cv2.resize(face, (224, 224)))

    audioTmp    = cropFile + '.wav'
    # Frame numbers follow the source frame rate, so the audio range must use it too.
    trackFps    = source_fps(args)
    if trackFps == 25.0:
        audioStart  = (track['frame'][0]) / 25
        audioEnd    = (track['frame'][-1]+1) / 25
    else:
        audioStart  = (track['frame'][0]) / trackFps
        audioEnd    = (track['frame'][-1]+1) / trackFps
    vOut.release()
    command = [
        ffmpeg,
        "-y",
        "-i", args.audioFilePath,
        "-async", "1",
        "-ac", "1",
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-threads", str(args.numWorkers),
        "-ss", f"{audioStart:.3f}",
        "-to", f"{audioEnd:.3f}",
        audioTmp,
        "-loglevel", "error",
    ]
    if not _write_track_audio(args, audioStart, audioEnd, audioTmp):
        run_ffmpeg_command(command, f"cropping audio for {os.path.basename(cropFile)}")
    # The scoring stage reads the .wav and the video frames separately, so the audio never
    # needs muxing into the crop video: keep the video stream as it was written.
    _replace_with_retry(cropFile + 't.avi', cropFile + '.avi')
    return {'track':track, 'proc_track':dets}

def crop_videos(args, flist, tracks, ffmpeg, show_progress=False):
    """
    Crops every face track, several at a time. Each track writes only its own files, so the
    results are the same as cropping them one by one; the returned list keeps track order.
    """
    from concurrent.futures import ThreadPoolExecutor
    crop_files = [os.path.join(args.pycropPath, '%05d' % ii) for ii in range(len(tracks))]
    workers = max(1, min(int(getattr(args, "numWorkers", 1) or 1), 8, max(len(tracks), 1)))

    from concurrent.futures import TimeoutError as FutureTimeout
    if tracks:
        _load_track_audio(args.audioFilePath)  # load once, before the workers start

    def job(ii):
        return crop_video(args, flist, tracks[ii], ffmpeg, crop_files[ii])

    _crop_cancel.clear()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="face-crop")
    _active_crop_pools.append(pool)
    progress = tqdm.tqdm(total=len(tracks), desc="Video face cropping") if show_progress else None
    results = []
    try:
        futures = [pool.submit(job, ii) for ii in range(len(tracks))]
        for future in futures:
            while True:
                try:
                    # Short waits keep Ctrl+C / cancel responsive while workers run.
                    results.append(future.result(timeout=0.2))
                    break
                except FutureTimeout:
                    continue
            if progress is not None:
                progress.update(1)
    except BaseException:
        # Stop the other workers and wait for them, so no crop file is still open
        # when the caller cleans up the run folders.
        _crop_cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        if progress is not None:
            progress.close()
        if pool in _active_crop_pools:
            _active_crop_pools.remove(pool)
    pool.shutdown(wait=True)
    return results


def extract_MFCC(file, outPath):
    sr, audio = wavfile.read(file)
    mfcc = python_speech_features.mfcc(audio,sr)
    featuresPath = os.path.join(outPath, file.split('\\')[-1].replace('.wav', '.npy'))
    numpy.save(featuresPath, mfcc)

def evaluate_network(files, args):
    s = talkNet()
    s.loadParameters(args.talknetModelPath)
    sys.stderr.write("Model \"%s\" loaded from previous state! \r\n"%args.talknetModelPath)
    s.eval()
    allScores = []
    srcFps = source_fps(args)
    durationSet = {1,1,1,2,2,2,3,3,4,5,6}
    for file in tqdm.tqdm(files, total = len(files), desc="TalkNet inference"):
        fileName = os.path.splitext(file.split('\\')[-1])[0]
        _, audio = wavfile.read(os.path.join(args.pycropPath, fileName + '.wav'))
        audioFeature = python_speech_features.mfcc(audio, 16000, numcep = 13, winlen = 0.025, winstep = 0.010)
        video = cv2.VideoCapture(os.path.join(args.pycropPath, fileName + '.avi'))
        videoFeature = []
        while video.isOpened():
            ret, frames = video.read()
            if ret == True:
                face = cv2.cvtColor(frames, cv2.COLOR_BGR2GRAY)
                face = cv2.resize(face, (224,224))
                face = face[int(112-(112/2)):int(112+(112/2)), int(112-(112/2)):int(112+(112/2))]
                videoFeature.append(face)
            else:
                break
        video.release()
        videoFeature = numpy.array(videoFeature)
        # TalkNet expects 25 video frames per second. For other source rates, pick the frame
        # nearest to each 1/25 s step; the scores are mapped back to source frames below.
        nativeFrames = videoFeature.shape[0]
        resampled = srcFps != 25.0 and nativeFrames > 0
        if resampled:
            n25 = max(1, int(round(nativeFrames * 25.0 / srcFps)))
            pick = numpy.minimum(numpy.round(numpy.arange(n25) * srcFps / 25.0).astype(int), nativeFrames - 1)
            videoFeature = videoFeature[pick]
        length = min((audioFeature.shape[0] - audioFeature.shape[0] % 4) / 100, videoFeature.shape[0] / 25)
        audioFeature = audioFeature[:int(round(length * 100)),:]
        videoFeature = videoFeature[:int(round(length * 25)),:,:]
        allScore = []
        for duration in durationSet:
            batchSize = int(math.ceil(length / duration))
            scores = []
            with torch.no_grad(), torch.cuda.amp.autocast():
                for i in range(batchSize):
                    inputA = torch.FloatTensor(audioFeature[i * duration * 100:(i+1) * duration * 100,:]).unsqueeze(0).cuda()
                    inputV = torch.FloatTensor(videoFeature[i * duration * 25: (i+1) * duration * 25,:,:]).unsqueeze(0).cuda()
                    embedA = s.model.forward_audio_frontend(inputA)
                    embedV = s.model.forward_visual_frontend(inputV)	
                    embedA, embedV = s.model.forward_cross_attention(embedA, embedV)
                    out = s.model.forward_audio_visual_backend(embedA, embedV)
                    score = s.lossAV.forward(out, labels = None)
                    scores.extend(score)
            allScore.append(scores)
        allScore = numpy.round((numpy.mean(numpy.array(allScore), axis = 0)), 1).astype(float)
        if resampled and len(allScore) > 0:
            back = numpy.minimum(numpy.round(numpy.arange(nativeFrames) * 25.0 / srcFps).astype(int), len(allScore) - 1)
            allScore = allScore[back]
        allScores.append(allScore)	
    return allScores

def visualization(tracks, scores, ffmpeg, args):
    flist = glob.glob(os.path.join(args.pyframesPath, '*.jpg'))
    flist.sort()
    faces = [[] for i in range(len(flist))]
    for tidx, track in enumerate(tracks):
        score = scores[tidx]
        for fidx, frame in enumerate(track['track']['frame'].tolist()):
            s = score[max(fidx - 2, 0): min(fidx + 3, len(score) - 1)]
            s = numpy.mean(s)
            faces[frame].append({'track':tidx, 'score':float(s),'s':track['proc_track']['s'][fidx], 'x':track['proc_track']['x'][fidx], 'y':track['proc_track']['y'][fidx], "conf": track["scores"][fidx]})
    firstImage = cv2.imread(flist[0])
    fw = firstImage.shape[1]
    fh = firstImage.shape[0]
    vOut = cv2.VideoWriter(os.path.join(args.pyaviPath, 'video_only.avi'), cv2.VideoWriter_fourcc(*'XVID'), 25, (fw,fh))
    colorDict = {0: 0, 1: 255}
    for fidx, fname in tqdm.tqdm(enumerate(flist), total = len(flist)):
        image = cv2.imread(fname)
        for face in faces[fidx]:
            clr = colorDict[int((face['score'] >= 0))]
            txt = f"{round(face['score'], 1)}: {face['track']}, conf: {face['conf']:.2f}"
            cv2.rectangle(image, (int(face['x']-face['s']), int(face['y']-face['s'])), (int(face['x']+face['s']), int(face['y']+face['s'])),(0,clr,255-clr),10)
            cv2.putText(image,'%s'%(txt), (int(face['x']-face['s']), int(face['y']-face['s']-5)), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,clr,255-clr),5)
        vOut.write(image)
    vOut.release()
    command = [
        ffmpeg,
        "-y",
        "-i", os.path.join(args.pyaviPath, 'video_only.avi'),
        "-i", os.path.join(args.pyaviPath, 'audio.wav'),
        "-threads", str(args.numWorkers),
        "-c:v", "copy",
        "-c:a", "copy",
        os.path.join(args.pyaviPath, 'video_out.avi'),
        "-loglevel", "error",
    ]
    run_ffmpeg_command(command, "muxing visualization output")

def _frame_file_ok(path):
    try:
        return os.path.getsize(path) > 0
    except OSError:
        return False


class _FrameUnreadable(Exception):
    pass

class _LazyFrame:
    """Decodes a frame from disk on first use, then reuses it."""
    def __init__(self, path):
        self.path = path
        self._image = None
        self._loaded = False

    def get(self):
        if not self._loaded:
            self._image = cv2.imread(self.path)
            self._loaded = True
        if self._image is None:
            raise _FrameUnreadable(self.path)
        return self._image

def is_focused(focus, full_frame, face, prev_state=None, vOut_debug=None, return_debug=False, speaker=False):
    if isinstance(full_frame, _LazyFrame):
        full_frame = full_frame.get()
    if return_debug:
        score, crop, mask = focus.score(full_frame, face["bbox"], face["kps"], return_debug=return_debug)
        if crop is not None:
            dbg = FocusGate.overlay_mask(crop, mask)
            cv2.putText(dbg, "None" if score is None else f"{score:.3f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            vOut_debug.write(dbg)
    else:
        score = focus.score(full_frame, face["bbox"], face["kps"], return_debug=return_debug)

    state = focus.is_focused(score, prev=prev_state, speaker=speaker)
    return state, score

def compute_decisions(scene_frames, n_frames, flist, faces_per_frame, frame_w, frame_h, writer=None):

    if writer: 
        writer.writerow(("target_track", "target_center_x", "target_center_y", "target_box_s", "scene_idx", "decision", "frame_idx"))

    precomputed_decisions = []
    last_speaker = None

    for i, (start, end) in tqdm.tqdm(enumerate(scene_frames), total = len(scene_frames), desc="Decision making"):
        last_speaker = None
        for fidx in range(start, end):
            if fidx >= n_frames or fidx >= len(flist):
                continue

            # This path never looks at the pixels, so check the frame file is present and
            # non-empty instead of decoding every full-size JPG. (A JPG that exists but
            # cannot be decoded is no longer skipped here.)
            if not _frame_file_ok(flist[fidx]):
                continue

            target_track = None
            frame_faces = faces_per_frame[fidx]
            decision = ""

            if frame_faces:
                face = max(frame_faces, key=lambda f: f["score"])
                if writer: writer.writerow(("Speaker", face))
                state = None
                speaking = None
                if face["score"] > 0:
                    speaking = face["track"]
                    decision = "Speaker"
                    target_track = face["track"]
                else:
                    visible = None
                    if last_speaker is not None:
                        visible = [f for f in frame_faces if f['track'] == last_speaker["track"]]
                    if visible:
                        target_track = last_speaker["track"]
                        decision = last_speaker["dec"]                        
                    else:
                        decision = "Biggest face"
                        target_track = max(frame_faces, key=lambda f: f["s"])["track"]
            else:
                target_track = last_speaker["track"] if last_speaker else None
                decision = "Freezing"

            target_center_x = frame_w // 2
            target_center_y = frame_h // 2
            target_box_s = 0

            if target_track is not None:
                visible = [f for f in frame_faces if f['track']==target_track]
                if visible:
                    target_center_x = int(visible[0]['x'])
                    target_center_y = int(visible[0]['y'])
                    target_box_s = int(visible[0]['s'])

                elif precomputed_decisions:
                    target_center_x = precomputed_decisions[-1]["x_offset"]
                    target_center_y = precomputed_decisions[-1]["y_offset"]
                    target_box_s = precomputed_decisions[-1]["size"]

            elif precomputed_decisions:
                target_center_x = precomputed_decisions[-1]["x_offset"]
                target_center_y = precomputed_decisions[-1]["y_offset"]
                target_box_s = precomputed_decisions[-1]["size"]

            precomputed_decisions.append({
                "target_track": target_track,
                "size": target_box_s,
                "x_offset": target_center_x,
                "y_offset": target_center_y,
                "decision": decision,
                "frame_idx": fidx,
                "scene": i
            })

            if writer: writer.writerow((target_track, target_center_x, target_center_y, target_box_s, i, decision, fidx))

            last_speaker = {"track": target_track, "dec": decision}

    return precomputed_decisions

def compute_decisions_CPBD(args, scene_frames, n_frames, flist, faces_per_frame, frame_w, frame_h, writer=None):

    focus = FocusGate(crop_size=224, pad=0.2, t_focus=0.4, t_blur=0.34, t_speaker=0.2)

    vOut_debug = None
    if writer: 
        writer.writerow(("target_track", "target_center_x", "target_center_y", "target_box_s", "scene_idx", "decision", "frame_idx"))
        vOut_debug = cv2.VideoWriter(os.path.join(args.debugPath, 'debug_mask.avi'), cv2.VideoWriter_fourcc(*'XVID'), args.fps, (224, 224))

    precomputed_decisions = []
    last_speaker = None

    for i, (start, end) in tqdm.tqdm(enumerate(scene_frames), total = len(scene_frames), desc="Decision making"):
        focus_state = {"tid": None, "state": None, "speaker": False} if focus else None
        last_speaker = None
        for fidx in range(start, end):
            if fidx >= n_frames or fidx >= len(flist):
                continue

            # Decode the frame only when a focus score is actually needed.
            if not _frame_file_ok(flist[fidx]):
                continue
            full_frame = _LazyFrame(flist[fidx])
            try:

                target_track = None
                frame_faces = faces_per_frame[fidx]
                decision = ""
            
                if frame_faces:
                    face = max(frame_faces, key=lambda f: f["score"])
                    if writer: writer.writerow(("Speaker", face))
                    state = None
                    speaking = None
                    if face["score"] > 0:
                        speaking = face["track"]
                        track = face["track"]
                        tid = focus_state.get("tid", None)
                        state = focus_state.get("state", None)
                        speaker = focus_state.get("speaker", None)
                        if state is None or tid != track or not speaker:
                            state, _ = is_focused(focus, full_frame, face, vOut_debug=vOut_debug, return_debug=False, speaker=True)
                            focus_state = {"tid": track, "state": state, "speaker": True}
                    if state:
                        speaking = face["track"]
                        decision = "Speaker"
                        target_track = face["track"]
                    else:
                        skip = True
                        if last_speaker is not None:
                            visible = [f for f in frame_faces if f['track'] == last_speaker["track"]]
                            if visible:
                                if state is None:
                                    tid = focus_state.get("tid", None)
                                    state = focus_state.get("state", None)
                                    track = visible[0]["track"]
                                    if tid != track:
                                        state = None
                                    state, _ = is_focused(focus, full_frame, visible[0], vOut_debug=vOut_debug, prev_state=state, return_debug=False)
                                    focus_state = {"tid": track, "state": state, "speaker": False}
                                    if (state):
                                        skip = False
                                else:
                                    skip = False

                        if (not skip):
                            target_track = last_speaker["track"]
                            decision = last_speaker["dec"]
                        else:
                            decision = "Biggest face"
                            pure = False
                            states = []

                            for face in sorted(frame_faces, key=lambda f: f["s"], reverse=True):
                                track = face["track"]
                                state, face_score = is_focused(focus, full_frame, face, vOut_debug=vOut_debug, return_debug=False)
                                focus_state = {"tid": track, "state": state, "speaker": False}

                                if state:
                                    target_track = face["track"]
                                    decision = "Biggest Accepted face"
                                    pure = True
                                    break

                                states.append({"tid": track, "score": face_score})

                            if not pure:
                                if speaking is not None:
                                    target_track = speaking
                                    decision = "Speaker"
                                elif last_speaker is not None and [f for f in frame_faces if f['track'] == last_speaker["track"]]:
                                    target_track = last_speaker["track"]
                                    decision = last_speaker["dec"]
                                else :
                                    target_track = None
                                    max_score = max(
                                        (s for s in states if s.get("score") is not None),
                                        key=lambda s: s["score"],
                                        default=None
                                    )
                                    if max_score is not None:
                                        target_track = max_score["tid"]
                                    else:
                                        target_track = max(frame_faces, key=lambda f: f["s"])["track"]
                                    decision = "Fallback: Biggest face"
                else:
                    target_track = last_speaker["track"] if last_speaker else None
                    decision = "Freezing"

                target_center_x = frame_w // 2
                target_center_y = frame_h // 2
                target_box_s = 0

                if target_track is not None:
                    visible = [f for f in frame_faces if f['track']==target_track]
                    if visible:
                        target_center_x = int(visible[0]['x'])
                        target_center_y = int(visible[0]['y'])
                        target_box_s = int(visible[0]['s'])

                    elif precomputed_decisions:
                        target_center_x = precomputed_decisions[-1]["x_offset"]
                        target_center_y = precomputed_decisions[-1]["y_offset"]
                        target_box_s = precomputed_decisions[-1]["size"]

                elif precomputed_decisions:
                    target_center_x = precomputed_decisions[-1]["x_offset"]
                    target_center_y = precomputed_decisions[-1]["y_offset"]
                    target_box_s = precomputed_decisions[-1]["size"]

                precomputed_decisions.append({
                    "target_track": target_track,
                    "size": target_box_s,
                    "x_offset": target_center_x,
                    "y_offset": target_center_y,
                    "decision": decision,
                    "frame_idx": fidx,
                    "scene": i
                })

                if writer: writer.writerow((target_track, target_center_x, target_center_y, target_box_s, i, decision, fidx, focus_state))

                last_speaker = {"track": target_track, "dec": decision}
            except _FrameUnreadable:
                # A frame that fails to decode when a focus score is needed gets no decision,
                # as before. Frames that never need decoding are not checked for this.
                continue

    if vOut_debug is not None: vOut_debug.release()
    return precomputed_decisions


def decisions_inference(frame_h, frame_w, flist, tracks, scores, scene, args, writers=None):
    """
    Scene-aware smart reframing with:
      - Scene cut jumps.
      - Freezing replacement.
      - Short-crop replacement.
      - Smooth panning within scene.
    """
    writer = None
    if writers:
        writer = writers.get("decisions_log", {}).get("writer")
    min_orientation_score = getattr(args, 'minFaceOrientationScore', 0.25)
    
    n_frames = len(flist)

    faces_per_frame = [[] for _ in range(n_frames)]
    for tidx, track in enumerate(tracks):
        score = scores[tidx]
        for fidx, frame in enumerate(track['track']['frame'].tolist()):
            s = np.mean(score[max(fidx-2,0): min(fidx+3,len(score))])
            orientation_score = face_orientation_score(track['track']['kps'][fidx])
            if orientation_score < min_orientation_score:
                if writer:
                    writer.writerow(("Rejected turned face", tidx, frame, f"{orientation_score:.3f}"))
                continue

            faces_per_frame[frame].append({
                'track': tidx,
                'score': float(s),
                'kps': track['track']['kps'][fidx],
                'bbox': track['track']['bbox'][fidx],
                'x': track['proc_track']['x'][fidx],
                'y': track['proc_track']['y'][fidx],
                's': track['proc_track']['s'][fidx],
                'orientation_score': orientation_score,
            })

    scene_frames = []
    for i, s in enumerate(scene):
        start = s[0].get_frames()
        end   = s[1].get_frames()
        scene_frames.append((start, end))

    precomputed_decisions = None

    if args.blurCheck:
        precomputed_decisions = compute_decisions_CPBD(args, scene_frames, n_frames, flist, faces_per_frame, frame_w, frame_h, writer)
    else:
        precomputed_decisions = compute_decisions(scene_frames, n_frames, flist, faces_per_frame, frame_w, frame_h, writer)
    
    return faces_per_frame, precomputed_decisions

def auto_reframer_infrence(precomputed_decisions, ratio, cfg, args, faces_per_frame, target_w, frame_w, frame_h, flist, ffmpeg, writers=None, premiere_target_w=None, premiere_scale=100):
    if premiere_target_w is None:
        premiere_target_w = target_w


    def fit_visible_faces_in_crop(precomputed_decisions, faces_per_frame, writers=None):
        writer = None
        if writers:
            writer = writers.get(f"scene_faces_{ratio}", {}).get("writer")

        if writer: writer.writerow(("decision", "target_track", "x_offset", "y_offset", "frame_idx"))

        faces_area = (target_w * cfg.sceneFaceMaxDistance)
        outside_faces_area = (target_w * cfg.sceneFaceOutsideMaxDistance)

        if writer: writer.writerow((f"faces_area: {faces_area}", f"outside_faces_area: {outside_faces_area}"))

        scene_speaking_tracks = {}
        for dec in precomputed_decisions:
            fidx = dec.get("frame_idx")
            if fidx is None or fidx >= len(faces_per_frame):
                continue
            scene_idx = dec.get("scene")
            scene_tracks = scene_speaking_tracks.setdefault(scene_idx, set())
            for face in faces_per_frame[fidx]:
                if face.get("score", 0) > 0:
                    scene_tracks.add(int(face["track"]))

        def face_center(face):
            return float(face["x"])

        def face_left(face):
            return float(face["x"] - face["s"])

        def face_right(face):
            return float(face["x"] + face["s"])

        def faces_span(faces, center=False):
            if center:
                left = min(face_center(face) for face in faces)
                right = max(face_center(face) for face in faces)
            else:
                left = min(face_left(face) for face in faces)
                right = max(face_right(face) for face in faces)
            return left, right, right - left

        def track_parts(track):
            if track is None:
                return []

            parts = []
            for x in str(track).split("-"):
                x = x.strip()
                if not x:
                    continue
                try:
                    parts.append(int(x))
                except ValueError:
                    pass

            return parts

        def make_track_group(faces):
            parts = sorted({int(face["track"]) for face in faces}, reverse=True)
            if len(parts) == 1:
                return parts[0]
            return "-".join(str(part) for part in parts)

        def virtual_face_from_decision(dec):
            return {
                "track": track_parts(dec.get("target_track"))[0],
                "x": dec["x_offset"],
                "y": dec["y_offset"],
                "s": dec["size"],
                "virtual": True,
            }

        def face_fits_crop(face, crop_center_x, area):
            crop_left = crop_center_x - (area / 2)
            crop_right = crop_center_x + (area / 2)
            return face_left(face) >= crop_left and face_right(face) <= crop_right

        def most_faces_near_dominant(frame_faces, dominant_track, area, speaking_area, scene_speaking_tracks, scene):
            dominant_faces = [f for f in frame_faces if int(f["track"]) == int(dominant_track)]
            if not dominant_faces:
                if writer: writer.writerow(("---------None, no dominant face", fidx))
                return None

            ordered_faces = sorted(frame_faces, key=lambda f: f["x"])
            dominant_index = ordered_faces.index(dominant_faces[0])
            best_group = [dominant_faces[0]]
            best_distance = 0
            best_span = float("inf")

            for left_idx in range(dominant_index, -1, -1):
                for right_idx in range(dominant_index, len(ordered_faces)):
                    group = ordered_faces[left_idx:right_idx + 1]
                    left, right, span = faces_span(group)
                    if span > area:
                        if writer: writer.writerow(("-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x- Rejected", f"group: {group}", f"span: {span}", fidx))
                        continue

                    center = (left + right) / 2
                    distance = abs(center - dominant_faces[0]["x"])

                    if writer: writer.writerow(("-----------------------------------------", f"group: {group}", f"center: {center}", f"distance: {distance}", f"span: {span}", fidx))
                    if (
                        len(group) > len(best_group)
                        or (len(group) == len(best_group) and distance < best_distance)
                        or (len(group) == len(best_group) and distance == best_distance and span < best_span)
                    ):
                        if writer: writer.writerow(("<<<----------------------------------->>> New candidate", f"group: {group}", fidx))
                        best_group = group
                        best_distance = distance
                        best_span = span

            none_speakers_group = [
                f for f in best_group if (
                    int(f["track"]) != int(dominant_track)
                )
            ]
            none_speakers_tracks = {int(face["track"]) for face in none_speakers_group}
            scene_speakers = scene_speaking_tracks.get(scene, set())
            ordered_speakers = [
                f for f in ordered_faces
                if int(f["track"]) == int(dominant_track)
                or (
                    int(f["track"]) in scene_speakers
                    and int(f["track"]) not in none_speakers_tracks
                )
            ]

            dominant_index = ordered_speakers.index(dominant_faces[0])
            best_group = [dominant_faces[0]]
            best_distance = 0
            best_span = float("inf")
            for left_idx in range(dominant_index, -1, -1):
                for right_idx in range(dominant_index, len(ordered_speakers)):
                    group = ordered_speakers[left_idx:right_idx + 1]
                    left, right, span = faces_span(group, center=True)
                    if span > speaking_area:
                        if writer: writer.writerow(("-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x- Rejected", f"group: {group}", f"span: {span}", fidx))
                        continue

                    center = (left + right) / 2
                    distance = abs(center - dominant_faces[0]["x"])

                    if writer: writer.writerow(("-----------------------------------------", f"group: {group}", f"center: {center}", f"distance: {distance}", f"span: {span}", fidx))
                    if (
                        len(group) > len(best_group)
                        or (len(group) == len(best_group) and distance < best_distance)
                        or (len(group) == len(best_group) and distance == best_distance and span < best_span)
                    ):
                        if writer: writer.writerow(("<<<----------------------------------->>> New candidate", f"group: {group}", fidx))
                        best_group = group
                        best_distance = distance
                        best_span = span

            best_group = best_group + none_speakers_group
            final_left, final_right, _ = faces_span(best_group)
            inside_faces = [
                f for f in ordered_faces
                if face_left(f) >= final_left and face_right(f) <= final_right
            ]
            best_group = sorted(inside_faces, key=lambda f: f["x"])

            if len(best_group) < 2:
                if writer: writer.writerow(("xxxxxxxxx None, best group < 2", f"ordered_faces: {ordered_faces}", f"dominant_index: {dominant_index}", f"best_group: {best_group}", f"best_distance: {best_distance}", f"best_span: {best_span}", fidx))
                return None
            
            if writer: writer.writerow(("--------- Near Dominant", f"ordered_faces: {ordered_faces}", f"dominant_index: {dominant_index}", f"best_group: {best_group}", f"best_distance: {best_distance}", f"best_span: {best_span}", fidx))

            return best_group

        def apply_group(dec, faces, decision):
            left, right, _ = faces_span(faces)
            dec["target_track"] = make_track_group(faces)
            dec["x_offset"] = int(round((left + right) / 2))
            dec["y_offset"] = int(round(sum(face["y"] for face in faces) / len(faces)))
            dec["size"] = int(round(max(face["s"] for face in faces)))
            if decision:
                dec["decision"] = decision
            if writer: writer.writerow((decision, dec["target_track"], dec["x_offset"], dec["y_offset"], dec["frame_idx"]))

        for idx, dec in enumerate(precomputed_decisions):
            fidx = dec.get("frame_idx", idx)
            if fidx >= len(faces_per_frame):
                if writer: writer.writerow(("Skipped: fidx >= len(faces_per_frame)", "None", "None", "None", fidx))
                continue

            frame_faces = faces_per_frame[fidx]
            if not frame_faces:
                if writer: writer.writerow(("Skipped: no faces in frame", "None", "None", "None", fidx))
                continue

            current_tracks = track_parts(dec.get("target_track"))
            if not current_tracks:
                if writer: writer.writerow(("Skipped: no selected track", "None", "None", "None", fidx))
                continue

            dominant_track = current_tracks[0]
            dominant_visible = [f for f in frame_faces if int(f["track"]) == int(dominant_track)]
            fit_faces = frame_faces

            if dec["decision"] == "Freezing" and not dominant_visible:
                fit_faces = frame_faces + [virtual_face_from_decision(dec)]

            _, _, all_faces_span = faces_span(fit_faces)
            if all_faces_span <= faces_area:
                decision = None
                if len(fit_faces) > 1: decision = "All faces"
                apply_group(dec, fit_faces, decision)
                continue

            previous_decision = precomputed_decisions[idx - 1] if idx > 0 and precomputed_decisions[idx - 1]["scene"] == dec["scene"] else None
            previous_tracks = track_parts(previous_decision["target_track"]) if previous_decision else []
            previous_visible_faces = [f for f in fit_faces if int(f["track"]) in previous_tracks]

            if (
                previous_decision
                and len(previous_tracks) > 1
                and dominant_track in previous_tracks
                and len(previous_visible_faces) > 1
                and face_fits_crop(dominant_visible[0] if dominant_visible else virtual_face_from_decision(dec), previous_decision["x_offset"], outside_faces_area)
            ):
                apply_group(dec, previous_visible_faces, previous_decision["decision"])
                continue

            nearby_faces = most_faces_near_dominant(fit_faces, dominant_track, faces_area, outside_faces_area, scene_speaking_tracks, int(dec.get("scene", 0)))
            if nearby_faces:
                apply_group(dec, nearby_faces, "Most faces")
                continue

            if writer: writer.writerow(("Skipped: none of the conditions where met", "None", "None", "None", fidx))
        return
    

    def lookahead(precomputed_decisions, faces_per_frame):

        frames_to_skip = 0

        for idx, dec in enumerate(precomputed_decisions):
            if (idx < frames_to_skip):
                continue

            if (dec["decision"] in ["Biggest face", "Fallback: Biggest face", "Biggest Accepted face"]):
                recompute_frames = []
                counter = idx
                current_scene = dec["scene"]

                while (counter < len(precomputed_decisions) and precomputed_decisions[counter]["decision"] not in ["Speaker"] and precomputed_decisions[counter]["scene"] == current_scene):
                    recompute_frames.append(counter)
                    counter += 1


                if (counter >= len(precomputed_decisions) or precomputed_decisions[counter]["scene"] != current_scene):
                    frames_to_skip = 0
                    continue
                
                frames_to_skip = counter
                
                new_freeze_offset = precomputed_decisions[counter]["x_offset"]
                new_track = precomputed_decisions[counter]["target_track"]
                new_y = precomputed_decisions[counter]["y_offset"]
            
                for i in recompute_frames:
                    if new_track is not None:
                        f_idx = precomputed_decisions[i]["frame_idx"]
                        frame_faces = None
                        visible = None

                        if (f_idx < len(faces_per_frame)):
                            frame_faces = faces_per_frame[precomputed_decisions[i]["frame_idx"]]

                        if (frame_faces is not None):   
                            visible = [f for f in frame_faces if f['track'] == new_track]

                        if visible is not None and len(visible) > 0:
                            new_offset = int(visible[0]['x'])
                            new_offset_y = int(visible[0]['y'])
                            precomputed_decisions[i]["x_offset"] = new_offset
                            precomputed_decisions[i]["y_offset"] = new_offset_y
                            precomputed_decisions[i]["decision"] = "Lookahead"
                            precomputed_decisions[i]["target_track"] = new_track
                            new_freeze_offset = new_offset
                            new_y = new_offset_y
                        else:
                            precomputed_decisions[i]["x_offset"] = new_freeze_offset
                            precomputed_decisions[i]["y_offset"] = new_y
                            precomputed_decisions[i]["decision"] = "Freezing"
                            precomputed_decisions[i]["target_track"] = new_track
                    else:
                        precomputed_decisions[i]["x_offset"] = new_freeze_offset
                        precomputed_decisions[i]["y_offset"] = new_y
                        precomputed_decisions[i]["decision"] = "Freezing"
 
        return

    def replace_freezing(precomputed_decisions):

        frames_to_skip = 0

        for idx, dec in enumerate(precomputed_decisions):
            if (idx < frames_to_skip):
                continue

            if (dec["decision"] == "Freezing"):
                recompute_frames = []
                counter = idx
                current_scene = dec["scene"]

                while (counter < len(precomputed_decisions) and precomputed_decisions[counter]["decision"] in ["Freezing"] and precomputed_decisions[counter]["scene"] == current_scene):
                    recompute_frames.append(counter)
                    counter += 1


                if (counter >= len(precomputed_decisions) or precomputed_decisions[counter]["scene"] != current_scene or len(recompute_frames) < 1):
                    frames_to_skip = 0
                    continue
                
                new_freeze_offset = precomputed_decisions[counter]["x_offset"]
                new_freeze_offset_y = precomputed_decisions[counter]["y_offset"]
                new_track = precomputed_decisions[counter]["target_track"]

                for i in recompute_frames:
                    precomputed_decisions[i]["x_offset"] = new_freeze_offset
                    precomputed_decisions[i]["y_offset"] = new_freeze_offset_y
                    precomputed_decisions[i]["decision"] = "Recomputed"
                    precomputed_decisions[i]["target_track"] = new_track


                frames_to_skip = counter
        return
    
    def frame_movement_band(precomputed_decisions, rate=0.25, writers=None):
        writer = None
        if writers:
            writer = writers.get(f"dead_zone_{ratio}", {}).get("writer")

        new_list = []
        last_scene = precomputed_decisions[0]['scene']
        last_target = str(precomputed_decisions[0]['target_track']).split("-")
        last_dec = precomputed_decisions[0]
        last_appended_dec = precomputed_decisions[0]
        new_list.append(last_dec)
        
        if writer: writer.writerow(("Printed as rows like 'print' function", ""))
        for idx, dec in enumerate(precomputed_decisions):
            if (idx < 1):
                continue

            if writer: writer.writerow((f"Starting with idx: {idx}, dec: {dec}", ""))

            current_x = dec['x_offset']
            current_scene = dec['scene']
            current_target = str(dec['target_track']).split("-")
            dec_to_append = dec

            if writer:
                writer.writerow((f"Last scene is: {last_scene}, current scene is: {current_scene}", ""))
                writer.writerow((f"Current target is: {current_target}, last target is: {last_target}", ""))
                writer.writerow((f"Condition true, last decision offset: {dec_to_append["x_offset"]}", ""))
                writer.writerow((f"Original offset: {current_x}", ""))

            if (last_scene == current_scene and (current_target[0] in last_target or (len(current_target) > 1 and current_target[1] in last_target))):
                dec_to_append["x_offset"] = last_appended_dec["x_offset"]
                if writer: writer.writerow((f"Condition true, last decision offset: {dec_to_append["x_offset"]}", ""))
                error = current_x - dec_to_append["x_offset"]
                dx = abs(error)
                deadzone_x = target_w * (rate * 0.2 if (len(current_target) > 2) else rate * 0.3 if (len(current_target) > 1) else rate)

                if writer:
                    writer.writerow((f"Distance between real offset: {current_x} and last decision offset: {last_appended_dec['x_offset']} is: {dx}", ""))
                    writer.writerow((f"Error is: {error}", ""))
                    writer.writerow((f"Dead zone is: {deadzone_x}", ""))

                if (dx > deadzone_x):
                    delta = int(error - (deadzone_x if error > 0 else -deadzone_x))
                    dec_to_append['x_offset'] = dec_to_append['x_offset'] + delta

                    if writer:
                        writer.writerow((f"distance > deadzone. offset to add is: {delta}", ""))
                        writer.writerow((f"New offset is: {dec_to_append['x_offset']}", ""))

            new_list.append(dec_to_append)
            
            last_scene = current_scene
            last_target = current_target
            last_dec = dec
            last_appended_dec = dec_to_append

            if writer: writer.writerow(("", ""))
        
        return new_list
    
    def min_cut_duration(precomputed_decisions, dur=2, writers=None):

        writer = None
        if writers:
            writer = writers.get(f"min_cut_{ratio}", {}).get("writer")
        
        fps = args.fps
        min_frames = math.ceil(dur * fps)
        if writer: writer.writerow(("Printed as rows like 'print' function", ""))

        idx = 0
        while (idx < len(precomputed_decisions)):
            dec = precomputed_decisions[idx]

            if (dec["target_track"] == None):
                idx += 1
                continue

            if writer: writer.writerow((f"Starting with idx: {idx}, dec: {dec}", ""))

            recompute_frames = []
            current_track = dec["target_track"]
            current_scene = dec["scene"]
            back_idx = idx - 1

            counter = idx

            while (counter < len(precomputed_decisions) and precomputed_decisions[counter]["target_track"] == current_track and precomputed_decisions[counter]["scene"] == current_scene):
                recompute_frames.append(counter)
                counter += 1

            if writer: writer.writerow((f"Frames to recompute: {len(recompute_frames)}, counter at: {counter} and max count is: {len(precomputed_decisions)}", ""))
            
            before = idx > 0 and precomputed_decisions[back_idx]["scene"] == current_scene
            end = counter == len(precomputed_decisions)

            if writer:
                writer.writerow((f"Duration is: {counter - idx} which is: {(counter - idx) / fps} compared to: {min_frames}", ""))

                if end:
                    previous_scene = precomputed_decisions[back_idx]["scene"] if idx > 0 else None
                    writer.writerow((f"Counter at end, and the scene before the starting idx is: {previous_scene}", ""))
                else:
                    previous_scene = precomputed_decisions[back_idx]["scene"] if idx > 0 else None
                    writer.writerow((f"Counter scene is: {precomputed_decisions[counter]['scene']}, and the scene before the starting idx is: {previous_scene}", ""))

            if counter - idx >= min_frames:
                idx = counter
                if writer: writer.writerow(("", ""))
                continue

            if end:
                if not before:
                    if writer: writer.writerow(("", ""))
                    break
            else:
                if (
                    precomputed_decisions[counter]["scene"] != current_scene
                    and not before
                ):
                    idx = counter
                    if writer:
                        writer.writerow(("", ""))
                    continue
            
            new_freeze_offset = None
            new_y = None
            new_track = None

            if (before):
                if writer: writer.writerow((f"Chose the idx before", ""))
                new_freeze_offset = precomputed_decisions[back_idx]["x_offset"]
                new_y = precomputed_decisions[back_idx]["y_offset"]
                new_track = precomputed_decisions[back_idx]["target_track"]
            else:
                new_freeze_offset = precomputed_decisions[counter]["x_offset"]
                new_y = precomputed_decisions[counter]["y_offset"]
                new_track = precomputed_decisions[counter]["target_track"]
            
            if writer: writer.writerow((f"New track: {new_track}", ""))

            for i in recompute_frames:
                if new_track is not None:
                    f_idx = precomputed_decisions[i]["frame_idx"]
                    frame_faces = None
                    visible = None

                    if (f_idx < len(faces_per_frame)):
                        frame_faces = faces_per_frame[precomputed_decisions[i]["frame_idx"]]

                    if (frame_faces is not None):   
                        visible = [f for f in frame_faces if f['track'] == new_track]

                    if visible is not None and len(visible) > 0:
                        new_offset = int(visible[0]['x'])
                        new_offset_y = int(visible[0]['y'])
                        precomputed_decisions[i]["x_offset"] = new_offset
                        precomputed_decisions[i]["y_offset"] = new_offset_y
                        precomputed_decisions[i]["decision"] = "Short duration"
                        precomputed_decisions[i]["target_track"] = new_track
                        new_freeze_offset = new_offset
                        new_y = new_offset_y
                    else:
                        precomputed_decisions[i]["x_offset"] = new_freeze_offset
                        precomputed_decisions[i]["y_offset"] = new_y
                        precomputed_decisions[i]["decision"] = "Short duration"
                        precomputed_decisions[i]["target_track"] = new_track
                else:
                    precomputed_decisions[i]["x_offset"] = new_freeze_offset
                    precomputed_decisions[i]["y_offset"] = new_y
                    precomputed_decisions[i]["decision"] = "Short duration"
                    precomputed_decisions[i]["target_track"] = new_track

            if before:
                idx = back_idx

                while (
                    idx > 0
                    and precomputed_decisions[idx - 1]["scene"] == current_scene
                    and precomputed_decisions[idx - 1]["target_track"] == new_track
                ):
                    idx -= 1

            if writer: writer.writerow(("", ""))

        return
    
    def smoothing(precomputed_decisions, alpha=0.4):

        new_list = copy.deepcopy(precomputed_decisions)
        
        frames_to_skip = 0

        def smoothen_track(list, index):
            ref_tracks = str(list[index - 1]["target_track"]).split("-")
            index_tracks = str(list[index]["target_track"]).split("-")

            return index_tracks[0] in ref_tracks or (len(index_tracks) > 1 and index_tracks[1] in ref_tracks)

        for idx, _ in enumerate(new_list):
            if (idx < frames_to_skip or idx == 0):
                continue

            recompute_frames = []
            counter = idx

            while (counter < len(new_list) and smoothen_track(new_list, counter)):
                recompute_frames.append(counter)
                counter += 1

            if (counter >= len(new_list)):
                break

            for i in recompute_frames:
                if (smoothen_track(new_list, i - 1)):

                    prev_smoothed = float(new_list[i - 1]["x_offset"])
                    raw = float(new_list[i]["x_offset"])

                    smoothed = alpha * raw + (1 - alpha) * prev_smoothed

                    smoothed = int(round(smoothed))

                    new_list[i]["x_offset"] = smoothed

                    prev_smoothed = smoothed
 
        return new_list

    dur = cfg.minShotDurationSec
    rate = cfg.panDeadzoneWidth
    lookahead(precomputed_decisions, faces_per_frame)
    if args.sceneFaces:
        fit_visible_faces_in_crop(precomputed_decisions, faces_per_frame, writers=writers)
    replace_freezing(precomputed_decisions)
    min_cut_duration(precomputed_decisions, dur=dur, writers=writers)
    precomputed_decisions = frame_movement_band(precomputed_decisions, rate=rate, writers=writers)

    target_w += target_w & 1
    vOut = None
    out_path = None
    if args.debug: 
        out_path = os.path.join(args.debugPath, 'scene_crop.mp4')
        vOut = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (frame_w, frame_h))
    
    values = []
    k = 0

    visualization_dec = smoothing(precomputed_decisions, alpha=(cfg.panResponse))

    description = f"XML{" and debug" if args.debug else ""} writing"
    for i, dec in tqdm.tqdm(enumerate(visualization_dec), total = len(visualization_dec), desc=description):
        crop_x_center_premiere = precomputed_decisions[i]["x_offset"]
        premiere_horiz = pixel_to_premiere_horiz(crop_x_center_premiere, frame_w, frame_h)
        if (dec["frame_idx"] == i + k):
            values.append({ "time": dec["frame_idx"], "value": premiere_horiz })
        else:
            while (i + k != dec["frame_idx"]):
                values.append({ "time": (i + k), "value": premiere_horiz })
                k += 1
            values.append({ "time": dec["frame_idx"], "value": premiere_horiz })
        
        if args.debug:
            frame = cv2.imread(flist[dec["frame_idx"]])
            if frame is None:
                continue

            crop_x_center = dec['x_offset']

            x_crop_start = max(0, min(crop_x_center - target_w // 2, frame_w - target_w))
            if x_crop_start % 2 != 0:
                if x_crop_start + target_w + 1 < frame_w:
                    x_crop_start += 1
                else:
                    x_crop_start -= 1
            
            x_crop_end = x_crop_start + target_w
            
            label = dec['decision']
            # === PRIMARY ===
            if label == "Speaker":
                color = (0, 200, 0)

            elif label == "Last speaker":
                color = (255, 255, 0)

            elif label == "Biggest Accepted face":
                color = (0, 140, 255)

            # === ACCEPTABLE ===

            elif label == "Short duration":
                color = (0, 255, 255)

            elif label == "Biggest face":
                color = (0, 0, 200)

            # === MULTI-FACE === 
            elif label == "All faces":
                color = (255, 200, 0)

            elif label == "Most faces":
                color = (255, 100, 0)

            # === FALLBACKS ===
            elif label == "Fallback: Biggest face":
                color = (0, 90, 255)

            elif label == "Recomputed":
                color = (255, 100, 0)

            elif label == "Freezing":
                color = (130, 130, 130)

            # === LOOKAHEAD ===
            elif label == "Lookahead":
                color = (180, 0, 180)

            # === UNKNOWN ===
            else:
                color = (255, 255, 255)


            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x_crop_start, 0), (x_crop_end, frame_h), (0, 255, 255), 6)

            def find_pair(faces, target):
                pair = []

                for t in target:
                    t = int(t)
                    found = [f for f in faces if f['track'] == t]
                    if (len(found) > 0):
                        pair.append(found[0])

                return pair

            def draw_landmarks(face, dot_color):
                kps = np.asarray(face.get('kps', []), dtype=np.float32)
                if kps.shape != (5, 2):
                    return
                for x, y in kps:
                    cv2.circle(frame, (int(x), int(y)), 4, dot_color, -1)

            frame_faces = faces_per_frame[i]
            choosen_faces = [f for f in frame_faces if f['track'] == dec['target_track']]

            pan_dead_zone_rate = cfg.panDeadzoneWidth
            if not isinstance(dec['target_track'], int) and dec['target_track'] is not None:
                choosen_faces = find_pair(frame_faces, str(dec['target_track']).split("-"))

            deadzone_x = int(target_w * (pan_dead_zone_rate * 0.2 if (len(choosen_faces) > 2) else pan_dead_zone_rate * 0.3 if (len(choosen_faces) > 1) else pan_dead_zone_rate))

            dead_zone_start = crop_x_center - deadzone_x
            dead_zone_end = crop_x_center + deadzone_x
            cv2.rectangle(frame, (dead_zone_start, 0), (dead_zone_end, frame_h), (180, 0, 255), 2)
            
            other_faces = [f for f in frame_faces if f not in choosen_faces]

            for face in other_faces:
                x = int(face['x'])
                y = int(face['y'])
                face_x1 = int(face['x'] - face['s'])
                face_x2 = int(face['x'] + face['s'])
                face_y1 = int(face['y'] - face['s'])
                face_y2 = int(face['y'] + face['s'])
                cv2.putText(frame, f"{face['track']} - {"Active" if face['score'] > 0 else "Idle"} - Size: {min(face_x2 - face_x1, face_y2 - face_y1)}", (face_x1 + 2, face_y1 - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 200, 255), 2)
                cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), (160, 200, 255), 4)
                cv2.circle(frame, (x, y), 5, (160, 200, 255), -1)
                draw_landmarks(face, (255, 255, 255))


            cv2.putText(frame, f"{dec["frame_idx"]}", (0, 0 + int(baseline * 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Scene: {dec['scene']}", (0, 0 + int(baseline * 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Decision: {label}", (0, 0 + int(baseline * 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"X-Offset: {(x_crop_start + x_crop_end) // 2}", (0, 0 + int(baseline * 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            text = "Tracking:"
            scene_faces_enabled = bool(args.sceneFaces)
            has_face_group = False
            max_distance = 0
            
            if scene_faces_enabled:
                target_track = str(dec.get("target_track", ""))
                has_face_group = "-" in target_track
                max_distance = target_w * cfg.sceneFaceMaxDistance
                if has_face_group:
                    scene_faces_zone_start = int(crop_x_center - (max_distance // 2))
                    scene_faces_zone_end = int(crop_x_center + (max_distance // 2))
                    cv2.rectangle(frame, (scene_faces_zone_start, 0), (scene_faces_zone_end, frame_h), (255, 200, 0), 2)


            size = 0
            for face in choosen_faces:
                x = int(face['x'])
                y = int(face['y'])
                face_x1 = int(face['x'] - face['s'])
                face_x2 = int(face['x'] + face['s'])
                face_y1 = int(face['y'] - face['s'])
                face_y2 = int(face['y'] + face['s'])
                size = min(face_x2 - face_x1, face_y2 - face_y1)
                cv2.putText(frame, f"{face['track']} - {"Active" if face['score'] > 0 else "Idle"} - Size: {min(face_x2 - face_x1, face_y2 - face_y1)}", (face_x1 + 2, face_y1 - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), color, 4)
                cv2.circle(frame, (x, y), 5, color, -1)
                draw_landmarks(face, (255, 255, 255))
                text += f" {face['track']}"
                if scene_faces_enabled and not has_face_group:
                    scene_faces_zone_start = int(face_x2 - max_distance)
                    scene_faces_zone_end = int(face_x1 + max_distance)
                    cv2.rectangle(frame, (scene_faces_zone_start, 0), (scene_faces_zone_end, frame_h), (255, 120, 120), 2)
            
            cv2.putText(frame, f"Size: {size if len(choosen_faces) == 1 else "NaN"}", (0, 0 + int(baseline * 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            text += f" ({dec['target_track']})"
            cv2.putText(frame, text, (0, 0 + int(baseline * 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            try:
                if vOut: vOut.write(frame)
            except Exception as e:
                sys.stderr.write(f"[WARN] Failed to write frame {dec['frame_idx']} (shape={getattr(frame, 'shape', None)}, dtype={getattr(frame, 'dtype', None)}): {e}\n")
                continue

    if vOut: vOut.release()
    values = compute_premiere_scenes(precomputed_decisions, frame_w, premiere_target_w, scale=premiere_scale)
    error_pixel = cfg.premiereMaxPixelError
    ema = cfg.premiereEmaAlpha
    values = compute_premiere_offsets_error_bounded(
        values,
        precomputed_decisions,
        frame_w,
        premiere_target_w,
        scale=premiere_scale,
        max_err_px=error_pixel,
        use_ema=True,
        ema_alpha=ema,
    )

    if args.debug:
        debug_name = f"{args.inputVideo}_{ratio}_debug.mp4"
        audio_file = os.path.join(args.pyaviPath, 'audio.wav')
        final_out = os.path.join(args.debugPath, debug_name)

        command = [
            ffmpeg,
            "-y",
            "-i", out_path,
            "-i", audio_file,
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            final_out,
            "-loglevel", "error",
        ]
        run_ffmpeg_command(command, f"muxing debug output for {ratio}")

        os.remove(out_path)
        sys.stderr.write(f"Scene-aware cropped video saved to DEBUG file\n")

    return values
