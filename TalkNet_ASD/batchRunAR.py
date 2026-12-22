from datetime import datetime
import os
import sys
import time
import subprocess
import argparse

from TalkNet_ASD.utils.ratios import ratio_argument

INPUT_DIR = "inputs"
OUTPUT_DIR = "outputs"
BATCH_COOLDOWN_SECONDS = 30
MAX_FAILURE_LOG_LINES = 40
_cancel_requested = False
_active_process = None
_runtime_helpers = None


def _load_runtime_helpers():
    global _runtime_helpers
    if _runtime_helpers is None:
        from TalkNet_ASD.utils.helpers import build_debug_log_path, install_signal_handlers, tee_output_to_log, terminate_process_tree

        _runtime_helpers = {
            "build_debug_log_path": build_debug_log_path,
            "install_signal_handlers": install_signal_handlers,
            "tee_output_to_log": tee_output_to_log,
            "terminate_process_tree": terminate_process_tree,
        }
    return _runtime_helpers


def _terminate_process_tree(process):
    _load_runtime_helpers()["terminate_process_tree"](process)


def _request_cancel(signum=None, frame=None):
    global _cancel_requested
    _cancel_requested = True
    _terminate_process_tree(_active_process)


def _summarize_failure(log_lines, returncode):
    if not log_lines:
        return f"Worker exited with code {returncode} and produced no output."

    traceback_start = None
    for idx, line in enumerate(log_lines):
        if line.startswith("Traceback (most recent call last):"):
            traceback_start = idx

    if traceback_start is not None:
        return "\n".join(log_lines[traceback_start:])

    error_lines = [
        line for line in log_lines
        if any(token in line for token in ("RuntimeError", "Error", "Exception", "CalledProcessError"))
    ]
    if error_lines:
        return "\n".join(error_lines[-5:])

    return "\n".join(log_lines[-5:])


def _build_model_command(video_arg, batch_id, args):
    """Build the talkNetAR.py command for a single video."""
    cmd = [sys.executable, "-m", "TalkNet_ASD.talkNetAR", "--inputVideo", video_arg, "--batchId", batch_id]
    
    if args.inputDir:
        cmd.extend(["--inputDir", args.inputDir])
    if args.outputDir:
        cmd.extend(["--outputDir", args.outputDir])
    if args.talknetModelPath:
        cmd.extend(["--talknetModelPath", args.talknetModelPath])
    if args.ffmpegPath:
        cmd.extend(["--ffmpegPath", args.ffmpegPath])
    if args.ratio:
        cmd.extend(["--ratio", args.ratio])
    if args.fps is not None:
        cmd.extend(["--fps", str(args.fps)])
    if args.startSec is not None:
        cmd.extend(["--startSec", str(args.startSec)])
    if args.durationSec is not None:
        cmd.extend(["--durationSec", str(args.durationSec)])
    if args.minShotDurationSec is not None:
        cmd.extend(["--minShotDurationSec", str(args.minShotDurationSec)])
    if args.panDeadzoneWidth is not None:
        cmd.extend(["--panDeadzoneWidth", str(args.panDeadzoneWidth)])
    if args.panResponse is not None:
        cmd.extend(["--panResponse", str(args.panResponse)])
    if args.faceDetDownscale is not None:
        cmd.extend(["--faceDetDownscale", str(args.faceDetDownscale)])
    if args.minFaceSizePx is not None:
        cmd.extend(["--minFaceSizePx", str(args.minFaceSizePx)])
    if args.faceCropScale is not None:
        cmd.extend(["--faceCropScale", str(args.faceCropScale)])
    if args.minTrackFrames is not None:
        cmd.extend(["--minTrackFrames", str(args.minTrackFrames)])
    if args.maxMissedDetSec is not None:
        cmd.extend(["--maxMissedDetSec", str(args.maxMissedDetSec)])
    if args.minAvgFaceSizeRatio is not None:
        cmd.extend(["--minAvgFaceSizeRatio", str(args.minAvgFaceSizeRatio)])
    if args.faceEmbeddingSimThreshold is not None:
        cmd.extend(["--faceEmbeddingSimThreshold", str(args.faceEmbeddingSimThreshold)])
    if args.premiereMaxPixelError is not None:
        cmd.extend(["--premiereMaxPixelError", str(args.premiereMaxPixelError)])
    if args.premiereEmaAlpha is not None:
        cmd.extend(["--premiereEmaAlpha", str(args.premiereEmaAlpha)])
    if args.premiereMaxPixelError1x1 is not None:
        cmd.extend(["--premiereMaxPixelError1x1", str(args.premiereMaxPixelError1x1)])
    if args.premiereEmaAlpha1x1 is not None:
        cmd.extend(["--premiereEmaAlpha1x1", str(args.premiereEmaAlpha1x1)])
    if args.panResponse1x1 is not None:
        cmd.extend(["--panResponse1x1", str(args.panResponse1x1)])
    if args.panDeadzoneWidth1x1 is not None:
        cmd.extend(["--panDeadzoneWidth1x1", str(args.panDeadzoneWidth1x1)])
    if args.minShotDurationSec1x1 is not None:
        cmd.extend(["--minShotDurationSec1x1", str(args.minShotDurationSec1x1)])
    if args.numWorkers:
        cmd.extend(["--numWorkers", str(args.numWorkers)])
    if args.resourceMode:
        cmd.extend(["--resourceMode", args.resourceMode])
    if args.minFreeRamGb is not None:
        cmd.extend(["--minFreeRamGb", str(args.minFreeRamGb)])
    if args.useGpuFaceDetection:
        cmd.append("--useGpuFaceDetection")
    else:
        cmd.append("--no-useGpuFaceDetection")
    if args.torchGpuMemoryFraction is not None:
        cmd.extend(["--torchGpuMemoryFraction", str(args.torchGpuMemoryFraction)])
    if args.blurCheck:
        cmd.append("--blurCheck")
    if args.debug:
        cmd.append("--debug")
    if args.sceneFaces is not None:
        cmd.append("--sceneFaces" if args.sceneFaces else "--no-sceneFaces")
    if args.sceneFaceMaxDistance is not None:
        cmd.extend(["--sceneFaceMaxDistance", str(args.sceneFaceMaxDistance)])
    if args.sceneFaceOutsideMaxDistance is not None:
        cmd.extend(["--sceneFaceOutsideMaxDistance", str(args.sceneFaceOutsideMaxDistance)])
    if args.sceneFaceMaxDistance1x1 is not None:
        cmd.extend(["--sceneFaceMaxDistance1x1", str(args.sceneFaceMaxDistance1x1)])
    if args.sceneFaceOutsideMaxDistance1x1 is not None:
        cmd.extend(["--sceneFaceOutsideMaxDistance1x1", str(args.sceneFaceOutsideMaxDistance1x1)])
    if args.premiereMaxPixelError4x5 is not None:
        cmd.extend(["--premiereMaxPixelError4x5", str(args.premiereMaxPixelError4x5)])
    if args.premiereEmaAlpha4x5 is not None:
        cmd.extend(["--premiereEmaAlpha4x5", str(args.premiereEmaAlpha4x5)])
    if args.panResponse4x5 is not None:
        cmd.extend(["--panResponse4x5", str(args.panResponse4x5)])
    if args.panDeadzoneWidth4x5 is not None:
        cmd.extend(["--panDeadzoneWidth4x5", str(args.panDeadzoneWidth4x5)])
    if args.minShotDurationSec4x5 is not None:
        cmd.extend(["--minShotDurationSec4x5", str(args.minShotDurationSec4x5)])
    if args.sceneFaceMaxDistance4x5 is not None:
        cmd.extend(["--sceneFaceMaxDistance4x5", str(args.sceneFaceMaxDistance4x5)])
    if args.sceneFaceOutsideMaxDistance4x5 is not None:
        cmd.extend(["--sceneFaceOutsideMaxDistance4x5", str(args.sceneFaceOutsideMaxDistance4x5)])

    return cmd


def run_model_on_file(video_arg, batch_id, args):
    """Run talkNetAR.py on a single video and stream output."""
    global _active_process
    cmd = _build_model_command(video_arg, batch_id, args)
    start = time.time()

    popen_kwargs = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "bufsize": 1,
    }
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        popen_kwargs["startupinfo"] = startupinfo
    else:
        popen_kwargs["start_new_session"] = True

    log_lines = []
    process = subprocess.Popen(cmd, **popen_kwargs)
    _active_process = process
    try:
        for raw_line in process.stdout:
            if _cancel_requested:
                _terminate_process_tree(process)
                break
            line = raw_line.rstrip()
            print(line, flush=True)
            if line:
                log_lines.append(line)
                if len(log_lines) > MAX_FAILURE_LOG_LINES:
                    log_lines.pop(0)
        process.wait()
    finally:
        if process.stdout is not None:
            process.stdout.close()
        _active_process = None

    return process.returncode, log_lines, time.time() - start


def _cooldown_before_next_video():
    deadline = time.time() + BATCH_COOLDOWN_SECONDS
    while time.time() < deadline:
        if _cancel_requested:
            return False
        time.sleep(min(1.0, deadline - time.time()))
    return True


def main():
    global _cancel_requested
    _cancel_requested = False

    parser = argparse.ArgumentParser(
        description="Batch process videos with TalkNet GW"
    )
    
    parser.add_argument(
        "--inputDir",
        type=str,
        default="inputs",
        help="Directory containing input videos (default: inputs)"
    )
    parser.add_argument(
        "--outputDir",
        type=str,
        default="outputs",
        help="Directory for outputs (default: outputs)"
    )

    parser.add_argument(
        '--batchId',
        type=str,
        default=None,
        help='Optional batch identifier to group outputs under one batch folder.'
    )
    
    parser.add_argument(
        "--talknetModelPath",
        type=str,
        default=None,
        help="Path to the pretrained TalkNet model"
    )
    parser.add_argument(
        "--ffmpegPath",
        type=str,
        default=None,
        help="Path to the ffmpeg folder containing ffmpeg and ffprobe executables"
    )
    parser.add_argument(
        "--ratio",
        type=ratio_argument,
        default="both",
        help="Aspect ratio of the output video: 9:16, 1:1 or 4:5. Use a comma-separated list for several, both for 9:16 and 1:1, or all"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Frames per second for processing"
    )
    parser.add_argument(
        "--startSec",
        type=int,
        default=None,
        help="Start time (in seconds) of the segment to process"
    )
    parser.add_argument(
        "--durationSec",
        type=int,
        default=None,
        help="Duration (in seconds) of the segment to process. Use 0 for full video"
    )
    parser.add_argument(
        "--minShotDurationSec",
        type=float,
        default=None,
        help="Minimum allowed shot length (in seconds)"
    )
    parser.add_argument(
        "--panDeadzoneWidth",
        type=float,
        default=None,
        help="Horizontal dead-zone width (relative to clip width)"
    )
    parser.add_argument(
        "--panResponse",
        type=float,
        default=None,
        help="Camera responsiveness (0–1). Lower = smoother, higher = quicker"
    )
    parser.add_argument(
        "--faceDetDownscale",
        type=float,
        default=None,
        help="Downscale factor for face detection"
    )
    parser.add_argument(
        "--minFaceSizePx",
        type=int,
        default=None,
        help="Minimum face size (in pixels)"
    )
    parser.add_argument(
        "--faceCropScale",
        type=float,
        default=None,
        help="Face bounding box expansion when cropping"
    )
    parser.add_argument(
        "--minTrackFrames",
        type=int,
        default=None,
        help="Minimum consecutive frames to keep a face track"
    )
    parser.add_argument(
        "--maxMissedDetSec",
        type=float,
        default=None,
        help="Maximum gap (in seconds) before dropping a face track"
    )
    parser.add_argument(
        "--minAvgFaceSizeRatio",
        type=float,
        default=None,
        help="Minimum face size as a ratio of the average tracked face size"
    )
    parser.add_argument(
        "--faceEmbeddingSimThreshold",
        type=float,
        default=None,
        help="Minimum face embedding similarity used when IOU tracking fails"
    )
    parser.add_argument(
        "--premiereMaxPixelError",
        type=int,
        default=None,
        help="Max pixel deviation for Premiere keyframes"
    )
    parser.add_argument(
        "--premiereEmaAlpha",
        type=float,
        default=None,
        help="EMA alpha for smoothing Premiere keyframes"
    )
    parser.add_argument(
        "--premiereMaxPixelError1x1",
        type=int,
        default=None,
        help="1:1 override for max pixel deviation for Premiere keyframes"
    )
    parser.add_argument(
        "--premiereEmaAlpha1x1",
        type=float,
        default=None,
        help="1:1 override for EMA alpha for smoothing Premiere keyframes"
    )
    parser.add_argument(
        "--panResponse1x1",
        type=float,
        default=None,
        help="1:1 override for camera responsiveness"
    )
    parser.add_argument(
        "--panDeadzoneWidth1x1",
        type=float,
        default=None,
        help="1:1 override for horizontal dead-zone width"
    )
    parser.add_argument(
        "--minShotDurationSec1x1",
        type=float,
        default=None,
        help="1:1 override for minimum allowed shot length"
    )
    parser.add_argument(
        "--numWorkers",
        type=int,
        default=6,
        help="Parallel workers used by the pipeline to extract the video frames"
    )
    parser.add_argument(
        "--resourceMode",
        choices=["balanced", "conservative", "performance"],
        default="balanced",
        help="Resource behavior preset for each single-video worker"
    )
    parser.add_argument(
        "--minFreeRamGb",
        type=float,
        default=2.0,
        help="Minimum free system RAM to keep available before heavy stages continue"
    )
    parser.add_argument(
        "--useGpuFaceDetection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the GPU for InsightFace detection when available"
    )
    parser.add_argument(
        "--torchGpuMemoryFraction",
        type=float,
        default=0.85,
        help="Target fraction of total GPU memory reserved for PyTorch in this process. Use 0 to disable the cap"
    )
    parser.add_argument(
        "--sceneFaces",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Try to fit all faces in the crop, or the most nearby faces when all faces do not fit. Default: on for 1:1 and 4:5, off for 9:16"
    )
    parser.add_argument(
        "--sceneFaceMaxDistance",
        type=float,
        default=None,
        help="Maximum face-group spread to try fitting in the crop, as a crop width ratio"
    )
    parser.add_argument(
        "--sceneFaceOutsideMaxDistance",
        type=float,
        default=None,
        help="Maximum center spread for outside scene faces that spoke in the scene, as a crop width ratio"
    )
    parser.add_argument(
        "--sceneFaceMaxDistance1x1",
        type=float,
        default=None,
        help="Maximum face-group spread to try fitting in the 1:1 crop, as a crop width ratio"
    )
    parser.add_argument(
        "--sceneFaceOutsideMaxDistance1x1",
        type=float,
        default=None,
        help="Maximum center spread for outside 1:1 scene faces that spoke in the scene, as a crop width ratio"
    )
    parser.add_argument(
        "--premiereMaxPixelError4x5",
        type=int,
        default=None,
        help="4:5 override for max pixel deviation for Premiere keyframes"
    )
    parser.add_argument(
        "--premiereEmaAlpha4x5",
        type=float,
        default=None,
        help="4:5 override for EMA alpha for smoothing Premiere keyframes"
    )
    parser.add_argument(
        "--panResponse4x5",
        type=float,
        default=None,
        help="4:5 override for camera responsiveness"
    )
    parser.add_argument(
        "--panDeadzoneWidth4x5",
        type=float,
        default=None,
        help="4:5 override for horizontal dead-zone width"
    )
    parser.add_argument(
        "--minShotDurationSec4x5",
        type=float,
        default=None,
        help="4:5 override for minimum allowed shot length"
    )
    parser.add_argument(
        "--sceneFaceMaxDistance4x5",
        type=float,
        default=None,
        help="Maximum face-group spread to try fitting in the 4:5 crop, as a crop width ratio"
    )
    parser.add_argument(
        "--sceneFaceOutsideMaxDistance4x5",
        type=float,
        default=None,
        help="Maximum center spread for outside 4:5 scene faces that spoke in the scene, as a crop width ratio"
    )

    parser.add_argument(
    '--blurCheck',
    action='store_true',
    help='Enable CPBD blurriness detection (increases processing time and resource usage)'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug output mode'
    )
    
    args = parser.parse_args()
    if args.batchId is None:
        args.batchId = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    runtime_helpers = _load_runtime_helpers()
    runtime_helpers["install_signal_handlers"](_request_cancel)
    log_path = runtime_helpers["build_debug_log_path"](args.outputDir, batch_id=args.batchId, mode="batch") if args.debug else None
    with runtime_helpers["tee_output_to_log"](log_path):
        _run_batch(args)


def _run_batch(args):
    total_start = time.time()
    succeeded = []
    failed = []

    files = sorted(
        f for f in os.listdir(args.inputDir)
        if os.path.isfile(os.path.join(args.inputDir, f))
    )
    
    if not files:
        print(f"No files found in {args.inputDir}")
        return

    batch_id = args.batchId
    
    print(f"Processing {len(files)} video(s) with batch ID: {batch_id}\n")
    
    for idx, full_name in enumerate(files, 1):
        if _cancel_requested:
            break

        fname = os.path.splitext(full_name)[0]
        print(f"[{idx}/{len(files)}] Processing: {fname}")

        returncode, log_lines, elapsed = run_model_on_file(fname, batch_id, args)

        if returncode == 0:
            succeeded.append({"name": fname, "time": elapsed})
            print(f"[{idx}/{len(files)}] Completed: {fname} in {elapsed:.2f} seconds\n")
        else:
            failure_text = _summarize_failure(log_lines, returncode)
            failed.append({
                "name": fname,
                "returncode": returncode,
                "message": failure_text,
                "time": elapsed,
            })
            print(f"[{idx}/{len(files)}] Failed: {fname} (exit code {returncode})")
            print(failure_text)
            print()

        if idx < len(files):
            print(f"Cooling down for {BATCH_COOLDOWN_SECONDS} seconds before the next video...")
            if not _cooldown_before_next_video():
                break

    total_end = time.time()
    total_time = total_end - total_start

    print("===== SUMMARY =====")
    print(f"Files queued    : {len(files)}")
    print(f"Files succeeded : {len(succeeded)}")
    print(f"Files failed    : {len(failed)}")
    print(f"Total time      : {total_time:.2f} seconds")
    print(f"Total time      : {total_time / 60:.2f} minutes")
    if succeeded:
        avg_time = sum(item["time"] for item in succeeded) / len(succeeded)
        print(f"Avg successful  : {avg_time:.2f} seconds")
    print(f"Batch ID        : {batch_id}")

    if _cancel_requested:
        print("Batch cancelled.")
        raise KeyboardInterrupt("Batch run cancelled.")

    if failed:
        print("Failed videos:")
        for item in failed:
            print(f"- {item['name']} (code {item['returncode']})")
            print(item["message"])
        raise RuntimeError(f"Batch completed with {len(failed)} failed video(s).")


if __name__ == "__main__":
    main()
