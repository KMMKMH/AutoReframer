import sys, time, os, argparse, glob, pickle, copy
import tqdm
from shutil import rmtree

from TalkNet_ASD.utils.helpers import BackgroundSceneDetect, fit_scenes_to_frames, apply_resource_settings, apply_scene_face_defaults, auto_reframer_infrence, build_debug_log_path, build_ratio_configs, cleanup_run_resources, clear_frame_cache, crop_videos, decisions_inference, evaluate_network, get_video_w_h, inference_video, install_signal_handlers, open_writer, run_ffmpeg_command, scene_detect, tee_output_to_log, track_shot, wait_for_memory_headroom
from TalkNet_ASD.utils.premiere import get_premiere_xml_settings, probe_media, write_xml
from TalkNet_ASD.utils.ratios import RATIOS, describe_overrides, ratio_argument, ratio_names

_active_run_writers = None


def _request_cancel(signum=None, frame=None):
    global _active_run_writers
    print("Cancellation requested. Cleaning up...", flush=True)
    cleanup_run_resources(args, _active_run_writers)
    _active_run_writers = None
    raise KeyboardInterrupt("Run cancelled.")

parser = argparse.ArgumentParser(description = "TalkNet Auto Reframer")

parser.add_argument(
    "--ratio",
    type=ratio_argument,
    default="both",
    help="Aspect ratio of the output video: 9:16, 1:1 or 4:5. Use a comma-separated list for several, both for 9:16 and 1:1, or all."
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

parser.add_argument(
    '--sceneFaces',
    action=argparse.BooleanOptionalAction,
    default=None,
    help='Try to fit all faces in the crop, or the most nearby faces when all faces do not fit. Default: on for 1:1 and 4:5, off for 9:16.'
)

parser.add_argument(
    '--sceneFaceMaxDistance',
    type=float,
    default=None,
    help='Maximum face-group spread to try fitting in the crop, as a crop width ratio'
)

parser.add_argument(
    '--sceneFaceOutsideMaxDistance',
    type=float,
    default=None,
    help='Maximum center spread for outside scene faces that spoke in the scene, as a crop width ratio'
)

parser.add_argument(
    '--inputVideo',
    type=str,
    default="video",
    help='Input video filename to process.'
)

parser.add_argument(
    '--inputDir',
    type=str,
    default="inputs",
    help='Directory containing input videos only.'
)

parser.add_argument(
    '--outputDir',
    type=str,
    default="outputs",
    help='Directory where outputs (renders, XML, logs, metadata) are written.'
)

parser.add_argument(
    '--batchId',
    type=str,
    default=None,
    help='Optional batch identifier to group outputs under one batch folder.'
)

parser.add_argument(
    '--talknetModelPath',
    type=str,
    default="TalkNet_ASD\\checkpoint\\pretrain_TalkSet.model",
    help='Path to the pretrained TalkNet model used for active speaker detection.'
)

parser.add_argument(
    '--ffmpegPath',
    type=str,
    default="ffmpeg",
    help='Path to the ffmpeg folder containing ffmpeg and ffprobe executables.'
)

parser.add_argument(
    '--fps',
    type=int,
    default=25,
    help='Frames per second used for all time↔frame conversions and processing.'
)

parser.add_argument(
    '--startSec',
    type=int,
    default=0,
    help='Start time (in seconds) of the segment to process.'
)

parser.add_argument(
    '--durationSec',
    type=int,
    default=0,
    help='Duration (in seconds) of the segment to process. Use 0 to process the full video.'
)

parser.add_argument(
    '--minShotDurationSec',
    type=float,
    default=1.5,
    help='Minimum allowed shot length (in seconds). Shorter shots are ignored/merged.'
)

parser.add_argument(
    '--panDeadzoneWidth',
    type=float,
    default=0.125,
    help=(
        'Horizontal dead-zone width (relative to clip width) where the face can move '
        'without triggering camera panning. When the face exits this zone, the camera pans '
        'to keep the face in frame.'
    )
)

parser.add_argument(
    '--panResponse',
    type=float,
    default=0.95,
    help=(
        'How aggressively the camera follows target position (0–1). '
        'Lower values = smoother/slower response; higher values = quicker response.'
    )
)

parser.add_argument(
    '--faceDetDownscale',
    type=float,
    default=0.6,
    help='Downscale factor applied to frames before face detection (speed vs accuracy trade-off).'
)

parser.add_argument(
    '--minFaceSizePx',
    type=int,
    default=1,
    help='Minimum face size (in pixels) required to accept a detection.'
)

parser.add_argument(
    '--faceCropScale',
    type=float,
    default=0.40,
    help='How much to expand the face bounding box when generating the crop (adds headroom).'
)

parser.add_argument(
    '--minTrackFrames',
    type=int,
    default=3,
    help='Minimum number of consecutive frames required to keep a face track.'
)

parser.add_argument(
    '--maxMissedDetSec',
    type=float,
    default=5.0,
    help=(
        'Maximum allowed gap (in seconds) of missed detections before a face track is terminated.'
    )
)

parser.add_argument(
    '--faceEmbeddingSimThreshold',
    type=float,
    default=0.35,
    help=(
        'Minimum cosine similarity required to connect face detections when IOU tracking fails.'
    )
)

parser.add_argument(
    '--minAvgFaceSizeRatio',
    type=float,
    default=0.65,
    help=(
        'Minimum face size as a ratio of the average tracked face size.'
    )
)

parser.add_argument(
    '--premiereMaxPixelError',
    type=int,
    default=20,
    help=(
        'Maximum allowed pixel deviation from precomputed x-offset decisions when generating keyframes. '
        'Limits drift/lag in Premiere.'
    )
)

parser.add_argument(
    '--premiereEmaAlpha',
    type=float,
    default=0.08,
    help='EMA alpha used to smooth Premiere keyframes and reduce jitter (lower = smoother).'
)

parser.add_argument(
    '--numWorkers',
    type=int,
    default=6,
    help='Parallel workers used by the pipeline to extract the video frames.'
)

parser.add_argument(
    '--resourceMode',
    choices=["balanced", "conservative", "performance"],
    default="balanced",
    help='Resource behavior preset. Balanced keeps moderate safeguards, conservative backs off more, performance minimizes throttling.'
)

parser.add_argument(
    '--minFreeRamGb',
    type=float,
    default=2.0,
    help='Minimum free system RAM to keep available before heavy stages continue.'
)

parser.add_argument(
    '--useGpuFaceDetection',
    action=argparse.BooleanOptionalAction,
    default=True,
    help='Use the GPU for InsightFace detection when available.'
)

parser.add_argument(
    '--torchGpuMemoryFraction',
    type=float,
    default=0.85,
    help='Target fraction of total GPU memory reserved for PyTorch in this process. Use 0 to disable the cap.'
)


#------------------------------OPTIONAL FOR 1:1------------------------------


parser.add_argument(
    '--premiereMaxPixelError1x1',
    type=int,
    default=None,
    help=(
        'Maximum allowed pixel deviation from precomputed x-offset decisions when generating keyframes. '
        'Limits drift/lag in Premiere.'
    )
)

parser.add_argument(
    '--premiereEmaAlpha1x1',
    type=float,
    default=None,
    help='EMA alpha used to smooth Premiere keyframes and reduce jitter (lower = smoother).'
)

parser.add_argument(
    '--panResponse1x1',
    type=float,
    default=None,
    help=(
        'How aggressively the camera follows target position (0–1). '
        'Lower values = smoother/slower response; higher values = quicker response.'
    )
)

parser.add_argument(
    '--panDeadzoneWidth1x1',
    type=float,
    default=0.15,
    help=(
        'Horizontal dead-zone width (relative to clip width) where the face can move '
        'without triggering camera panning. When the face exits this zone, the camera pans '
        'to keep the face in frame.'
    )
)

parser.add_argument(
    '--minShotDurationSec1x1',
    type=float,
    default=None,
    help='Minimum allowed shot length (in seconds). Shorter shots are ignored/merged.'
)

parser.add_argument(
    '--sceneFaceMaxDistance1x1',
    type=float,
    default=None,
    help='Maximum face-group spread to try fitting in the 1:1 crop, as a crop width ratio'
)

parser.add_argument(
    '--sceneFaceOutsideMaxDistance1x1',
    type=float,
    default=None,
    help='Maximum center spread for outside 1:1 scene faces that spoke in the scene, as a crop width ratio'
)


#------------------------------OPTIONAL FOR 4:5------------------------------


parser.add_argument(
    '--premiereMaxPixelError4x5',
    type=int,
    default=None,
    help=(
        'Maximum allowed pixel deviation from precomputed x-offset decisions when generating keyframes. '
        'Limits drift/lag in Premiere.'
    )
)

parser.add_argument(
    '--premiereEmaAlpha4x5',
    type=float,
    default=None,
    help='EMA alpha used to smooth Premiere keyframes and reduce jitter (lower = smoother).'
)

parser.add_argument(
    '--panResponse4x5',
    type=float,
    default=None,
    help=(
        'How aggressively the camera follows target position (0–1). '
        'Lower values = smoother/slower response; higher values = quicker response.'
    )
)

parser.add_argument(
    '--panDeadzoneWidth4x5',
    type=float,
    default=0.15,
    help=(
        'Horizontal dead-zone width (relative to clip width) where the face can move '
        'without triggering camera panning. When the face exits this zone, the camera pans '
        'to keep the face in frame.'
    )
)

parser.add_argument(
    '--minShotDurationSec4x5',
    type=float,
    default=None,
    help='Minimum allowed shot length (in seconds). Shorter shots are ignored/merged.'
)

parser.add_argument(
    '--sceneFaceMaxDistance4x5',
    type=float,
    default=None,
    help='Maximum face-group spread to try fitting in the 4:5 crop, as a crop width ratio'
)

parser.add_argument(
    '--sceneFaceOutsideMaxDistance4x5',
    type=float,
    default=None,
    help='Maximum center spread for outside 4:5 scene faces that spoke in the scene, as a crop width ratio'
)


args = parser.parse_args()
apply_resource_settings(args)
apply_scene_face_defaults(args)
build_ratio_configs(args)


args.videoPath = glob.glob(os.path.join(args.inputDir, args.inputVideo + '.*'))[0]
target_dir = args.outputDir
if (args.batchId is not None):
    target_dir = os.path.join(args.outputDir, args.batchId)

os.makedirs(target_dir, exist_ok=True)
args.savePath = os.path.join(target_dir, args.inputVideo)
if args.debug:
    args.debugPath = os.path.join(target_dir, f"{args.inputVideo}_debug")
    os.makedirs(args.debugPath, exist_ok = True)

install_signal_handlers(_request_cancel)

def _main_impl():

    start_time = time.time()


    print(f"Starting Model: {time.strftime("%Y-%m-%d %H:%M:%S")}")

    print("Ran with the given arguments:")
    print("----------------------------------")

    print(f"inputVideo: {args.inputVideo}")
    print(f"batchId: {args.batchId}")
    print(f"inputDir: {args.inputDir}")
    print(f"outputDir: {args.outputDir}")
    print(f"fps: {args.fps}")
    print(f"sceneFaces: {args.sceneFaces}")
    print(f"sceneFaceMaxDistance: {args.sceneFaceMaxDistance if args.sceneFaces else False}", describe_overrides(args, "sceneFaceMaxDistance") if args.sceneFaces else "")
    print(f"sceneFaceOutsideMaxDistance: {args.sceneFaceOutsideMaxDistance if args.sceneFaces else False}", describe_overrides(args, "sceneFaceOutsideMaxDistance") if args.sceneFaces else "")
    print(f"debug: {args.debug}")
    print(f"blurCheck: {args.blurCheck}")
    print(f"startSec: {args.startSec}")
    print(f"durationSec: {args.durationSec}")
    print(f"minFaceSizePx: {args.minFaceSizePx}")
    print(f"faceCropScale: {args.faceCropScale}")
    print(f"panDeadzoneWidth: {args.panDeadzoneWidth}", describe_overrides(args, "panDeadzoneWidth"))
    print(f"panResponse: {args.panResponse}", describe_overrides(args, "panResponse"))
    print(f"minShotDurationSec: {args.minShotDurationSec}", describe_overrides(args, "minShotDurationSec"))
    print(f"faceDetDownscale: {args.faceDetDownscale}")
    print(f"minTrackFrames: {args.minTrackFrames}")
    print(f"maxMissedDetSec: {args.maxMissedDetSec}")
    print(f"minAvgFaceSizeRatio: {args.minAvgFaceSizeRatio}")
    print(f"faceEmbeddingSimThreshold: {args.faceEmbeddingSimThreshold}")
    print(f"premiereMaxPixelError: {args.premiereMaxPixelError}", describe_overrides(args, "premiereMaxPixelError"))
    print(f"premiereEmaAlpha: {args.premiereEmaAlpha}", describe_overrides(args, "premiereEmaAlpha"))
    print(f"numWorkers: {args.numWorkers}")
    print(f"resourceMode: {args.resourceMode}")
    print(f"minFreeRamGb: {args.minFreeRamGb}")
    print(f"useGpuFaceDetection: {args.useGpuFaceDetection}")
    print(f"torchGpuMemoryFraction: {args.torchGpuMemoryFraction}")
    print(f"talknetModelPath: {args.talknetModelPath}")
    print(f"ffmpegPath: {args.ffmpegPath}")
    print(f"ratio: {args.ratio}")

    print("----------------------------------\n")

    args.pyaviPath = os.path.join(args.savePath, 'pyavi')
    args.pyframesPath = os.path.join(args.savePath, 'pyframes')
    args.pyworkPath = os.path.join(args.savePath, 'pywork')
    args.pycropPath = os.path.join(args.savePath, 'pycrop')

    if os.path.exists(args.savePath):
        rmtree(args.savePath)
    os.makedirs(args.pyaviPath, exist_ok = True)
    os.makedirs(args.pyframesPath, exist_ok = True)
    os.makedirs(args.pyworkPath, exist_ok = True)
    os.makedirs(args.pycropPath, exist_ok = True)

    writers = {}
    if args.debug:
        open_writer("face_check", args, writers)
        open_writer("decisions_log", args, writers)
        open_writer("face_detection", args, writers)
    apply_resource_settings(args, writers=writers)
    global _active_run_writers
    _active_run_writers = writers

    ffmpeg = os.path.join(args.ffmpegPath, 'ffmpeg.exe')
    ffprobe = os.path.join(args.ffmpegPath, 'ffprobe.exe')

    args.videoFilePath = os.path.join(args.pyaviPath, 'video.avi')
    
    args.audioFilePath = os.path.join(args.pyaviPath, 'audio.wav')

    # Scene detection only reads the source video, so run it on a background thread
    # while ffmpeg extracts the audio and frames. Results are identical to running it after.
    args.videoFilePath = args.videoPath
    scene_job = BackgroundSceneDetect(args, threshold=24)

    if args.durationSec == 0:
        command = [
            ffmpeg,
            "-y",
            "-i", args.videoPath,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            args.audioFilePath,
            "-loglevel", "error",
        ]
    else:
        command = [
            ffmpeg,
            "-y",
            "-ss", f"{args.startSec:.3f}",
            "-to", f"{(args.startSec + args.durationSec):.3f}",
            "-i", args.videoPath,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            args.audioFilePath,
            "-loglevel", "error",
        ]
    run_ffmpeg_command(command, f"extracting audio for {args.inputVideo}")
    sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Extract the audio and save in \"%s\" \r\n" %(args.audioFilePath))

    if args.durationSec == 0:
        command = [
            ffmpeg,
            "-y",
            "-i", args.videoPath,
            "-map", "0:v:0",
            "-vsync", "0",
            "-q:v", "2",
            "-threads", str(args.numWorkers),
            os.path.join(args.pyframesPath, "%06d.jpg"),
            "-loglevel", "error",
        ]
    else:
        command = [
            ffmpeg,
            "-y",
            "-ss", f"{args.startSec:.3f}",
            "-to", f"{(args.startSec + args.durationSec):.3f}",
            "-i", args.videoPath,
            "-map", "0:v:0",
            "-vsync", "0",
            "-q:v", "2",
            "-threads", str(args.numWorkers),
            os.path.join(args.pyframesPath, "%06d.jpg"),
            "-loglevel", "error",
        ]
    run_ffmpeg_command(command, f"extracting frames for {args.inputVideo}")
    args.videoFilePath = args.videoPath
    sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Extract the frames and save in \"%s\" \r\n" %(args.pyframesPath))

    scene = scene_job.result()
    if args.durationSec != 0:
        scene = fit_scenes_to_frames(args, scene, len(glob.glob(os.path.join(args.pyframesPath, '*.jpg'))))
    sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Scene detection and save in \"%s\" \r\n" %(args.pyworkPath))	

    wait_for_memory_headroom(args, "Face detection", writers=writers)
    faces = inference_video(args, scene, writers=writers)
    sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Face detection and save in \"%s\" \r\n" %(args.pyworkPath))

    allTracks, vidTracks = [], []
    for i, shot in tqdm.tqdm(enumerate(scene), total = len(scene), desc="Face tracking"):
        start = (shot[0].frame_num)
        end = (shot[1].frame_num)
        if end - start >= args.minTrackFrames:
            allTracks.extend(track_shot(args, faces[start:end]))

    sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Face track and detected %d tracks \r\n" %len(allTracks))

    flist = glob.glob(os.path.join(args.pyframesPath, '*.jpg'))
    flist.sort()

    vidTracks = crop_videos(args, flist, allTracks, ffmpeg, show_progress=True)
    clear_frame_cache()
    
    savePath = os.path.join(args.pyworkPath, 'tracks.pckl')
    with open(savePath, 'wb') as fil:
        pickle.dump(vidTracks, fil)
    sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Face Crop and saved in \"%s\" tracks \r\n" %args.pycropPath)

    fil = open(savePath, 'rb')
    vidTracks = pickle.load(fil)

    files = glob.glob("%s/*.avi"%args.pycropPath)
    files.sort()
    wait_for_memory_headroom(args, "TalkNet inference", writers=writers)
    scores = evaluate_network(files, args)
    savePath = os.path.join(args.pyworkPath, 'scores.pckl')
    with open(savePath, 'wb') as fil:
        pickle.dump(scores, fil)
    sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Scores extracted and saved in \"%s\" \r\n" %args.pyworkPath)

    ratios = [RATIOS[name] for name in ratio_names(args.ratio)]
    
    frame_h, frame_w = get_video_w_h(flist)    
    fps = args.fps
    m = probe_media(args.videoPath, fps, ffprobe, len(flist))
    dur = m["duration_frames"]
    m["path"] = args.videoPath
    xml_path = args.outputDir
    if (args.batchId is not None):
        xml_path = os.path.join(args.outputDir, args.batchId)
    os.makedirs(xml_path, exist_ok=True)
    video_in = int(args.startSec * fps) if args.durationSec != 0 else 0
    video_out = int((args.startSec + args.durationSec) * fps) if args.durationSec != 0 else m["duration_frames"]

    faces_per_frame, precomputed_decisions = decisions_inference(
        frame_h, 
        frame_w, 
        flist, 
        vidTracks,
        scores, 
        scene, 
        args, 
        writers=writers
    )

    for ratio in ratios:
        cfg = args.ratio_overrides.get(ratio, args.ratio_config)

        if args.debug:
            open_writer(f"dead_zone_{ratio}", args, writers)
            open_writer(f"min_cut_{ratio}", args, writers)
            if args.sceneFaces:
                open_writer(f"scene_faces_{ratio}", args, writers)

        ar_w, ar_h = ratio
        target_w = min(int(frame_h * ar_w / ar_h), frame_w)
        premiere_settings = get_premiere_xml_settings(ratio, frame_w, frame_h)

        values = auto_reframer_infrence(
            copy.deepcopy(precomputed_decisions),
            ratio,
            cfg,
            args,
            faces_per_frame,
            target_w,
            frame_w,
            frame_h,
            flist,
            ffmpeg,
            writers=writers,
            premiere_target_w=premiere_settings["target_w"],
            premiere_scale=premiere_settings["scale"],
        )
        
        max_when = max(v["time"] for v in values) if values else -1
        min_when = min(v["time"] for v in values) if values else -1
        print("dur:", dur, "min_when:", min_when, "max_when:", max_when)
        print("fps:", m["fps"], "ffprobe frames:", m["duration_frames"], "jpg frames:", len(flist))
        name = f"{args.inputVideo}_{ratio}"
        SCALE = premiere_settings["scale"]

        print("ratio:", ratio)
        print("scale:", SCALE)
        print("target_w:", target_w, "used for AutoReframer inference")
        print("premiere_target_w:", premiere_settings["target_w"], "used for Premiere offsets")
        print("seq_w:", premiere_settings["seq_w"])
        print("seq_h:", premiere_settings["seq_h"])
        write_xml(
            xml_path,
            name,
            ratio,
            premiere_settings["seq_w"],
            premiere_settings["seq_h"],
            fps,
            scene,
            video_in,
            video_out,
            m["duration_frames"],
            values,
            m,
            SCALE,
            target_w=premiere_settings["target_w"],
        )

    cleanup_run_resources(args, writers)
    _active_run_writers = None

    end_time = time.time()
    print(f"Done {f"batch: {args.batchId}" if args.batchId is not None else ""} ---------- Time elapsed {(end_time -  start_time):.2f}")

def main():
    global _active_run_writers
    try:
        return _main_impl()
    finally:
        cleanup_run_resources(args, _active_run_writers)
        _active_run_writers = None

if __name__ == '__main__':
    log_path = None
    if args.debug:
        log_path = build_debug_log_path(
            args.outputDir,
            batch_id=args.batchId,
            input_video=args.inputVideo,
            ratio=args.ratio,
            debug_dir=args.debugPath,
        )

    with tee_output_to_log(log_path):
        main()
