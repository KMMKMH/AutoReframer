import time, os, glob, pickle, torch, traceback, sys, copy
from shutil import rmtree

from TalkNet_ASD.utils.helpers import BackgroundSceneDetect, fit_scenes_to_frames, apply_resource_settings, auto_reframer_infrence, build_ratio_configs, cleanup_run_resources, clear_frame_cache, crop_videos, decisions_inference, evaluate_network, get_resource_path, get_video_w_h, inference_video, open_writer, release_run_resources, run_ffmpeg_command, scene_detect, track_shot, wait_for_memory_headroom
from TalkNet_ASD.utils.premiere import get_premiere_xml_settings, write_xml, probe_media

_active_run_writers = None

def _main_impl(args):
    def excepthook(type, value, tb):
        print("Unhandled error:", value, flush=True)
        print("".join(traceback.format_tb(tb)), flush=True)

    sys.excepthook = excepthook
    apply_resource_settings(args)

    start_time = time.time()
    if not hasattr(args, "sceneFaceOutsideMaxDistance"):
        args.sceneFaceOutsideMaxDistance = 1.2
    if not hasattr(args, "sceneFaceOutsideMaxDistance1x1"):
        args.sceneFaceOutsideMaxDistance1x1 = None

    def print_1x1_ratio(param, ratio, *args):
        for arg in args:
            if arg == False:
                return ""
            
        if param and ratio == "both":
            return f"/ 1:1 ratio's value: {param}"
        
        return ""

    print(f"Starting Model: {time.strftime("%Y-%m-%d %H:%M:%S")}", flush=True)

    print("Ran with the given arguments:", flush=True)
    print("----------------------------------", flush=True)

    print(f"inputVideo: {args.inputVideo}", flush=True)
    print(f"batchId: {args.batchId}", flush=True)
    print(f"inputDir: {args.inputDir}", flush=True)
    print(f"outputDir: {args.outputDir}", flush=True)
    print(f"fps: {args.fps}", flush=True)
    print(f"blurCheck: {args.blurCheck}", flush=True)
    print(f"debug: {args.debug}", flush=True)
    print(f"sceneFaces: {args.sceneFaces}", flush=True)
    print(f"sceneFaceMaxDistance: {args.sceneFaceMaxDistance if args.sceneFaces else False}", print_1x1_ratio(args.sceneFaceMaxDistance1x1, args.ratio, args.sceneFaces), flush=True)
    print(f"sceneFaceOutsideMaxDistance: {args.sceneFaceOutsideMaxDistance if args.sceneFaces else False}", print_1x1_ratio(args.sceneFaceOutsideMaxDistance1x1, args.ratio, args.sceneFaces), flush=True)
    print(f"startSec: {args.startSec}", flush=True)
    print(f"durationSec: {args.durationSec}", flush=True)
    print(f"minFaceSizePx: {args.minFaceSizePx}", flush=True)
    print(f"faceCropScale: {args.faceCropScale}", flush=True)
    print(f"panDeadzoneWidth: {args.panDeadzoneWidth}", print_1x1_ratio(args.panDeadzoneWidth1x1, args.ratio), flush=True)
    print(f"panResponse: {args.panResponse}", print_1x1_ratio(args.panResponse1x1, args.ratio), flush=True)
    print(f"minShotDurationSec: {args.minShotDurationSec}", print_1x1_ratio(args.minShotDurationSec1x1, args.ratio), flush=True)
    print(f"faceDetDownscale: {args.faceDetDownscale}", flush=True)
    print(f"minTrackFrames: {args.minTrackFrames}", flush=True)
    print(f"maxMissedDetSec: {args.maxMissedDetSec}", flush=True)
    print(f"minAvgFaceSizeRatio: {getattr(args, 'minAvgFaceSizeRatio', 0.65)}", flush=True)
    print(f"faceEmbeddingSimThreshold: {getattr(args, 'faceEmbeddingSimThreshold', 0.35)}", flush=True)
    print(f"premiereMaxPixelError: {args.premiereMaxPixelError}", print_1x1_ratio(args.premiereMaxPixelError1x1, args.ratio), flush=True)
    print(f"premiereEmaAlpha: {args.premiereEmaAlpha}", print_1x1_ratio(args.premiereEmaAlpha1x1, args.ratio), flush=True)
    print(f"numWorkers: {args.numWorkers}", flush=True)
    print(f"resourceMode: {getattr(args, 'resourceMode', 'balanced')}", flush=True)
    print(f"minFreeRamGb: {getattr(args, 'minFreeRamGb', 2.0)}", flush=True)
    print(f"useGpuFaceDetection: {getattr(args, 'useGpuFaceDetection', True)}", flush=True)
    print(f"torchGpuMemoryFraction: {getattr(args, 'torchGpuMemoryFraction', 0.85)}", flush=True)
    print(f"ratio: {args.ratio}")

    print("----------------------------------", flush=True)

    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    print("----------------------------------\n", flush=True)

    build_ratio_configs(args)
    args.videoPath = glob.glob(os.path.join(args.inputDir, args.inputVideo + '.*'))[0]
    target_dir = args.outputDir
    if (args.batchId is not None):
        target_dir = os.path.join(args.outputDir, args.batchId)
    
    os.makedirs(target_dir, exist_ok=True)
    args.savePath = os.path.join(target_dir, args.inputVideo)
    if args.debug:
        args.debugPath = os.path.join(target_dir, f"{args.inputVideo}_debug_({str(args.ratio).replace(":", ",")})")
        os.makedirs(args.debugPath, exist_ok = True)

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

    ffmpeg = get_resource_path("ffmpeg/ffmpeg.exe")
    ffprobe = get_resource_path("ffmpeg/ffprobe.exe")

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
    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Extract the audio and save in \"{args.audioFilePath}\"", flush=True)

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
    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Extract the frames and save in \"{args.pyframesPath}\"", flush=True)

    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Detecting scenes...", flush=True)
    scene = scene_job.result()
    if args.durationSec != 0:
        scene = fit_scenes_to_frames(args, scene, len(glob.glob(os.path.join(args.pyframesPath, '*.jpg'))))
    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Scene detection and save in \"{args.pyworkPath}\"", flush=True)

    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Detecting faces...", flush=True)
    wait_for_memory_headroom(args, "Face detection", writers=writers)
    faces = inference_video(args, scene, writers=writers)
    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Face detection and save in \"{args.pyworkPath}\"", flush=True)

    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Tracking faces...", flush=True)
    allTracks, vidTracks = [], []
    for i, shot in enumerate(scene):
        start = (shot[0].frame_num)
        end = (shot[1].frame_num)
        if end - start >= args.minTrackFrames:
            allTracks.extend(track_shot(args, faces[start:end]))

    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Face track and detected {len(allTracks)} tracks", flush=True)

    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Cropping faces...", flush=True)
    flist = glob.glob(os.path.join(args.pyframesPath, '*.jpg'))
    flist.sort()

    vidTracks = crop_videos(args, flist, allTracks, ffmpeg)
    clear_frame_cache()
    
    savePath = os.path.join(args.pyworkPath, 'tracks.pckl')
    with open(savePath, 'wb') as fil:
        pickle.dump(vidTracks, fil)
    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Face Crop and saved in \"{args.pycropPath}\" tracks", flush=True)

    fil = open(savePath, 'rb')
    vidTracks = pickle.load(fil)

    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Running TalkNet inference...", flush=True)
    wait_for_memory_headroom(args, "TalkNet inference", writers=writers)
    files = glob.glob("%s/*.avi"%args.pycropPath)
    files.sort()

    args.talknetModelPath = get_resource_path('TalkNet_ASD/checkpoint/pretrain_TalkSet.model')
    scores = evaluate_network(files, args)
    savePath = os.path.join(args.pyworkPath, 'scores.pckl')
    with open(savePath, 'wb') as fil:
        pickle.dump(scores, fil)
    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Scores extracted and saved in \"{args.pyworkPath}\"", flush=True)

    ratios = []
    if args.ratio == "9:16":
        ratios = [(9, 16)]
    elif args.ratio == "1:1":
        ratios = [(1, 1)]
    elif args.ratio == "both":
        ratios = [(9, 16), (1, 1)]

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

    print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Running decisions inference...", flush=True)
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
        cfg = args.ratio_config
        if len(ratios) > 1:
            if ratio == (9, 16):
                cfg = args.ratio_config
            else:
                cfg = args.ratio_config_1x1

        if args.debug:
            open_writer(f"dead_zone_{ratio}", args, writers)
            open_writer(f"min_cut_{ratio}", args, writers)
            if args.sceneFaces:
                open_writer(f"scene_faces_{ratio}", args, writers)

        ar_w, ar_h = ratio
        target_w = min(int(frame_h * ar_w / ar_h), frame_w)
        premiere_settings = get_premiere_xml_settings(ratio, frame_w, frame_h)

        print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Running AutoReframer inference for {ratio} ratio...", flush=True)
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
        print("dur:", dur, "min_when:", min_when, "max_when:", max_when, flush=True)
        print("fps:", m["fps"], "ffprobe frames:", m["duration_frames"], "jpg frames:", len(flist), flush=True)
        name = f"{args.inputVideo}_{ratio}"

        SCALE = premiere_settings["scale"]

        print("ratio:", ratio)
        print("scale:", SCALE)
        print("target_w:", target_w, "used for AutoReframer inference")
        print("premiere_target_w:", premiere_settings["target_w"], "used for Premiere offsets")
        print("seq_w:", premiere_settings["seq_w"])
        print("seq_h:", premiere_settings["seq_h"])

        print(f"{time.strftime("%Y-%m-%d %H:%M:%S")} Writing XML for {ratio} ratio...", flush=True)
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
    
    print(f"Cleaning up...", flush=True)
    cleanup_run_resources(args, writers)
    _active_run_writers = None
    
    end_time = time.time()
    print(f"Done {f"batch: {args.batchId}" if args.batchId is not None else ""} ---------- Time elapsed {(end_time -  start_time):.2f}", flush=True)

def main(args):
    global _active_run_writers
    succeeded = False
    try:
        result = _main_impl(args)
        succeeded = True
        return result
    finally:
        if succeeded:
            cleanup_run_resources(args, _active_run_writers)
        else:
            release_run_resources(_active_run_writers)
        _active_run_writers = None
