from datetime import datetime
import json
import os
import subprocess
import sys
import time

from TalkNet_ASD.utils.helpers import install_signal_handlers, terminate_process_tree


BATCH_COOLDOWN_SECONDS = 30
MAX_FAILURE_LOG_LINES = 40
_cancel_requested = False
_active_process = None


def _request_cancel(signum=None, frame=None):
    global _cancel_requested
    _cancel_requested = True
    terminate_process_tree(_active_process)


def _build_single_video_config(args, path):
    config = dict(vars(args))
    config["mode"] = "single"
    config["inputDir"] = os.path.dirname(path)
    config["inputVideo"] = os.path.splitext(os.path.basename(path))[0]
    config["inputVideos"] = [path]
    return config


def _build_worker_command(config):
    config_json = json.dumps(config, separators=(",", ":"))
    if getattr(sys, "frozen", False):
        return [
            sys.executable,
            "--worker",
            "--config",
            config_json,
        ]
    return [
        sys.executable,
        "-m", "app.main",
        "--worker",
        "--config",
        config_json,
    ]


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


def _run_single_video(config):
    global _active_process
    command = _build_worker_command(config)
    popen_kwargs = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
        "text": True,
        "bufsize": 1,
    }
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

    log_lines = []
    process = subprocess.Popen(command, **popen_kwargs)
    _active_process = process
    try:
        for raw_line in process.stdout:
            if _cancel_requested:
                terminate_process_tree(process)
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

    return process.returncode, log_lines


def _cooldown_before_next_video():
    deadline = time.time() + BATCH_COOLDOWN_SECONDS
    while time.time() < deadline:
        if _cancel_requested:
            return False
        time.sleep(min(1.0, deadline - time.time()))
    return True


def main(args):
    global _cancel_requested
    _cancel_requested = False
    install_signal_handlers(_request_cancel)

    total_start = time.time()

    video_paths = getattr(args, "inputVideos", None) or []
    files = [path for path in video_paths if os.path.isfile(path)]

    if not files:
        print("No input videos selected", flush=True)
        return

    if args.batchId is None:
        args.batchId = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    print(f"Processing {len(files)} video(s) with batch ID: {args.batchId}", flush=True)

    succeeded = []
    failed = []

    for idx, path in enumerate(files, 1):
        if _cancel_requested:
            break

        fname = os.path.splitext(os.path.basename(path))[0]
        print(f"[{idx}/{len(files)}] Processing: {fname}", flush=True)

        config = _build_single_video_config(args, path)
        run_start = time.time()
        returncode, log_lines = _run_single_video(config)
        elapsed = time.time() - run_start

        if returncode == 0:
            succeeded.append(fname)
            print(f"[{idx}/{len(files)}] Completed: {fname} in {elapsed:.2f}s", flush=True)
        else:
            failure_text = _summarize_failure(log_lines, returncode)
            failed.append({
                "name": fname,
                "path": path,
                "returncode": returncode,
                "message": failure_text,
            })
            print(f"[{idx}/{len(files)}] Failed: {fname} (exit code {returncode})", flush=True)
            print(failure_text, flush=True)

        if idx < len(files):
            print(
                f"Cooling down for {BATCH_COOLDOWN_SECONDS} seconds before the next video...",
                flush=True,
            )
            if not _cooldown_before_next_video():
                break

    total_time = time.time() - total_start

    print("===== SUMMARY =====", flush=True)
    print(f"Files queued    : {len(files)}", flush=True)
    print(f"Files succeeded : {len(succeeded)}", flush=True)
    print(f"Files failed    : {len(failed)}", flush=True)
    print(f"Total time      : {total_time:.2f} seconds", flush=True)
    print(f"Total time      : {total_time / 60:.2f} minutes", flush=True)
    print(f"Batch ID        : {args.batchId}", flush=True)

    if _cancel_requested:
        print("Batch cancelled.", flush=True)
        raise KeyboardInterrupt("Batch run cancelled.")

    if failed:
        print("Failed videos:", flush=True)
        for item in failed:
            print(f"- {item['name']} (code {item['returncode']})", flush=True)
            print(item["message"], flush=True)
        raise RuntimeError(f"Batch completed with {len(failed)} failed video(s).")
