import os, json, subprocess
from datetime import datetime
from fractions import Fraction

def file_url(p): return os.path.abspath(p).replace("\\","/")
def ntsc_flag(fps): return "TRUE" if abs(fps - round(fps)) > 1e-6 else "FALSE"
def tb_for_fps(fps): return int(round(fps))

def run_ffprobe(ffprobe, path, stream, entries):
    # Pass a list, not a shell string, so spaces and special characters in either path are safe.
    command = [ffprobe, "-v", "error", "-select_streams", stream, "-show_entries", f"stream={entries}", "-of", "json", path]
    # Keep a console window from flashing up in the packaged Windows app.
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(command, check=True, capture_output=True, creationflags=flags)
    return json.loads(result.stdout.decode("utf-8"))["streams"][0]

def probe_media(path, fps, ffprobe, frames):
    meta = {"width": None, "height": None, "fps": fps, "duration_frames": frames, "samplerate": 48000, "channels": 2}
    try:
        s = run_ffprobe(ffprobe, path, "v:0", "width,height,r_frame_rate,duration")
        meta["width"], meta["height"] = int(s["width"]), int(s["height"])
        fr = s.get("r_frame_rate", "30/1")
        fr = s.get("avg_frame_rate") or s.get("r_frame_rate")
        if fr:
          fps = float(Fraction(fr))
          if fps > 0:
            meta["fps"] = fps
    except Exception as exc:
        # The XML cannot be built without the frame size, so report the real cause here.
        if meta["width"] is None or meta["height"] is None:
            stderr = (getattr(exc, "stderr", None) or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(f"ffprobe could not read the video size of {path}: {stderr or exc}") from exc
    try:
        s = run_ffprobe(ffprobe, path, "a:0", "sample_rate,channels")
        meta["samplerate"] = int(s.get("sample_rate", 48000))
        meta["channels"] = int(s.get("channels", 2))
    except Exception:
        pass
    return meta

def clip_links(i):
    clipindex = i + 1
    return f"""
              <link>
                <linkclipref>v{i}</linkclipref>
                <mediatype>video</mediatype>
                <trackindex>1</trackindex>
                <clipindex>{clipindex}</clipindex>
              </link>
              <link>
                <linkclipref>a{i}_L</linkclipref>
                <mediatype>audio</mediatype>
                <trackindex>1</trackindex>
                <clipindex>{clipindex}</clipindex>
              </link>
              <link>
                <linkclipref>a{i}_R</linkclipref>
                <mediatype>audio</mediatype>
                <trackindex>2</trackindex>
                <clipindex>{clipindex}</clipindex>
              </link>
    """

def build_video_clips(segments, clip_data, values, video_in):
    clips = ""
    src_w = clip_data['mp']['width']
    target_w = clip_data['target_w']
    scale_factor = clip_data['scale'] / 100
    shift_range = ((src_w - target_w) * scale_factor) / (2 * src_w)

    part1 = f"""<video>
                    <samplecharacteristics>
                      <width>{clip_data['mp']['width']}</width>
                      <height>{clip_data['mp']['height']}</height>
                      <pixelaspectratio>square</pixelaspectratio>
                      <fielddominance>none</fielddominance>
                      <rate><timebase>{clip_data['tb']}</timebase><ntsc>{clip_data['ntsc']}</ntsc></rate>
                    </samplecharacteristics>
                  </video>
                  <audio>
                    <samplecharacteristics>
                      <depth>16</depth>
                      <samplerate>{clip_data['mp']['samplerate']}</samplerate>
                    </samplecharacteristics>
                    <channelcount>2</channelcount>
                  </audio>
                </media>
              </file>
              <filter>
							<effect>
								<name>Basic Motion</name>
								<effectid>basic</effectid>
								<effectcategory>motion</effectcategory>
								<effecttype>motion</effecttype>
								<mediatype>video</mediatype>
								<pproBypass>false</pproBypass>
								<parameter authoringApp="PremierePro">
									<parameterid>scale</parameterid>
									<name>Scale</name>
									<valuemin>0</valuemin>
									<valuemax>1000</valuemax>
									<value>{clip_data['scale']}</value>
								</parameter>
								<parameter authoringApp="PremierePro">
									<parameterid>rotation</parameterid>
									<name>Rotation</name>
									<valuemin>-8640</valuemin>
									<valuemax>8640</valuemax>
									<value>0</value>
								</parameter>
								<parameter authoringApp="PremierePro">
									<parameterid>center</parameterid>
									<name>Center</name>
									<value>
										<horiz>0</horiz>
										<vert>0</vert>
									</value>
    """

    part2 = f"""</parameter>
    <parameter authoringApp="PremierePro">
									<parameterid>centerOffset</parameterid>
									<name>Anchor Point</name>
									<value>
										<horiz>0</horiz>
										<vert>0</vert>
									</value>
								</parameter>
								<parameter authoringApp="PremierePro">
									<parameterid>antiflicker</parameterid>
									<name>Anti-flicker Filter</name>
									<valuemin>0.0</valuemin>
									<valuemax>1.0</valuemax>
									<value>0</value>
								</parameter>
								<parameter authoringApp="PremierePro">
									<parameterid>leftcrop</parameterid>
									<name>Left</name>
									<valuemin>0.0</valuemin>
									<valuemax>100.0</valuemax>
									<value>0</value>
								</parameter>
								<parameter authoringApp="PremierePro">
									<parameterid>topcrop</parameterid>
									<name>Top</name>
									<valuemin>0.0</valuemin>
									<valuemax>100.0</valuemax>
									<value>0</value>
								</parameter>
								<parameter authoringApp="PremierePro">
									<parameterid>rightcrop</parameterid>
									<name>Right</name>
									<valuemin>0.0</valuemin>
									<valuemax>100.0</valuemax>
									<value>0</value>
								</parameter>
								<parameter authoringApp="PremierePro">
									<parameterid>bottomcrop</parameterid>
									<name>Bottom</name>
									<valuemin>0.0</valuemin>
									<valuemax>100.0</valuemax>
									<value>0</value>
								</parameter>
							</effect>
						</filter>
                    <sourcetrack><mediatype>video</mediatype><trackindex>1</trackindex></sourcetrack>
    """
    for i, shot in enumerate(segments):
        start = (shot[0].frame_num)
        end = (shot[1].frame_num)

        clips += f"""<clipitem id="v{i}">
                        <name>{os.path.basename(clip_data['mp']['path'])}</name>
                            <enabled>TRUE</enabled>
                            <duration>{clip_data['dur']}</duration>
                            <start>{start}</start><end>{end}</end><in>{video_in + start}</in><out>{video_in + end}</out>
                            <rate><timebase>{clip_data['tb']}</timebase><ntsc>{clip_data['ntsc']}</ntsc></rate>
                            <file id="file-1">
                                <name>{os.path.basename(clip_data['mp']['path'])}</name>
                                <pathurl>{file_url(clip_data['mp']['path'])}</pathurl>
                                <rate><timebase>{clip_data['tb']}</timebase><ntsc>{clip_data['ntsc']}</ntsc></rate>
                                <duration>{end - start}</duration>
                                <media>
        """
        clips += part1
        segment_values = [
            v for v in values
            if start <= int(v["time"]) <= end
        ]

        for value in segment_values:
            t = int(value["time"])
            v = value["value"]

            edge_r = -shift_range
            edge_l = shift_range
            v = max(edge_r, min(edge_l, v))

            clips += f"""<keyframe>
                            <when>{t + video_in}</when>
                            <value>
                                <horiz>{v}</horiz>
                                <vert>0</vert>
                            </value>
                        </keyframe>
            """
        clips += part2
        clips += clip_links(i)
        clips += """
            </clipitem>
        """
    
    return clips

def build_audio_clips(segments, clip_data, video_in):
    left_clips = ""
    right_clips = ""

    for i, shot in enumerate(segments):
        start = shot[0].frame_num
        end = shot[1].frame_num
        clipindex = i + 1
        name = os.path.basename(clip_data['mp']['path'])

        common_links = clip_links(i)

        left_clips += f"""
                    <clipitem id="a{i}_L" premiereChannelType="stereo">
                        <name>{name}</name>
                        <enabled>TRUE</enabled>
                        <duration>{clip_data['dur']}</duration>
                        <start>{start}</start>
                        <end>{end}</end>
                        <in>{video_in + start}</in>
                        <out>{video_in + end}</out>
                        <rate>
                            <timebase>{clip_data['tb']}</timebase>
                            <ntsc>{clip_data['ntsc']}</ntsc>
                        </rate>
                        <file id="file-1"/>
                        <sourcetrack>
                            <mediatype>audio</mediatype>
                            <trackindex>1</trackindex>
                        </sourcetrack>
                        {common_links}
                    </clipitem>
        """

        right_clips += f"""
                    <clipitem id="a{i}_R" premiereChannelType="stereo">
                        <name>{name}</name>
                        <enabled>TRUE</enabled>
                        <duration>{clip_data['dur']}</duration>
                        <start>{start}</start>
                        <end>{end}</end>
                        <in>{video_in + start}</in>
                        <out>{video_in + end}</out>
                        <rate>
                            <timebase>{clip_data['tb']}</timebase>
                            <ntsc>{clip_data['ntsc']}</ntsc>
                        </rate>
                        <file id="file-1"/>
                        <sourcetrack>
                            <mediatype>audio</mediatype>
                            <trackindex>2</trackindex>
                        </sourcetrack>
                        {common_links}
                    </clipitem>
        """

    return f"""
                <track TL.SQTrackAudioKeyframeStyle="0"
                       TL.SQTrackShy="0"
                       TL.SQTrackExpandedHeight="41"
                       TL.SQTrackExpanded="0"
                       MZ.TrackTargeted="1"
                       PannerCurrentValue="0.5"
                       PannerIsInverted="true"
                       PannerStartKeyframe="-91445760000000000,0.5,0,0,0,0,0,0"
                       PannerName="Balance"
                       currentExplodedTrackIndex="0"
                       totalExplodedTrackCount="2"
                       premiereTrackType="Mono">
                    {left_clips}
                    <enabled>TRUE</enabled>
                    <locked>FALSE</locked>
                    <outputchannelindex>1</outputchannelindex>
                </track>

                <track TL.SQTrackAudioKeyframeStyle="0"
                       TL.SQTrackShy="0"
                       TL.SQTrackExpandedHeight="41"
                       TL.SQTrackExpanded="0"
                       MZ.TrackTargeted="1"
                       PannerCurrentValue="0.5"
                       PannerIsInverted="true"
                       PannerStartKeyframe="-91445760000000000,0.5,0,0,0,0,0,0"
                       PannerName="Balance"
                       currentExplodedTrackIndex="1"
                       totalExplodedTrackCount="2"
                       premiereTrackType="Mono">
                    {right_clips}
                    <enabled>TRUE</enabled>
                    <locked>FALSE</locked>
                    <outputchannelindex>2</outputchannelindex>
                </track>
    """

def build_sequence_xml(name, ratio, W, H, fps, segments, video_in, video_out, dur, media, values, scale, target_w=None):
    tb, ntsc = tb_for_fps(fps), ntsc_flag(fps)
    mp = media
    if target_w is None:
        target_w = W

    clip_data = {
        'ratio': ratio,
        'seq_w': W,
        'seq_h': H,
        'target_w': target_w,
        'mp': {
            'width': mp['width'],
            'height': mp['height'],
            'samplerate': mp['samplerate'],
            'channels': mp['channels'],
            'path': mp['path']
        },
        'dur': dur,
        'tb': tb,
        'ntsc': ntsc,
        'scale': scale
    }

    part1 = f"""<?xml version="1.0" encoding="UTF-8"?>
                <!DOCTYPE xmeml>
                <xmeml version="5">
                <project><name>{name}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}Z</name><children>
                    <sequence id="seq1">
                    <name>{name}</name>
                    <duration>{dur}</duration>
                    <rate><timebase>{tb}</timebase><ntsc>{ntsc}</ntsc></rate>
                    <timecode><rate><timebase>{tb}</timebase><ntsc>{ntsc}</ntsc></rate><string>00:00:00:00</string><frame>0</frame><displayformat>NDF</displayformat></timecode>
                    <media>
                        <video>
                        <format>
                            <samplecharacteristics>
                            <width>{W}</width>
                            <height>{H}</height>
                            <pixelaspectratio>square</pixelaspectratio>
                            <fielddominance>none</fielddominance>
                            <rate><timebase>{tb}</timebase><ntsc>{ntsc}</ntsc></rate>
                            </samplecharacteristics>
                        </format>
                        <track>
    """
    part2 = f"""</track>
                <track/><track/>
                </video>
                <audio>
                    <numOutputChannels>2</numOutputChannels>
                    <format>
                        <samplecharacteristics>
                            <depth>16</depth>
                            <samplerate>{mp['samplerate']}</samplerate>
                        </samplecharacteristics>
                    </format>
                    <outputs>
                        <group>
                            <index>1</index>
                            <numchannels>1</numchannels>
                            <downmix>0</downmix>
                            <channel>
                                <index>1</index>
                            </channel>
                        </group>
                        <group>
                            <index>2</index>
                            <numchannels>1</numchannels>
                            <downmix>0</downmix>
                            <channel>
                                <index>2</index>
                            </channel>
                        </group>
                    </outputs>
    """
    part3 = f"""
                </audio>
            </media>
            </sequence>
        </children></project>
        </xmeml>
    """
    

    return part1 + build_video_clips(segments, clip_data, values, video_in) + part2 + build_audio_clips(segments, clip_data, video_in) + part3

def write_xml(videoPath, name, ratio, seq_w, seq_h, fps, scene, video_in, video_out, dur, value, m, scale, target_w=None):
    xml = build_sequence_xml(
        name, ratio, seq_w, seq_h, fps, scene, video_in, video_out, dur, m, value, scale, target_w=target_w
    )
    open(f"{videoPath}/{name}.xml","w",encoding="utf-8").write(xml)

def get_premiere_xml_settings(ratio, frame_w, frame_h):
    if ratio == (9, 16):
        return {
            "seq_w": frame_h,
            "seq_h": frame_w,
            "target_w": min(int(frame_h * ratio[0] / ratio[1]), frame_w),
            "scale": 178,
        }

    return {
        "seq_w": min(int(frame_h * ratio[0] / ratio[1]), frame_w),
        "seq_h": frame_h,
        "target_w": min(int(frame_h * ratio[0] / ratio[1]), frame_w),
        "scale": 100,
    }


def pixel_to_premiere_horiz(x_center, src_w, target_w, scale=100):
    """
    Convert pixel x_center (in original video coordinates) to Premiere horiz offset.

    For XML output, target_w is the Premiere sequence width used for horizontal offsets.
    The shift range is scaled before being normalized by src_w.
    With a 1920x1080 source, the max edge is about 0.219 for 1:1 and 0.609 for 9:16 XML.
    The values below are signed: positive moves toward the left edge, negative toward the right edge.

    Sign convention:
    - v > 0: face is LEFT of center (crop shifted left to show left side of source)
    - v = 0: face centered
    - v < 0: face is RIGHT of center (crop shifted right to show right side of source)
    """
    return ((src_w / 2 - x_center) * (scale / 100)) / src_w

def compute_premiere_scenes(decisions, frame_w, target_w, scale=100):
    if not decisions:
        return []

    def smoothen_track(current, ref):
        ref_tracks = str(ref).split("-")
        current_tracks = str(current).split("-")

        return current_tracks[0] in ref_tracks or (len(current_tracks) > 1 and current_tracks[1] in ref_tracks)

    new_list = []

    first = decisions[0]
    last_track = first["target_track"]
    premiere_horiz = pixel_to_premiere_horiz(first["x_offset"], frame_w, target_w, scale)
    new_list.append({ "time": first["frame_idx"], "value": premiere_horiz })

    for i, dec in enumerate(decisions):
        if i == 0: continue

        if smoothen_track(dec["target_track"], last_track):
            last_track = dec["target_track"]
            continue

        premiere_horiz = pixel_to_premiere_horiz(dec["x_offset"], frame_w, target_w, scale)
        new_list.append({ "time": dec["frame_idx"], "value": premiere_horiz })
        last_track = dec["target_track"]

    premiere_horiz = pixel_to_premiere_horiz(decisions[-1]["x_offset"], frame_w, target_w, scale)
    new_list.append({ "time": decisions[-1]["frame_idx"], "value": premiere_horiz })
    return new_list






def compute_premiere_offsets_error_bounded(
    values,
    decisions,
    frame_w,
    target_w,
    scale=100,
    max_err_px=20.0,
    use_ema=True,
    ema_alpha=0.20,
):
    """
    Approach A (Error-bounded keyframe reduction):

    Goal:
    - Minimum keyframes
    - Smooth motion (linear interpolation between keyframes)
    - Do not lag (bounded by max_err_px against the per-frame target)

    How it works (per scene segment):
    1) Take the per-frame x_offset signal inside the scene.
    2) Optionally smooth it slightly (EMA) to remove jitter.
    3) Start with only two endpoints.
    4) Measure max deviation of the signal from the straight line between endpoints.
    5) If deviation > max_err_px, insert ONE keyframe at the worst frame and repeat recursively.
        This produces near-minimum keyframes for a given error tolerance.

    Notes:
    - We enforce your scene boundary behavior:
        * Add a keyframe at (next_scene_time - 1) using the last available decision offset.
        * Then append the next_scene marker (values entry) as-is.
    - We compute "keyframe values" from RAW offsets, even if smoothing is used for detection,
        to avoid introducing systematic lag from smoothing.

    Expected input shapes (based on your existing code):
    - values: list[dict] where each dict has at least {"time": int, "value": ...}
            (these are your scene markers / existing keyframes)
    - decisions: list[dict] where each dict has at least {"frame_idx": int, "x_offset": float}
    - pixel_to_premiere_horiz(px, frame_w, target_w) must exist in your codebase
    """

    if not values or not decisions:
        return values[:] if values else []

    decisions = sorted(decisions, key=lambda d: d["frame_idx"])

    dec_frames = [d["frame_idx"] for d in decisions]
    dec_x_raw  = [float(d["x_offset"]) for d in decisions]

    def get_raw_offset_at_or_before(frame_idx):
        lo, hi = 0, len(dec_frames) - 1
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if dec_frames[mid] <= frame_idx:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return dec_x_raw[best]

    def slice_decisions(t0, t1):
        lo, hi = 0, len(dec_frames)
        while lo < hi:
            mid = (lo + hi) // 2
            if dec_frames[mid] < t0:
                lo = mid + 1
            else:
                hi = mid
        start = lo

        lo, hi = 0, len(dec_frames)
        while lo < hi:
            mid = (lo + hi) // 2
            if dec_frames[mid] <= t1:
                lo = mid + 1
            else:
                hi = mid
        end = lo

        return dec_frames[start:end], dec_x_raw[start:end]

    def ema_smooth(x, alpha):
        if not x:
            return []
        out = [x[0]]
        for i in range(1, len(x)):
            out.append(alpha * x[i] + (1.0 - alpha) * out[i - 1])
        return out

    def simplify_error_bounded(t, x_for_error, max_err):
        """
        We keep endpoints by default, then recursively add points if linear interpolation
        deviates from x_for_error by more than max_err.
        """
        n = len(t)
        if n <= 2:
            return list(range(n))
        keep = set([0, n - 1])

        def recurse(i0, i1):
            t0, t1 = t[i0], t[i1]
            x0, x1 = x_for_error[i0], x_for_error[i1]

            if t1 == t0:
                return

            worst_i = None
            worst_err = 0.0

            for i in range(i0 + 1, i1):
                ti = t[i]
                u = (ti - t0) / float(t1 - t0)
                x_lin = x0 + u * (x1 - x0)
                err = abs(x_for_error[i] - x_lin)

                if err > worst_err:
                    worst_err = err
                    worst_i = i

            if worst_i is None or worst_err <= max_err:
                return

            keep.add(worst_i)
            recurse(i0, worst_i)
            recurse(worst_i, i1)

        recurse(0, n - 1)
        return sorted(keep)

    new_list = []
    new_list.append(values[0])

    for s in range(len(values) - 1):
        scene_start = int(values[s]["time"])
        next_scene_time = int(values[s + 1]["time"])
        scene_end = next_scene_time - 1

        t_seg, x_raw_seg = slice_decisions(scene_start, scene_end)

        if not t_seg:
            end_raw = get_raw_offset_at_or_before(scene_end)
            end_val = pixel_to_premiere_horiz(end_raw, frame_w, target_w, scale)
            new_list.append({"time": scene_end, "value": end_val})
            new_list.append(values[s + 1])
            continue

        x_for_error = ema_smooth(x_raw_seg, ema_alpha) if use_ema else x_raw_seg

        if t_seg[0] != scene_start:
            t_seg.insert(0, scene_start)
            x_raw_seg.insert(0, get_raw_offset_at_or_before(scene_start))

        if t_seg[-1] != scene_end:
            t_seg.append(scene_end)
            x_raw_seg.append(get_raw_offset_at_or_before(scene_end))

        x_for_error = ema_smooth(x_raw_seg, ema_alpha) if use_ema else x_raw_seg

        keep_idx = simplify_error_bounded(t_seg, x_for_error, max_err_px)

        for idx in keep_idx:
            ti = t_seg[idx]
            if ti <= scene_start or ti >= scene_end:
                continue
            raw = x_raw_seg[idx]
            premiere_horiz = pixel_to_premiere_horiz(raw, frame_w, target_w, scale)
            new_list.append({"time": int(ti), "value": premiere_horiz})

        end_raw = get_raw_offset_at_or_before(scene_end)
        end_val = pixel_to_premiere_horiz(end_raw, frame_w, target_w, scale)
        new_list.append({"time": scene_end, "value": end_val})
        new_list.append(values[s + 1])

    new_list.sort(key=lambda x: int(x["time"]))
    return new_list