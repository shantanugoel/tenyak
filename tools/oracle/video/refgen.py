"""Reference data for the video pipeline (`videoproc.rs` + `video.rs`).

Run with the video venv (torchvision + torchcodec on top of the oracle venv):

    refdata/venv-video/bin/python tools/oracle/video/refgen.py

1. Encodes a small corpus of test clips with ffmpeg into `refdata/video/`
   (only those missing): several codecs, pixel formats, frame rates, sizes,
   B-frames, an odd sampled frame count, a clip below the minimum pixel count.
2. For each case runs the checkpoint's own processing path -- transformers'
   `Qwen3VLVideoProcessor` (what `video_preprocessor_config.json` names, loaded
   with `AutoVideoProcessor`) for decoding, sampling, resizing and patchifying,
   and the checkpoint's vendored `Qwen4VLProcessor.replace_video_token` for the
   prompt text -- and writes, into `refdata/video/ref/`:

   | file | what |
   |---|---|
   | `<case>.json` | options, sampled indices, metadata, grid, the replacement text |
   | `<case>.pv.f32` | `pixel_values_videos`, raw little-endian f32 |
   | `<case>.frames.u8` | torchcodec's decode of the sampled frames, (N, H, W, 3) |

`cap_pixels_per_frame=True` (qwen-vl-utils' per-frame cap, which transformers
says becomes the default) is what the server does, so it is what is recorded.
"""

import json
import os
import subprocess
import sys
import types
import importlib

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MODEL = os.path.join(ROOT, "models", "qwen4-35b-a3b")
VID = os.path.join(ROOT, "refdata", "video")
OUT = os.path.join(VID, "ref")

# name -> ffmpeg arguments after `-y` (output path appended)
CLIPS = {
    # the original clip: H.264 yuv420p, 24 fps, B-frames
    "testsrc2-640x360-24fps-5s.mp4": ["-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=5",
                                      "-c:v", "libx264", "-pix_fmt", "yuv420p"],
    # 1080p NTSC rate: downscaled by the per-frame cap (antialiased bicubic)
    "testsrc2-1920x1080-ntsc-12s.mp4": ["-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30000/1001:duration=12",
                                        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
    # portrait, MPEG-4 part 2, 30 fps for 2.5 s: 75 frames -> 5 sampled (odd: padded)
    "mandelbrot-360x640-30fps-2.5s.mp4": ["-f", "lavfi", "-i", "mandelbrot=size=360x640:rate=30",
                                          "-t", "2.5", "-c:v", "mpeg4", "-q:v", "3", "-pix_fmt", "yuv420p"],
    # VP9 in WebM, odd size, 10 fps for 1.3 s: 13 frames -> min_frames 4
    "testsrc-202x118-10fps.webm": ["-f", "lavfi", "-i", "testsrc=size=202x118:rate=10:duration=1.3",
                                   "-c:v", "libvpx-vp9", "-b:v", "200k", "-pix_fmt", "yuv420p"],
    # tiny: below the minimum pixel count, so upscaled
    "smptebars-64x48-5fps.mp4": ["-f", "lavfi", "-i", "smptebars=size=64x48:rate=5:duration=1",
                                 "-c:v", "libx264", "-pix_fmt", "yuv420p"],
    # 4:4:4 chroma, H.264 High 4:4:4
    "rgbtestsrc-320x240-yuv444.mp4": ["-f", "lavfi", "-i", "rgbtestsrc=size=320x240:rate=25:duration=2",
                                      "-c:v", "libx264", "-pix_fmt", "yuv444p"],
    # HEVC with a non-zero start time
    "testsrc2-480x270-hevc-offset.mp4": ["-f", "lavfi", "-i", "testsrc2=size=480x270:rate=25:duration=3",
                                         "-c:v", "libx265", "-x265-params", "log-level=error",
                                         "-pix_fmt", "yuv420p", "-output_ts_offset", "1.5"],
}

# case name -> (clip, processor kwargs)
CASES = {
    "testsrc2-default": ("testsrc2-640x360-24fps-5s.mp4", {}),
    "testsrc2-fps1": ("testsrc2-640x360-24fps-5s.mp4", {"fps": 1}),
    "testsrc2-nf8": ("testsrc2-640x360-24fps-5s.mp4", {"num_frames": 8}),
    "testsrc2-nf7": ("testsrc2-640x360-24fps-5s.mp4", {"num_frames": 7}),
    "1080p-default": ("testsrc2-1920x1080-ntsc-12s.mp4", {}),
    "1080p-fps0.5": ("testsrc2-1920x1080-ntsc-12s.mp4", {"fps": 0.5}),
    "portrait-mpeg4": ("mandelbrot-360x640-30fps-2.5s.mp4", {}),
    "vp9-odd": ("testsrc-202x118-10fps.webm", {}),
    "tiny-upscale": ("smptebars-64x48-5fps.mp4", {}),
    "yuv444": ("rgbtestsrc-320x240-yuv444.mp4", {}),
    "hevc-offset": ("testsrc2-480x270-hevc-offset.mp4", {}),
}


def encode():
    os.makedirs(VID, exist_ok=True)
    for name, args in CLIPS.items():
        path = os.path.join(VID, name)
        if os.path.exists(path):
            continue
        cmd = ["ffmpeg", "-v", "error", "-y"] + args + [path]
        print("encoding", name)
        subprocess.run(cmd, check=True)


def vendored_processor():
    pkg = types.ModuleType("qwen4_ckpt")
    pkg.__path__ = [MODEL]
    sys.modules["qwen4_ckpt"] = pkg
    return importlib.import_module("qwen4_ckpt.processing_qwen4").Qwen4VLProcessor


def main():
    encode()
    os.makedirs(OUT, exist_ok=True)
    from transformers import AutoVideoProcessor
    from torchcodec.decoders import VideoDecoder

    vp = AutoVideoProcessor.from_pretrained(MODEL)
    assert type(vp).__name__ == "Qwen3VLVideoProcessor", type(vp).__name__
    Proc = vendored_processor()

    class Fake:  # just the attributes replace_video_token reads
        video_processor = vp
        vision_start_token = "<|vision_start|>"
        vision_end_token = "<|vision_end|>"
        video_token = "<|video_pad|>"

    fake = Fake()
    fake._calculate_timestamps = types.MethodType(Proc._calculate_timestamps, fake)

    for case, (clip, kw) in CASES.items():
        path = os.path.join(VID, clip)
        call = dict(kw)
        if "num_frames" in call:
            call["fps"] = None  # HF refuses both
        out = vp(videos=[path], return_metadata=True, return_tensors="pt",
                 cap_pixels_per_frame=True, **call)
        pv = out["pixel_values_videos"].to(torch.float32).contiguous().numpy()
        grid = [int(x) for x in out["video_grid_thw"][0]]
        md = out["video_metadata"][0]
        text = Proc.replace_video_token(fake, out, 0)
        idx = [int(i) for i in md.frames_indices]

        dec = VideoDecoder(path, seek_mode="exact", device="cpu")
        frames = dec.get_frames_at(indices=idx).data.permute(0, 2, 3, 1).contiguous().numpy()
        meta = {
            "case": case,
            "video": clip,
            "options": kw,
            "indices": idx,
            "fps": float(md.fps),
            "total_frames": int(md.total_num_frames),
            "width": int(md.width),
            "height": int(md.height),
            "grid": grid,
            "pv_shape": list(pv.shape),
            "frames_shape": list(frames.shape),
            "replacement": text,
            "transformers": __import__("transformers").__version__,
        }
        pv.astype("<f4").tofile(os.path.join(OUT, case + ".pv.f32"))
        frames.astype(np.uint8).tofile(os.path.join(OUT, case + ".frames.u8"))
        with open(os.path.join(OUT, case + ".json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"{case}: {md.total_num_frames} frames @ {md.fps:.4f}, indices {idx}, grid {grid}")


if __name__ == "__main__":
    main()
