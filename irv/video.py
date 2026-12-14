"""Episode videos that open everywhere (H.264 / yuv420p mp4), with whatever the Isaac python has.

imageio's own mp4 writer needs the imageio-ffmpeg plugin; without it `mimsave(.mp4)` fails after leaving a ~1 kB file.
Here: an ffmpeg binary (imageio-ffmpeg's or the system's) through a pipe, else PyAV, else OpenCV; if none works, an
animated GIF (Pillow) so the motion can still be watched. A failed attempt never leaves a broken file behind."""
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np


def _even(frames):
    """H.264 + yuv420p needs even width and height (the side-by-side video can be odd): pad by one pixel."""
    out = []
    for f in frames:
        f = np.asarray(f)
        if f.ndim == 2:
            f = np.repeat(f[..., None], 3, -1)
        f = np.ascontiguousarray(f[..., :3].astype(np.uint8, copy=False))
        h, w = f.shape[:2]
        if h % 2 or w % 2:
            f = np.pad(f, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
        out.append(f)
    return out


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def _ffmpeg(path, frames, fps):
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg 없음")
    h, w = frames[0].shape[:2]
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23",
           "-movflags", "+faststart", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
    except BrokenPipeError:
        pass
    err = p.stderr.read().decode("utf-8", "replace")
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg: {err.strip()[-300:]}")


def _pyav(path, frames, fps):
    import av
    h, w = frames[0].shape[:2]
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264" if "libx264" in av.codecs_available else "h264", rate=int(fps))
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        for f in frames:
            for pkt in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _opencv(path, frames, fps):
    import cv2
    h, w = frames[0].shape[:2]
    for cc in ("avc1", "mp4v"):         # avc1 plays in browsers; mp4v at least in VLC / desktop players
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*cc), float(fps), (w, h))
        if vw.isOpened():
            for f in frames:
                vw.write(f[..., ::-1])
            vw.release()
            if Path(path).is_file() and Path(path).stat().st_size > 2048:
                return
        vw.release()
    raise RuntimeError("OpenCV VideoWriter 실패")


def _gif(path, frames, fps):
    from PIL import Image
    step = max(1, len(frames) // 300)                 # keep GIFs a sane size
    ims = [Image.fromarray(f) for f in frames[::step]]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 * step / max(1, fps)), loop=0)


def write_video(path, frames, fps):
    """Write `frames` (H, W, 3 uint8) to `path` (.mp4). Returns (written file name or None, how / why)."""
    path = Path(path)
    if not frames:
        return None, "프레임 없음"
    frames = _even(frames)
    fps = max(1, int(round(fps)))
    errors = []
    for name, fn in (("ffmpeg", _ffmpeg), ("pyav", _pyav), ("opencv", _opencv)):
        try:
            fn(path, frames, fps)
            if path.is_file() and path.stat().st_size > 2048:
                return path.name, name
            errors.append(f"{name}: 빈 파일")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {type(e).__name__}: {e}"[:200])
        if path.exists():
            os.remove(path)
    gif = path.with_suffix(".gif")
    try:
        _gif(gif, frames, fps)
        return gif.name, "gif (mp4 인코더 없음: " + " / ".join(errors) + ")"
    except Exception as e:  # noqa: BLE001
        if gif.exists():
            os.remove(gif)
        errors.append(f"gif: {e}")
    return None, " / ".join(errors)
