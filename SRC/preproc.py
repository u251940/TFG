import cv2
from pathlib import Path


def extract_frames(video, keep_fps, out_dir, start=0, max_frames=None, width=1280):
    """Save frames sampled at ~keep_fps, resized to `width`. Returns saved paths."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps:  # 0 or NaN
            raise ValueError(f"Invalid FPS reported for {video}: {fps}")

        step = max(1, round(fps / keep_fps))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"frames: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} | fps: {fps:.2f} | "
            f"size: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} | step: {step}"
        )

        saved = []
        idx = 0
        while max_frames is None or len(saved) < max_frames:
            if not cap.grab():          # end of video (or read error)
                break
            if idx >= start and (idx - start) % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    print(f"could not decode frame {idx}")
                else:
                    h, w = frame.shape[:2]
                    if w != width:
                        frame = cv2.resize(
                            frame, (width, round(h * width / w)),
                            interpolation=cv2.INTER_AREA,
                        )
                    path = out_dir / f"frame_{len(saved):04d}.jpg"
                    if not cv2.imwrite(str(path), frame):
                        raise IOError(f"Failed to write {path}")
                    saved.append(path)
            idx += 1
        return saved
    finally:
        cap.release()