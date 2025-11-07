import sys
import time
import logging
from pathlib import Path
from typing import Optional, Union, TYPE_CHECKING, Any

import argparse

# Lazy imports to avoid long startup delay before we print anything
cv2: Optional[Any] = None      # will import in ensure_deps()
YOLO: Optional[Any] = None     # will import in ensure_deps()
np: Optional[Any] = None       # will import in ensure_deps()

# Safe type alias for static analyzers (Pylance) without requiring runtime import
if TYPE_CHECKING:
    from ultralytics import YOLO as YOLOType  # type: ignore
else:
    YOLOType = Any

WINDOW_NAME = "Detections"


def setup_logging(verbose: bool) -> None:
    """Configure logging based on the --verbose flag."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


logger = logging.getLogger("yolo_app")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time object detection with YOLOv8 (Ultralytics)",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Input source: webcam index (e.g., 0), image path, or video/stream URL",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLOv8 model weights (e.g., yolov8n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (0–1)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device string for inference (e.g., 'cpu', 'cuda:0'). Default auto",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display a window with detections",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save annotated output (image or video)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output file path for --save. Defaults based on source",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=0,
        help="Target output FPS when saving webcam/video (0 = source FPS value)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed startup and progress logs",
    )
    return parser.parse_args()


def is_image(path: Union[str, Path]) -> bool:
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
    return Path(path).suffix.lower() in img_exts


def is_video(path: Union[str, Path]) -> bool:
    vid_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
    return Path(path).suffix.lower() in vid_exts


def ensure_deps(verbose: bool = False) -> None:
    """
    Lazily import heavy dependencies (cv2, ultralytics, numpy).
    Logging is controlled via logging level; 'verbose' is kept for API compatibility.
    """
    global cv2, YOLO, np

    logger.debug("Checking dependencies...")

    # Import OpenCV
    if cv2 is None:
        try:
            logger.debug("Importing OpenCV (cv2)...")
            import cv2 as _cv2  # type: ignore
            cv2 = _cv2
        except Exception as e:
            logger.error(
                "Missing dependency: opencv-python. "
                "Install with: python -m pip install opencv-python\n"
                "Note: On Windows, prefer Python 3.10–3.12 for prebuilt wheels."
            )
            raise SystemExit(1) from e

    # Import YOLO (Ultralytics)
    if YOLO is None:
        try:
            logger.debug("Importing Ultralytics (YOLO)... This may take a moment.")
            from ultralytics import YOLO as _YOLO  # type: ignore
            YOLO = _YOLO
        except Exception as e:
            logger.error(
                "Missing dependency: ultralytics. "
                "Install with: python -m pip install ultralytics\n"
                "Note: On Windows, prefer Python 3.10–3.12 for prebuilt wheels."
            )
            raise SystemExit(1) from e

    # Import NumPy (used for counting class IDs)
    if np is None:
        try:
            logger.debug("Importing NumPy...")
            import numpy as _np  # type: ignore
            np = _np
        except Exception as e:
            logger.error(
                "Missing dependency: numpy. "
                "Install with: python -m pip install numpy"
            )
            raise SystemExit(1) from e


def open_video_writer(
    path: str,
    width: int,
    height: int,
    fps: float,
    fourcc: str = "mp4v",
) -> Any:
    if cv2 is None:
        raise RuntimeError("cv2 is not initialized. Call ensure_deps() first.")
    fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
    return cv2.VideoWriter(path, fourcc_code, fps, (width, height))


def annotate_counts(frame: Any, result: Any) -> None:
    """Overlay per-class object counts in the top-left corner."""
    if cv2 is None or np is None:
        return

    names = result.names
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return

    cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
    unique, counts = np.unique(cls_ids, return_counts=True)
    y = 24
    for cid, cnt in zip(unique, counts):
        label = names.get(int(cid), str(cid)) if isinstance(names, dict) else str(cid)
        text = f"{label}: {int(cnt)}"
        cv2.putText(
            frame,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        y += 20


def run_on_image(
    model: YOLOType,
    src_path: str,
    conf: float,
    imgsz: int,
    device: Optional[str],
    show: bool,
    save: bool,
    out_path: Optional[str],
    verbose: bool = False,
) -> None:
    logger.debug("Loading image: %s", src_path)
    assert cv2 is not None

    img = cv2.imread(src_path)
    if img is None:
        logger.error("Failed to read image: %s", src_path)
        raise SystemExit(2)

    logger.debug(
        "Running inference (conf=%.3f, imgsz=%d, device=%s)...",
        conf,
        imgsz,
        device or "auto",
    )

    results = model.predict(img, conf=conf, imgsz=imgsz, device=device, verbose=verbose)
    result = results[0]
    annotated = result.plot()
    annotate_counts(annotated, result)

    if save:
        if out_path is None:
            p = Path(src_path)
            out_path = str(p.with_name(p.stem + "_det" + p.suffix))
        ok = cv2.imwrite(out_path, annotated)
        if not ok:
            logger.error("Failed to save output to: %s", out_path)
        else:
            logger.info("Saved: %s", out_path)

    if show:
        logger.debug("Showing window. Press 'q' or ESC to close.")
        try:
            cv2.imshow(WINDOW_NAME, annotated)
            cv2.waitKey(0)
        finally:
            cv2.destroyAllWindows()


def run_on_stream(
    model: YOLOType,
    source: Union[int, str],
    conf: float,
    imgsz: int,
    device: Optional[str],
    show: bool,
    save: bool,
    out_path: Optional[str],
    target_fps: int,
    verbose: bool = False,
) -> None:
    assert cv2 is not None

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Failed to open source: %s", source)
        raise SystemExit(3)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_fps = float(target_fps) if target_fps and target_fps > 0 else (
        src_fps if src_fps > 0 else 30.0
    )

    src_desc = f"webcam({source})" if isinstance(source, int) else str(source)
    logger.debug(
        "Opened source: %s %dx%d @ %.1f fps",
        src_desc,
        width,
        height,
        src_fps,
    )

    writer: Optional[Any] = None
    if save:
        if out_path is None:
            ts = int(time.time())
            out_path = f"detections_{ts}.mp4"
        writer = open_video_writer(out_path, width, height, out_fps)
        if not writer or not writer.isOpened():
            logger.error("Failed to open writer: %s", out_path)
            writer = None
        else:
            logger.info("Saving to: %s @ %.1f FPS (container value)", out_path, out_fps)

    prev_log_time = time.time()
    if show:
        logger.debug("Showing window. Press 'q' or ESC to quit.")
    else:
        logger.debug("Processing stream without display. Press CTRL+C to stop.")

    try:
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.time()
            results = model.predict(
                frame,
                conf=conf,
                imgsz=imgsz,
                device=device,
                verbose=False,
            )
            result = results[0]
            annotated = result.plot()

            # FPS overlay (inference FPS, not necessarily out_fps)
            dt = time.time() - t0
            fps = 1.0 / dt if dt > 0 else 0.0
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            annotate_counts(annotated, result)

            if show:
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

            if writer is not None:
                writer.write(annotated)

            frames += 1
            if verbose:
                now = time.time()
                if now - prev_log_time >= 2.0:
                    logger.debug(
                        "Processed %d frames | ~%.1f fps",
                        frames,
                        fps,
                    )
                    prev_log_time = now

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()

    # Configure logging first so everything after this point is logged nicely
    setup_logging(args.verbose)

    # Always print a startup line so users see immediate activity
    logger.info("Starting object detection app...")

    # Load dependencies with progress messages (controlled by logging level)
    ensure_deps(args.verbose)

    # Resolve source type (webcam index vs path/URL)
    source_arg = args.source
    source: Union[int, str]

    if isinstance(source_arg, str):
        path_candidate = Path(source_arg)
        # Treat numeric strings as webcam indices only if no file with that name exists
        if source_arg.isdigit() and not path_candidate.exists():
            source = int(source_arg)
        else:
            source = source_arg
    else:
        source = source_arg

    # Load model (downloads weights on first use if needed)
    try:
        logger.info("Loading model: %s", args.model)
        if args.device:
            logger.info("Target device: %s", args.device)
        else:
            logger.info("Device: auto (use --device cpu to avoid GPU issues)")
        logger.info("If first run, weights may download; this can take a minute.")
        assert YOLO is not None
        model = YOLO(args.model)
    except Exception as e:
        logger.error("Failed to load model '%s': %s", args.model, e)
        raise SystemExit(4) from e

    # Route by input type
    if isinstance(source, int):
        # Webcam index
        run_on_stream(
            model,
            source,
            args.conf,
            args.imgsz,
            args.device,
            args.show,
            args.save,
            args.out,
            args.fps,
            args.verbose,
        )
        return

    # Non-integer source: could be path or a stream URL
    p = Path(str(source))
    if p.exists():
        # File path
        if is_image(p):
            run_on_image(
                model,
                str(p),
                args.conf,
                args.imgsz,
                args.device,
                args.show,
                args.save,
                args.out,
                args.verbose,
            )
        elif is_video(p):
            run_on_stream(
                model,
                str(p),
                args.conf,
                args.imgsz,
                args.device,
                args.show,
                args.save,
                args.out,
                args.fps,
                args.verbose,
            )
        else:
            logger.info(
                "Source path exists but extension is not a known image/video; "
                "trying to open as a generic video stream."
            )
            run_on_stream(
                model,
                str(p),
                args.conf,
                args.imgsz,
                args.device,
                args.show,
                args.save,
                args.out,
                args.fps,
                args.verbose,
            )
    else:
        # Not a file – treat as a generic capture source (e.g. RTSP/HTTP URL)
        logger.info(
            "Source does not exist as a file; trying to open as a video/stream: %s",
            source,
        )
        run_on_stream(
            model,
            str(source),
            args.conf,
            args.imgsz,
            args.device,
            args.show,
            args.save,
            args.out,
            args.fps,
            args.verbose,
        )


if __name__ == "__main__":
    main()
