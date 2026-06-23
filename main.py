"""
Hawk Vision — Face Recognition Entry Point
============================================
Command-line interface to:
  1. Build / rebuild the face embedding database
  2. Run live recognition on a camera / RTSP stream
  3. Run recognition on a single image file
  4. List all registered identities

Usage examples
--------------
  # Build the database from registered_faces/ folder
  python main.py --build-db

  # Live camera (default camera 0)
  python main.py --camera

  # Live RTSP stream
  python main.py --camera --source rtsp://192.168.1.10/stream

  # Single image test
  python main.py --image path/to/photo.jpg

  # List registered identities
  python main.py --list
"""

import argparse
import json
import logging
import sys

import cv2

import config
from pipeline   import FaceRecognitionPipeline
from camera     import CameraRunner
from visualiser import Visualiser

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)
log = logging.getLogger("HawkVision.Main")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Hawk Vision — SCRFD + ArcFace Face Recognition",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--build-db", action="store_true",
        help="Scan registered_faces/ and build the embedding database",
    )
    mode.add_argument(
        "--camera", action="store_true",
        help="Run live face recognition on a camera or RTSP stream",
    )
    mode.add_argument(
        "--image", metavar="PATH",
        help="Run recognition on a single image file",
    )
    mode.add_argument(
        "--list", action="store_true",
        help="List all registered identities in the database",
    )

    parser.add_argument(
        "--source", default=config.CAMERA_ID,
        help="Camera index (int) or RTSP URL  [default: %(default)s]",
    )
    parser.add_argument(
        "--registered-dir", default=config.REGISTERED_FACES_DIR,
        metavar="DIR",
        help="Root folder of registered face images  [default: %(default)s]",
    )
    parser.add_argument(
        "--db-path", default=config.DB_PATH,
        metavar="FILE",
        help="Path to the embedding database file  [default: %(default)s]",
    )
    parser.add_argument(
        "--threshold", type=float, default=config.SIMILARITY_THRESHOLD,
        metavar="FLOAT",
        help="Cosine similarity threshold (0-1)  [default: %(default)s]",
    )
    parser.add_argument(
        "--force-rebuild", action="store_true",
        help="Force full database rebuild even if one already exists",
    )
    parser.add_argument(
        "--no-window", action="store_true",
        help="Disable the preview window (headless mode)",
    )
    parser.add_argument(
        "--emit-json", action="store_true",
        help="Print JSON results to stdout (for Dashboard API integration)",
    )
    parser.add_argument(
        "--frame-skip", type=int, default=config.FRAME_SKIP,
        metavar="N",
        help="Process every N-th frame  [default: %(default)s]",
    )
    parser.add_argument(
        "--output-image", metavar="PATH",
        help="Save annotated output image to this path (--image mode only)",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def cmd_build_db(args, pipeline: FaceRecognitionPipeline):
    log.info("Building face embedding database from '%s'…", args.registered_dir)
    pipeline.build_database(force=args.force_rebuild)
    log.info("Done. Database saved to '%s'.", args.db_path)


def cmd_camera(args, pipeline: FaceRecognitionPipeline):
    # Convert source to int if it looks like a digit
    source = args.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    runner = CameraRunner(
        pipeline        = pipeline,
        camera_id       = source,
        frame_skip      = args.frame_skip,
        show_window     = not args.no_window,
        emit_json       = args.emit_json,
    )
    runner.run()


def cmd_image(args, pipeline: FaceRecognitionPipeline):
    img = cv2.imread(args.image)
    if img is None:
        log.error("Cannot read image: %s", args.image)
        sys.exit(1)

    result = pipeline.process_frame(img, frame_id=0)

    # Print structured result
    print(json.dumps(result.to_dict(), indent=2))

    # Annotate and save / show
    vis = Visualiser()
    annotated = vis.draw(img, result)

    out_path = args.output_image or ("result_" + args.image.split("/")[-1])
    cv2.imwrite(out_path, annotated)
    log.info("Annotated image saved → %s", out_path)

    if not args.no_window:
        cv2.imshow("Hawk Vision — Result", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def cmd_list(pipeline: FaceRecognitionPipeline):
    identities = pipeline.db.list_identities()
    if not identities:
        print("No identities registered yet. Run --build-db first.")
    else:
        print(f"\nRegistered identities ({len(identities)}):\n")
        for name in identities:
            count = len(pipeline.db._store[name])
            print(f"  • {name:<30} ({count} embedding{'s' if count != 1 else ''})")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    pipeline = FaceRecognitionPipeline(
        db_path              = args.db_path,
        registered_faces_dir = args.registered_dir,
        similarity_threshold = args.threshold,
    )

    if args.build_db:
        cmd_build_db(args, pipeline)
    elif args.camera:
        cmd_camera(args, pipeline)
    elif args.image:
        cmd_image(args, pipeline)
    elif args.list:
        cmd_list(pipeline)


if __name__ == "__main__":
    main()
