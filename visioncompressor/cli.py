import argparse
import cv2
import sys
from visioncompressor.core.reconstructor import (
    process_pframe,
    process_all_frames,
    create_video_from_reconstructed,
)


def main():
    parser = argparse.ArgumentParser(
        description="VisionCompressor - Block-matching image/video compression"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    single_parser = subparsers.add_parser(
        "single", help="Compress a single frame pair"
    )
    single_parser.add_argument("source", help="Path to source image")
    single_parser.add_argument("target", help="Path to target image")
    single_parser.add_argument(
        "--output", "-o", default="output", help="Output directory"
    )
    single_parser.add_argument(
        "--block-size", type=int, default=16, help="Block size (default: 16)"
    )
    single_parser.add_argument(
        "--threshold", type=int, default=24, help="MSE threshold (default: 24)"
    )
    single_parser.add_argument(
        "--mode",
        choices=["ycbcr", "bgr", "y_only"],
        default="ycbcr",
        help="Processing mode (default: ycbcr)",
    )

    batch_parser = subparsers.add_parser(
        "batch", help="Process a folder of frames"
    )
    batch_parser.add_argument("input_folder", help="Input folder with frames")
    batch_parser.add_argument(
        "--output", "-o", default="output", help="Output directory"
    )
    batch_parser.add_argument(
        "--block-size", type=int, default=16, help="Block size (default: 16)"
    )
    batch_parser.add_argument(
        "--threshold", type=int, default=24, help="MSE threshold (default: 24)"
    )
    batch_parser.add_argument(
        "--mode",
        choices=["ycbcr", "bgr", "y_only"],
        default="ycbcr",
        help="Processing mode (default: ycbcr)",
    )

    video_parser = subparsers.add_parser(
        "video", help="Create video from reconstructed frames"
    )
    video_parser.add_argument(
        "reconstructed_folder", help="Folder with reconstructed frames"
    )
    video_parser.add_argument(
        "--output", "-o", default="reconstructed_video.avi", help="Output video path"
    )
    video_parser.add_argument(
        "--fps", type=int, default=30, help="Frames per second (default: 30)"
    )

    args = parser.parse_args()

    if args.command == "single":
        source = cv2.imread(args.source)
        target = cv2.imread(args.target)
        if source is None or target is None:
            print("Error: Could not read one or both images")
            sys.exit(1)
        reconstructed, residual = process_pframe(
            source,
            target,
            threshold=args.threshold,
            block_size=args.block_size,
            mode=args.mode,
        )
        cv2.imwrite(f"{args.output}/reconstructed.png", reconstructed)
        print(f"Done. Output saved to {args.output}/")

    elif args.command == "batch":
        process_all_frames(
            args.input_folder,
            args.output,
            threshold=args.threshold,
            block_size=args.block_size,
            mode=args.mode,
        )
        print(f"Done. Output saved to {args.output}/")

    elif args.command == "video":
        create_video_from_reconstructed(
            args.reconstructed_folder, args.output, fps=args.fps
        )
