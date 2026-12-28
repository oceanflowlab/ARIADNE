"""Check RGB-D assets, calibration, object IDs and evaluation inputs."""

import argparse
from pathlib import Path

from grounding.data import preflight
from grounding.recorder import Recorder


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared-experiment", type=Path, required=True)
    cli.add_argument("--scans", type=Path, required=True, help="Parent of ScanNet scene directories")
    cli.add_argument(
        "--frames", type=Path, required=True, help="Parent of extracted RGB-D scene directories"
    )
    cli.add_argument(
        "--mask3d", type=Path, help="Per-scene Mask3D NPZ directory (ScanRefer only)"
    )
    cli.add_argument(
        "--render-poses",
        type=Path,
        help="Optional separate SeqVLM posed_images_20frame root for camera search",
    )
    args = cli.parse_args()
    report = preflight(args.prepared_experiment, args.scans, args.frames, args.mask3d, args.render_poses)
    Recorder(args.prepared_experiment).save("manifest.json", report)
    print("Manifest:", args.prepared_experiment / "manifest.json")


if __name__ == "__main__":
    main()
