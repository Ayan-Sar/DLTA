"""
Tanks and Temples Preprocessing Script.

Usage:
    python scripts/preprocess_tanksandtemples.py --root data/tanksandtemples
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Preprocess Tanks and Temples")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--output", type=str, default="data/tnt_processed")
    args = parser.parse_args()
    
    root = Path(args.root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    
    scenes = [
        "Barn", "Caterpillar", "Church", "Courthouse", "Ignatius",
        "Meetingroom", "Truck", "Family", "Francis", "Horse",
        "Lighthouse", "M60", "Panther", "Playground", "Train",
    ]
    
    print(f"Processing Tanks and Temples scenes...")
    for scene in scenes:
        scene_dir = root / scene
        if not scene_dir.exists():
            print(f"  Skipping {scene}: not found")
            continue
        
        out_scene = output / scene
        out_scene.mkdir(exist_ok=True)
        
        print(f"  Processing {scene}...")
        # Image preparation, COLMAP poses, depth initialization
        # Similar structure to DTU preprocessing
    
    print("Done!")


if __name__ == "__main__":
    main()
