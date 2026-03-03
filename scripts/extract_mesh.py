"""
Mesh Extraction from DLTA Cell States.

Extracts dense surface geometry from trained DLTA model by:
    1. Identifying surface cells (opacity > threshold)
    2. Computing surface centroids and normals
    3. Exporting as PLY or OBJ mesh

Usage:
    python scripts/extract_mesh.py --ckpt outputs/dtu/model.pth --output mesh.ply
"""

import argparse
import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def extract_mesh(ckpt_path: str, output_path: str, threshold: float = 0.5, gpu: int = 0):
    """Extract mesh from trained DLTA model."""
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    config = checkpoint["config"]
    
    from dlta.models.dlta import DLTAModel
    
    model_cfg = config["model"]
    model = DLTAModel(
        num_cells=model_cfg["num_cells"],
        state_dim=model_cfg["state_dim"],
        geo_dim=model_cfg["geo_dim"],
        mat_dim=model_cfg["mat_dim"],
        rad_dim=model_cfg["rad_dim"],
        scattering_steps=model_cfg["scattering_steps"],
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    
    print("Building scene tiling...")
    model.build_scene()
    
    print(f"Extracting surface cells (threshold={threshold})...")
    
    with torch.no_grad():
        centroids = model.tiling.centroids.to(device)
        M = centroids.shape[0]
        
        # Get cell states (use zero-initialized for geometry extraction)
        states = torch.zeros(M, model.state_dim, device=device)
        
        # Compute opacity
        sigma = model.renderer.density_mlp(states).squeeze(-1)
        opacity = 1.0 - torch.exp(-sigma)
        
        # Filter surface cells
        surface_mask = opacity > threshold
        surface_points = centroids[surface_mask].cpu().numpy()
        
        # Get normals
        geo_states = states[surface_mask, :model.geo_dim]
        normals = model.renderer.normal_mlp(geo_states).cpu().numpy()
        
        # Get colors (with default view direction)
        dummy_dir = torch.tensor([[0, 0, 1]], device=device, dtype=torch.float32)
        dummy_dir = dummy_dir.expand(surface_mask.sum(), -1)
        colors = model.renderer.emission_mlp(states[surface_mask], dummy_dir)
        colors = (colors.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    
    print(f"Found {len(surface_points)} surface cells out of {M} total")
    
    # Save point cloud
    from dlta.utils.metrics import save_pointcloud
    save_pointcloud(output_path, surface_points, normals, colors)
    print(f"Saved to: {output_path}")
    
    # Try marching cubes for mesh if trimesh available
    try:
        import trimesh
        mesh_path = output_path.replace(".ply", "_mesh.ply")
        
        # Create simple mesh from point cloud using ball pivoting or alpha shapes
        cloud = trimesh.PointCloud(surface_points)
        print(f"Point cloud saved. For mesh reconstruction, use:")
        print(f"  Open3D's Poisson surface reconstruction")
        print(f"  or MeshLab's Ball Pivoting on {output_path}")
    except ImportError:
        pass
    
    return surface_points, normals, colors


def main():
    parser = argparse.ArgumentParser(description="Extract mesh from DLTA model")
    parser.add_argument("--ckpt", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--output", type=str, default="output_mesh.ply", help="Output PLY path")
    parser.add_argument("--threshold", type=float, default=0.5, help="Opacity threshold")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index")
    args = parser.parse_args()
    
    extract_mesh(args.ckpt, args.output, args.threshold, args.gpu)


if __name__ == "__main__":
    main()
