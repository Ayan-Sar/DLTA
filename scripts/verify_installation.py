"""
DLTA Installation Verification Script.

Validates that all modules load correctly, the model can be instantiated,
and a synthetic forward pass produces valid outputs.

Usage:
    python scripts/verify_installation.py
"""

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def check(name, fn):
    """Run a check and print result."""
    try:
        fn()
        print(f"  ✓ {name}")
        return True
    except Exception as e:
        print(f"  ✗ {name}: {e}")
        traceback.print_exc()
        return False


def verify():
    print("=" * 60)
    print("DLTA Installation Verification")
    print("=" * 60)
    
    results = []
    
    # ----- Module Imports -----
    print("\n1. Module Imports")
    
    def import_models():
        from dlta.models.tiling import VoronoiTiling, BVHAccelerator
        from dlta.models.scattering import ScatteringOperator, BatchScatteringOperator
        from dlta.models.renderer import DiscreteRayMarcher
        from dlta.models.dlta import DLTAModel
    
    def import_data():
        from dlta.data.base_dataset import BaseDataset
        from dlta.data.dtu_dataset import DTUDataset
        from dlta.data.blendedmvs_dataset import BlendedMVSDataset
    
    def import_training():
        from dlta.training.losses import DLTALoss, SSIMLoss
    
    def import_evaluation():
        from dlta.evaluation.eval_geometry import GeometryEvaluator
        from dlta.evaluation.eval_images import ImageEvaluator
    
    def import_utils():
        from dlta.utils.camera import CameraModel, generate_rays
        from dlta.utils.visualization import Visualizer
        from dlta.utils.metrics import compute_psnr
    
    results.append(check("Core models", import_models))
    results.append(check("Data loaders", import_data))
    results.append(check("Training", import_training))
    results.append(check("Evaluation", import_evaluation))
    results.append(check("Utilities", import_utils))
    
    # ----- Model Instantiation -----
    print("\n2. Model Instantiation")
    
    import torch
    device = torch.device("cpu")
    
    def create_model():
        from dlta.models.dlta import DLTAModel
        model = DLTAModel(
            num_cells=128,
            state_dim=32,
            geo_dim=12,
            mat_dim=12,
            rad_dim=8,
            scattering_steps=4,
        )
        params = model.get_num_parameters()
        print(f"    Parameters: {params['total']:,}")
        return model
    
    model = None
    def instantiate():
        nonlocal model
        model = create_model()
    
    results.append(check("DLTAModel creation (M=128, T=4)", instantiate))
    
    # ----- Tiling Construction -----
    print("\n3. Voronoi Tiling")
    
    def build_tiling():
        if model is None:
            raise RuntimeError("Model not created")
        model.build_scene()
    
    results.append(check("Build Voronoi tiling (128 cells)", build_tiling))
    
    # ----- Forward Pass -----
    print("\n4. Forward Pass (Synthetic)")
    
    def forward_pass():
        if model is None:
            raise RuntimeError("Model not created")
        
        model.to(device)
        model.eval()
        
        # Synthetic inputs
        N_views = 3
        H, W = 64, 64
        images = torch.rand(N_views, 3, H, W)
        intrinsics = torch.eye(3).unsqueeze(0).expand(N_views, -1, -1).clone()
        intrinsics[:, 0, 0] = 50
        intrinsics[:, 1, 1] = 50
        intrinsics[:, 0, 2] = W / 2
        intrinsics[:, 1, 2] = H / 2
        extrinsics = torch.eye(4).unsqueeze(0).expand(N_views, -1, -1).clone()
        
        N_rays = 32
        ray_origins = torch.zeros(N_rays, 3)
        ray_dirs = torch.randn(N_rays, 3)
        ray_dirs = ray_dirs / ray_dirs.norm(dim=-1, keepdim=True)
        ray_dirs[:, 2] = ray_dirs[:, 2].abs()  # Forward facing
        
        with torch.no_grad():
            outputs = model(images, intrinsics, extrinsics, ray_origins, ray_dirs)
        
        assert "rgb" in outputs, "Missing 'rgb' output"
        assert outputs["rgb"].shape == (N_rays, 3), f"Wrong rgb shape: {outputs['rgb'].shape}"
        assert "depth" in outputs, "Missing 'depth' output"
        assert "cell_states" in outputs, "Missing 'cell_states' output"
        
        print(f"    Output RGB shape: {outputs['rgb'].shape}")
        print(f"    Output depth range: [{outputs['depth'].min():.3f}, {outputs['depth'].max():.3f}]")
        print(f"    Cell states shape: {outputs['cell_states'].shape}")
    
    results.append(check("Synthetic forward pass (3 views, 32 rays)", forward_pass))
    
    # ----- Loss Computation -----
    print("\n5. Loss Computation")
    
    def compute_loss():
        from dlta.training.losses import DLTALoss
        
        criterion = DLTALoss(lambda_ssim=0.2, lambda_sparse=0.01, lambda_smooth=0.005)
        
        M = 128
        N_rays = 32
        
        pred_rgb = torch.rand(N_rays, 3)
        gt_rgb = torch.rand(N_rays, 3)
        opacities = torch.sigmoid(torch.randn(M))
        states = torch.randn(M, 32)
        neighbor_indices = torch.zeros(0, dtype=torch.long)
        neighbor_offsets = torch.zeros(M + 1, dtype=torch.long)
        
        losses = criterion(pred_rgb, gt_rgb, opacities, states,
                          neighbor_indices, neighbor_offsets)
        
        assert "total" in losses, "Missing total loss"
        assert losses["total"].requires_grad is False, "Loss should not need grad here"
        
        print(f"    Total loss: {losses['total'].item():.4f}")
        print(f"    RGB L1: {losses['rgb_l1'].item():.4f}")
        print(f"    Sparsity: {losses['sparse'].item():.4f}")
        print(f"    Smoothness: {losses['smooth'].item():.4f}")
    
    results.append(check("Loss computation", compute_loss))
    
    # ----- Evaluation Metrics -----
    print("\n6. Evaluation Metrics")
    
    def eval_metrics():
        from dlta.evaluation.eval_geometry import GeometryEvaluator
        from dlta.evaluation.eval_images import ImageEvaluator
        
        # Geometry
        geo_eval = GeometryEvaluator(threshold=0.01)
        pred_pts = torch.randn(100, 3)
        gt_pts = pred_pts + 0.01 * torch.randn(100, 3)
        
        geo_results = geo_eval.evaluate(pred_pts, gt_pts)
        print(f"    Chamfer: {geo_results['chamfer']:.6f}")
        print(f"    F-score: {geo_results['f_score']:.2f}%")
        
        # Images
        img_eval = ImageEvaluator(use_lpips=False)
        pred_img = torch.rand(64, 64, 3)
        gt_img = pred_img + 0.1 * torch.randn(64, 64, 3)
        gt_img = gt_img.clamp(0, 1)
        
        img_results = img_eval.evaluate(pred_img, gt_img)
        print(f"    PSNR: {img_results['psnr']:.2f} dB")
        print(f"    SSIM: {img_results['ssim']:.4f}")
    
    results.append(check("Evaluation metrics (geometry + images)", eval_metrics))
    
    # ----- Summary -----
    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    print(f"Results: {passed}/{total} checks passed")
    
    if passed == total:
        print("✓ DLTA installation verified successfully!")
    else:
        print("✗ Some checks failed. See errors above.")
    
    print("=" * 60)
    return passed == total


if __name__ == "__main__":
    success = verify()
    sys.exit(0 if success else 1)
