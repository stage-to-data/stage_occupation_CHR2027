"""VGGT-Omega execution; external/model dependencies load only on explicit calls."""
from pathlib import Path
import sys

from .geometry import unproject_depth_map_to_point_map


def ensure_vggt_on_path():
    """Resolve the checked-in external backend without requiring SAM3DBody."""
    root = Path(__file__).resolve().parents[3] / "external" / "vggt-omega"
    if not root.is_dir():
        raise FileNotFoundError(f"VGGT-Omega repository not found: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def load_model(checkpoint):
    """Load the historical CUDA/eval checkpoint configuration explicitly."""
    ensure_vggt_on_path()
    import torch
    from vggt_omega.models import VGGTOmega
    model = VGGTOmega().to("cuda").eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model


def run_model(image_paths: list, model, image_resolution: int) -> dict:

    import torch
    ensure_vggt_on_path()
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    images = load_and_preprocess_images(image_paths, image_resolution=image_resolution).to("cuda")
    
    print(f"Running VGGT model on {len(images)} images...")
    with torch.inference_mode():
        predictions = model(images)

    extrinsic, intrinsic = encoding_to_camera(
        predictions["pose_enc"],
        predictions["images"].shape[-2:],
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    predictions_np = {}
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
            if value.shape[0] == 1:
                value = value[0]
            predictions_np[key] = value

    predictions_np["world_points_from_depth"] = unproject_depth_map_to_point_map(
        predictions_np["depth"],
        predictions_np["extrinsic"],
        predictions_np["intrinsic"],
    )

    torch.cuda.empty_cache()
    return predictions_np
