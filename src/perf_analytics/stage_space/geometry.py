"""NumPy projection geometry extracted without changing the legacy formulas.

MHR70 indices; image coordinates are pixels and world coordinates use VGGT units.
Image-shape helpers are implemented locally using the patch-grid conventions
required by the saved reconstructions.
"""
import math
import numpy as np

# Inspired by VGGT-Omega's image preprocessing: choose whole patch counts while
# preserving its canvas conventions. These local implementations use scalar
# arithmetic and Python's ties-to-even rounding, without importing backend code.
def _balanced_target_shape(aspect_ratio, image_resolution, patch_size):
    """Return (height, width) for a fixed approximate patch budget; ratio is H/W."""
    budget = (image_resolution // patch_size) ** 2
    horizontal = math.sqrt(budget / aspect_ratio)
    counts = (budget / horizontal, horizontal)
    return tuple(patch_size * max(1, round(count)) for count in counts)

def _max_size_target_shape(aspect_ratio, image_resolution, patch_size):
    """Keep the long edge at image_resolution, snapping the short edge to patches."""
    portrait = aspect_ratio >= 1.0
    short_pixels = (image_resolution / aspect_ratio if portrait
                    else image_resolution * aspect_ratio)
    short_edge = _round_to_patch_multiple(short_pixels, patch_size)
    return (image_resolution, short_edge) if portrait else (short_edge, image_resolution)

def _round_to_patch_multiple(value, patch_size):
    """Snap a scalar pixel extent to the nearest nonempty patch-grid extent."""
    nearest = round(float(value) / patch_size)
    return patch_size * (nearest if nearest > 0 else 1)

def unproject_depth_map_to_point_map(depth_map: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    depth = depth_map[..., 0]
    num_frames, height, width = depth.shape

    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = np.broadcast_to(x[None], (num_frames, height, width))
    y = np.broadcast_to(y[None], (num_frames, height, width))

    fx = intrinsic[:, 0, 0][:, None, None]
    fy = intrinsic[:, 1, 1][:, None, None]
    cx = intrinsic[:, 0, 2][:, None, None]
    cy = intrinsic[:, 1, 2][:, None, None]

    camera_points = np.stack(
        [
            (x - cx) / fx * depth,
            (y - cy) / fy * depth,
            depth,
        ],
        axis=-1,
    )

    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return np.einsum(
        "sij,shwj->shwi",
        np.transpose(rotation, (0, 2, 1)),
        camera_points - translation[:, None, None, :],
    )


def _crop_box_to_supported_aspect_ratio(width, height):
    """
    Reconstruct the crop performed by VGGT's _crop_to_supported_aspect_ratio.

    VGGT constrains aspect ratio:
        aspect_ratio = height / width
        supported range: [0.5, 2.0]

    Returns
    -------
    crop_left, crop_top, crop_right, crop_bottom
    """

    aspect_ratio = height / max(width, 1)

    if aspect_ratio < 0.5:
        # Image is too wide. Crop width.
        new_width = int(round(height / 0.5))  # == 2 * height
        crop_left = (width - new_width) // 2
        crop_right = crop_left + new_width
        crop_top = 0
        crop_bottom = height

    elif aspect_ratio > 2.0:
        # Image is too tall. Crop height.
        new_height = int(round(width * 2.0))
        crop_top = (height - new_height) // 2
        crop_bottom = crop_top + new_height
        crop_left = 0
        crop_right = width

    else:
        # No crop.
        crop_left = 0
        crop_top = 0
        crop_right = width
        crop_bottom = height

    return crop_left, crop_top, crop_right, crop_bottom


def preprocess_keypoints2d_like_vggt(
    keypoints2d_list,
    image_shapes,
    mode="balanced",
    image_resolution=512,
    patch_size=16,
    clip=False,
    invalidate_outside=True,
    return_metadata=False,
):
    """
    Transform 2D keypoints so they match VGGT-preprocessed image coordinates.

    Parameters
    ----------
    keypoints2d_list:
        List of arrays, one per image.
        Each array can have shape:
            (N_i, K, 2)
            (N_i, K, C)
        where the first two channels are x,y pixel coordinates in the original image.
        Extra channels, for example confidence scores, are preserved unchanged.

    image_shapes:
        List of original image shapes, one per image.
        Each entry can be:
            (H, W)
            or
            (H, W, C)

    mode:
        Same mode used by VGGT:
            "balanced" or "max_size"

    image_resolution:
        Same image_resolution used by VGGT.

    patch_size:
        Same patch_size used by VGGT.

    clip:
        If True, keypoints outside the cropped image are clipped to the crop boundary.
        If False, coordinates are transformed as-is.

    invalidate_outside:
        If True, keypoints outside the VGGT crop are set to NaN after transformation.
        Recommended for keypoints.

    return_metadata:
        If True, return:
            processed_keypoints2d_list, metadata, keypoint_valid_masks

    Returns
    -------
    processed_keypoints2d_list:
        List of arrays, one per image.
        Each array has transformed keypoints in final VGGT padded coordinates.

    metadata:
        Optional list of per-image transform metadata.

    keypoint_valid_masks:
        Optional list of boolean arrays, one per image, shape (N_i, K).
        True where the original keypoint was finite and inside the VGGT crop.
    """

    if len(keypoints2d_list) != len(image_shapes):
        raise ValueError(
            f"keypoints2d_list and image_shapes must have same length, got "
            f"{len(keypoints2d_list)} and {len(image_shapes)}."
        )

    resized_keypoints_list = []
    resized_valid_masks = []
    shapes = []
    metadata = []

    # First pass: crop + resize, and collect target shapes.
    for frame_idx, (keypoints2d, shape) in enumerate(zip(keypoints2d_list, image_shapes)):
        original_h, original_w = shape[:2]

        keypoints2d = np.asarray(keypoints2d, dtype=np.float32)

        if keypoints2d.size == 0:
            # Preserve a reasonable empty shape if possible.
            if keypoints2d.ndim == 3:
                keypoints2d = keypoints2d.reshape(0, keypoints2d.shape[1], keypoints2d.shape[2])
            else:
                keypoints2d = keypoints2d.reshape(0, 0, 2)

        if keypoints2d.ndim != 3 or keypoints2d.shape[-1] < 2:
            raise ValueError(
                f"Expected keypoints for frame {frame_idx} to have shape (N, K, C>=2), "
                f"got {keypoints2d.shape}."
            )

        crop_left, crop_top, crop_right, crop_bottom = _crop_box_to_supported_aspect_ratio(
            width=original_w,
            height=original_h,
        )

        cropped_w = crop_right - crop_left
        cropped_h = crop_bottom - crop_top

        aspect_ratio = cropped_h / max(cropped_w, 1)

        if mode == "balanced":
            target_h, target_w = _balanced_target_shape(
                aspect_ratio,
                image_resolution,
                patch_size,
            )
        elif mode == "max_size":
            target_h, target_w = _max_size_target_shape(
                aspect_ratio,
                image_resolution,
                patch_size,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}. Expected 'balanced' or 'max_size'.")

        scale_x = target_w / cropped_w
        scale_y = target_h / cropped_h

        kps = keypoints2d.copy()

        x = kps[..., 0] - crop_left
        y = kps[..., 1] - crop_top

        finite = np.isfinite(x) & np.isfinite(y)

        inside_crop = (
            finite
            & (x >= 0)
            & (x < cropped_w)
            & (y >= 0)
            & (y < cropped_h)
        )

        if clip:
            x = np.clip(x, 0, cropped_w - 1)
            y = np.clip(y, 0, cropped_h - 1)

        # Resize coordinates.
        x = x * scale_x
        y = y * scale_y

        kps[..., 0] = x
        kps[..., 1] = y

        if invalidate_outside:
            kps[..., 0][~inside_crop] = np.nan
            kps[..., 1][~inside_crop] = np.nan
            valid_mask = inside_crop
        else:
            kps[..., 0][~finite] = np.nan
            kps[..., 1][~finite] = np.nan
            valid_mask = finite

        resized_keypoints_list.append(kps)
        resized_valid_masks.append(valid_mask)
        shapes.append((target_h, target_w))

        metadata.append({
            "frame_idx": frame_idx,
            "original_h": original_h,
            "original_w": original_w,
            "crop_left": crop_left,
            "crop_top": crop_top,
            "crop_right": crop_right,
            "crop_bottom": crop_bottom,
            "cropped_h": cropped_h,
            "cropped_w": cropped_w,
            "target_h": target_h,
            "target_w": target_w,
            "scale_x": scale_x,
            "scale_y": scale_y,
        })

    # Batch-level padding, same logic as VGGT.
    common_h = max(shape[0] for shape in shapes)
    common_w = max(shape[1] for shape in shapes)

    processed_keypoints_list = []
    processed_valid_masks = []

    for kps_resized, valid_mask, meta in zip(
        resized_keypoints_list,
        resized_valid_masks,
        metadata,
    ):
        target_h = meta["target_h"]
        target_w = meta["target_w"]

        h_padding = common_h - target_h
        w_padding = common_w - target_w

        pad_top = h_padding // 2
        pad_bottom = h_padding - pad_top
        pad_left = w_padding // 2
        pad_right = w_padding - pad_left

        kps_padded = kps_resized.copy()

        # Add padding offsets only to finite coordinates.
        finite_x = np.isfinite(kps_padded[..., 0])
        finite_y = np.isfinite(kps_padded[..., 1])

        kps_padded[..., 0][finite_x] += pad_left
        kps_padded[..., 1][finite_y] += pad_top

        processed_keypoints_list.append(kps_padded)
        processed_valid_masks.append(valid_mask)

        meta.update({
            "common_h": common_h,
            "common_w": common_w,
            "pad_top": pad_top,
            "pad_bottom": pad_bottom,
            "pad_left": pad_left,
            "pad_right": pad_right,
        })

    if return_metadata:
        return processed_keypoints_list, metadata, processed_valid_masks

    return processed_keypoints_list

def sample_world_point_robust(
    world_points_img,
    x,
    y,
    window=5,
):
    """
    Robustly sample a VGGT world point around a 2D keypoint.
    """

    H, W = world_points_img.shape[:2]

    if not np.isfinite(x) or not np.isfinite(y):
        return None

    x = int(round(x))
    y = int(round(y))

    if x < 0 or x >= W or y < 0 or y >= H:
        return None

    r = window // 2

    x0 = max(0, x - r)
    x1 = min(W, x + r + 1)
    y0 = max(0, y - r)
    y1 = min(H, y + r + 1)

    pts = world_points_img[y0:y1, x0:x1].reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=1)

    pts = pts[valid]

    if len(pts) == 0:
        return None

    return np.median(pts, axis=0)


TORSO_IDXS = [5, 6, 9, 10]

def project_actors_to_vggt_world(predictions,
                                 preprocessed_kps_2d_list,
                                 kp_indices=TORSO_IDXS):


    if len(preprocessed_kps_2d_list) != predictions["world_points_from_depth"].shape[0]:
        raise ValueError("Mismatch between number of keypoint frames and VGGT predictions.")

    # Project actor bottom positions to VGGT world coordinates
    projected_actor_positions = []

    for img_idx, img_kps_2d in enumerate(preprocessed_kps_2d_list):
        img_projected_positions = []
        for actor_kps_2d in img_kps_2d:
            actor_kps_2d = np.array(actor_kps_2d)
            # Compute the mean position of the torso keypoints
            torso_kps = actor_kps_2d[kp_indices]
            x, y = np.nanmean(torso_kps, axis=0)
            world_xyz = sample_world_point_robust(predictions["world_points_from_depth"][img_idx], x, y, window=5)

            img_projected_positions.append(world_xyz)
        projected_actor_positions.append(img_projected_positions)

    return projected_actor_positions


SCALE_JOINT_PAIRS = [
    (5, 9),    # left shoulder to left hip
    (6, 10),   # right shoulder to right hip
    (5, 10),   # left shoulder to right hip
    (6, 9),    # right shoulder to left hip
    (0, 5),    # nose to left shoulder
    (0, 6),    # nose to right shoulder
    (5, 6),    # left shoulder to right shoulder
    (9, 10),   # left hip to right hip
    (9, 11),   # left hip to left knee
    (10, 12),  # right hip to right knee
    (11, 13),  # left knee to left ankle
    (12, 14),  # right knee to right ankle
]

def estimate_pose_to_vggt_scale_from_2d_keypoints(
    pose_local,
    keypoints2d_vggt,
    world_points_img,
    joint_pairs=SCALE_JOINT_PAIRS,
    window=5,
    min_scale=0.001,
    max_scale=100.0,
):
    """
    Estimate the scale factor between local 3D pose coordinates and VGGT world space.

    Parameters
    ----------
    pose_local : np.ndarray
        Shape (J, 3), usually row["pred_keypoints_3d"].

    keypoints2d_vggt : np.ndarray
        Shape (J, 2), 2D keypoints transformed into VGGT-preprocessed coordinates.

    world_points_img : np.ndarray
        Shape (H, W, 3), VGGT world points for the image.

    joint_pairs : list[tuple[int, int]]
        Joint pairs used for scale estimation.

    Returns
    -------
    scale : float
        Robust median scale estimate.

    details : dict
        Diagnostic information.
    """

    pose_local = np.asarray(pose_local, dtype=np.float32)
    keypoints2d_vggt = np.asarray(keypoints2d_vggt, dtype=np.float32)

    scale_candidates = []
    pair_details = []

    for j1, j2 in joint_pairs:
        if j1 >= pose_local.shape[0] or j2 >= pose_local.shape[0]:
            continue

        if j1 >= keypoints2d_vggt.shape[0] or j2 >= keypoints2d_vggt.shape[0]:
            continue

        p3d_1 = pose_local[j1]
        p3d_2 = pose_local[j2]

        if not np.isfinite(p3d_1).all() or not np.isfinite(p3d_2).all():
            continue

        local_dist = np.linalg.norm(p3d_1 - p3d_2)

        if not np.isfinite(local_dist) or local_dist <= 1e-6:
            continue

        x1, y1 = keypoints2d_vggt[j1]
        x2, y2 = keypoints2d_vggt[j2]

        w3d_1 = sample_world_point_robust(
            world_points_img=world_points_img,
            x=x1,
            y=y1,
            window=window,
        )

        w3d_2 = sample_world_point_robust(
            world_points_img=world_points_img,
            x=x2,
            y=y2,
            window=window,
        )

        if w3d_1 is None or w3d_2 is None:
            continue

        world_dist = np.linalg.norm(w3d_1 - w3d_2)

        if not np.isfinite(world_dist) or world_dist <= 1e-6:
            continue

        scale = world_dist / local_dist

        if not np.isfinite(scale):
            continue

        if scale < min_scale or scale > max_scale:
            continue

        scale_candidates.append(scale)

        pair_details.append({
            "pair": (j1, j2),
            "local_dist": local_dist,
            "world_dist": world_dist,
            "scale": scale,
        })

    if len(scale_candidates) == 0:
        return np.nan, {
            "scale_candidates": [],
            "pair_details": pair_details,
        }

    scale = float(np.median(scale_candidates))

    return scale, {
        "scale_candidates": scale_candidates,
        "pair_details": pair_details,
    }


def to_4x4(matrix):
    matrix = np.asarray(matrix)

    if matrix.shape == (4, 4):
        return matrix

    if matrix.shape == (3, 4):
        out = np.eye(4, dtype=matrix.dtype)
        out[:3, :4] = matrix
        return out

    raise ValueError(f"Expected 3x4 or 4x4 matrix, got {matrix.shape}")


def attach_local_pose_to_actor_world_position(
    pose_local,
    actor_world,
    vggt_extrinsic,
    extrinsic_convention="c2w",
    root_indices=TORSO_IDXS,
    axis_adapter=None,
    scale=1.0,
):
    """
    Attach a local/root-relative 3D pose to an already projected VGGT actor point.

    Parameters
    ----------
    pose_local:
        Shape (J, 3). Use pred_keypoints_3d, not pred_keypoints_3d_cam.

    actor_world:
        Shape (3,). Actor position already projected into VGGT world space.

    vggt_extrinsic:
        VGGT camera matrix for the corresponding image.

    extrinsic_convention:
        "c2w" if VGGT extrinsic maps camera -> world.
        "w2c" if VGGT extrinsic maps world -> camera.

    root_indices:
        Joints used to define the pose anchor.

    axis_adapter:
        Optional 3x3 matrix to adapt pose camera axes to VGGT camera axes.

    scale:
        Scale factor from pose-model units to VGGT-world units.
    """

    pose_local = np.asarray(pose_local, dtype=np.float32)
    actor_world = np.asarray(actor_world, dtype=np.float32)

    if axis_adapter is None:
        axis_adapter = np.eye(3, dtype=np.float32)

    E = to_4x4(vggt_extrinsic)

    if extrinsic_convention == "c2w":
        T_c2w = E
    elif extrinsic_convention == "w2c":
        T_c2w = np.linalg.inv(E)
    else:
        raise ValueError("extrinsic_convention must be 'c2w' or 'w2c'.")

    R_c2w = T_c2w[:3, :3]

    # Remove local/root translation.
    root_local = np.nanmean(pose_local[root_indices], axis=0)
    pose_offsets = pose_local - root_local[None, :]

    # Convert pose coordinate convention if needed.
    pose_offsets_vggt_cam = (axis_adapter @ pose_offsets.T).T

    # Rotate offsets from camera orientation to VGGT world orientation.
    pose_offsets_world = (R_c2w @ pose_offsets_vggt_cam.T).T

    # Optional scale correction.
    pose_offsets_world *= scale

    # Attach to projected actor position.
    pose_world = actor_world[None, :] + pose_offsets_world

    return pose_world



def directions_to_vggt_world(
    directions,
    vggt_extrinsic,
    extrinsic_convention="c2w",
    axis_adapter=None,
    normalize=True,
):
    """
    Rotate direction vectors from the pose/camera coordinate system into
    the VGGT world coordinate system.

    Parameters
    ----------
    directions : array-like, shape (N, 3) or (3,)
        Direction vectors expressed in the same coordinate system as the
        local 3D poses.

    vggt_extrinsic : array-like
        Camera extrinsic matrix.

    extrinsic_convention : {"c2w", "w2c"}
        Whether the extrinsic matrix maps camera coordinates to world
        coordinates, or world coordinates to camera coordinates.

    axis_adapter : array-like, shape (3, 3), optional
        Transformation from the SAM 3D Body coordinate convention to the
        coordinate convention expected by VGGT.

        This should normally be identical to the axis_adapter passed to
        attach_local_pose_to_actor_world_position().

    normalize : bool
        Return unit-length directions.

    Returns
    -------
    directions_world : ndarray
        Shape (N, 3), or (3,) when a single vector was supplied.
    """
    directions = np.asarray(directions, dtype=float)
    if directions.size == 0:
        directions = directions.reshape(0, 3)

    squeeze_output = directions.ndim == 1
    if squeeze_output:
        directions = directions[None, :]

    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError(
            f"directions must have shape (N, 3) or (3,), got {directions.shape}"
        )

    extrinsic = to_4x4(vggt_extrinsic)

    if extrinsic.shape != (4, 4):
        raise ValueError(
            f"vggt_extrinsic must have shape (4, 4), got {extrinsic.shape}"
        )

    if axis_adapter is None:
        axis_adapter = np.eye(3)

    axis_adapter = np.asarray(axis_adapter, dtype=float)
    if axis_adapter.shape != (3, 3):
        raise ValueError(
            f"axis_adapter must have shape (3, 3), got {axis_adapter.shape}"
        )

    R_extrinsic = extrinsic[:3, :3]

    if extrinsic_convention == "c2w":
        R_camera_to_world = R_extrinsic
    elif extrinsic_convention == "w2c":
        R_camera_to_world = R_extrinsic.T
    else:
        raise ValueError(
            "extrinsic_convention must be either 'c2w' or 'w2c'"
        )

    directions_world = np.full_like(directions, np.nan, dtype=float)

    valid = np.isfinite(directions).all(axis=1)
    if np.any(valid):
        # Column-vector formulation:
        # d_world = R_c2w @ axis_adapter @ d_local
        transformed = (
            R_camera_to_world
            @ axis_adapter
            @ directions[valid].T
        ).T

        if normalize:
            norms = np.linalg.norm(transformed, axis=1)
            valid_norm = norms > 1e-12

            transformed[valid_norm] /= norms[valid_norm, None]
            transformed[~valid_norm] = np.nan

        directions_world[valid] = transformed

    if squeeze_output:
        return directions_world[0]

    return directions_world

def project_forward_directions(
    forward_dirs_per_img,
    projected_actor_positions,
    vggt_extrinsic_per_img,
    extrinsic_convention="c2w",
    axis_adapter=None,
):
    """
    Project actor forward directions into VGGT world coordinates while
    preserving the image/actor nested structure.
    """
    if axis_adapter is None:
        axis_adapter = np.eye(3)

    if len(forward_dirs_per_img) != len(projected_actor_positions):
        raise ValueError(
            "Mismatch between forward-direction images and actor-position images."
        )

    if len(forward_dirs_per_img) != len(vggt_extrinsic_per_img):
        raise ValueError(
            "Mismatch between forward-direction images and extrinsic matrices."
        )

    projected_forward_dirs = []

    for img_idx, (
        img_forward_dirs,
        img_actor_positions,
        vggt_extrinsic,
    ) in enumerate(
        zip(
            forward_dirs_per_img,
            projected_actor_positions,
            vggt_extrinsic_per_img,
        )
    ):
        img_forward_dirs = np.asarray(img_forward_dirs, dtype=float)

        if len(img_forward_dirs) != len(img_actor_positions):
            raise ValueError(
                f"Image {img_idx}: found {len(img_forward_dirs)} forward "
                f"directions but {len(img_actor_positions)} actor positions."
            )

        img_world_dirs = directions_to_vggt_world(
            directions=img_forward_dirs,
            vggt_extrinsic=vggt_extrinsic,
            extrinsic_convention=extrinsic_convention,
            axis_adapter=axis_adapter,
            normalize=True,
        )

        # Invalidate directions for actors whose anchor position failed.
        for actor_idx, actor_position in enumerate(img_actor_positions):
            actor_position = np.asarray(actor_position, dtype=float).reshape(-1)

            if (
                actor_position.shape != (3,)
                or not np.all(np.isfinite(actor_position))
            ):
                img_world_dirs[actor_idx] = np.nan

        projected_forward_dirs.append(
            [direction for direction in img_world_dirs]
        )

    return projected_forward_dirs
