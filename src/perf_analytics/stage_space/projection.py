"""MHR70 pose placement, independent of extraction and inference models."""
import numpy as np

from .geometry import (
    project_actors_to_vggt_world, estimate_pose_to_vggt_scale_from_2d_keypoints,
    attach_local_pose_to_actor_world_position, preprocess_keypoints2d_like_vggt,
    project_forward_directions,
)

def project_actor_positions(perf_df, perf_scene, *, extrinsic_convention="w2c"):
    """MHR70 projection, including image/performance scale imputation.

    VGGT returns w2c extrinsics. Explicit c2w reproduces historical projections.
    Inputs must already follow the reconstruction manifest order.
    """
    if extrinsic_convention not in {"w2c", "c2w"}:
        raise ValueError("extrinsic_convention must be 'w2c' or 'c2w'")
    perf_df = perf_df.copy()

    #####################################
    ### Prepare perf input data #########
    #####################################

    image_shapes = list(zip(perf_df["img_height"], perf_df["img_width"]))

    #bboxes_list = perf_df["bboxes"].tolist()
    keypoints2d_list = perf_df["pred_keypoints_2d"].tolist()
    keypoints3d_list = perf_df["pred_keypoints_3d"].tolist()

    vggt_extrinsic_per_img = perf_scene["extrinsic"]
    world_points_from_depth_per_img = perf_scene["world_points_from_depth"]

    #####################################
    ## Preprocess detections like VGGT ##
    #####################################

    # Preprocess 2D keypoints to match VGGT preprocessing
    keypoints2d_vggt_list, keypoints2d_metadata, keypoints2d_valid_masks = preprocess_keypoints2d_like_vggt(
        keypoints2d_list=keypoints2d_list,
        image_shapes=image_shapes,
        mode="balanced",
        image_resolution=512,
        patch_size=16,
        clip=False,
        invalidate_outside=True,
        return_metadata=True,
    )

    # Verify that the preprocessing results are consistent
    if len(perf_df) != len(vggt_extrinsic_per_img):
        raise ValueError("Mismatch between number of images and VGGT extrinsic matrices.")
    if len(perf_df) != len(world_points_from_depth_per_img):
        raise ValueError("Mismatch between number of images and VGGT world points.")
    if len(perf_df) != len(keypoints3d_list):
        raise ValueError("Mismatch between number of images and 3D keypoints.")
    if len(perf_df) != len(keypoints2d_vggt_list):
        raise ValueError("Mismatch between number of images and preprocessed 2D keypoints.")
    for world_points, metadata in zip(world_points_from_depth_per_img, keypoints2d_metadata):
        if world_points.shape[:2] != (metadata["common_h"], metadata["common_w"]):
            raise ValueError("VGGT world-point grid differs from the manifest's image preprocessing")

    #####################################
    ## Project detections to VGGT world #
    #####################################

    # Project actor positions to world coordinates
    projected_actor_positions = project_actors_to_vggt_world(
        predictions=perf_scene,
        preprocessed_kps_2d_list=keypoints2d_vggt_list
    )

    # Estimate scale factor from local pose to VGGT world space

    scales = []
    for (world_points_img, img_keypoints3d, img_keypoints2d_vggt) in zip(world_points_from_depth_per_img, 
                                                                        keypoints3d_list, 
                                                                        keypoints2d_vggt_list):

        img_scales = []

        for kps3d, kps2d in zip(img_keypoints3d, img_keypoints2d_vggt):
            scale, details = estimate_pose_to_vggt_scale_from_2d_keypoints(
                pose_local=kps3d,
                keypoints2d_vggt=kps2d,
                world_points_img=world_points_img,
                window=5,
                min_scale=0.001,
                max_scale=100.0,
            )
            img_scales.append(scale)
        
        scales.append(img_scales)

    # Replace any non-finite scales with the median of the finite scales for that image
    n_total = 0
    n_valid_original = 0
    n_imputed_image = 0
    n_imputed_performance = 0
    n_still_missing = 0

    scales_cleaned = []

    # Median across all valid actor scales in the performance
    all_valid_scales = [
        s
        for img_scales in scales
        for s in img_scales
        if np.isfinite(s)
    ]

    all_actors_median_scale = (
        np.median(all_valid_scales)
        if len(all_valid_scales) > 0
        else np.nan
    )

    for img_scales in scales:

        valid_img_scales = [
            s for s in img_scales
            if np.isfinite(s)
        ]

        img_median_scale = (
            np.median(valid_img_scales)
            if len(valid_img_scales) > 0
            else np.nan
        )

        cleaned = []

        for s in img_scales:
            n_total += 1

            if np.isfinite(s):
                n_valid_original += 1
                cleaned.append(s)

            elif np.isfinite(img_median_scale):
                # Missing actor scale, but other valid actors exist
                # in the same image
                n_imputed_image += 1
                cleaned.append(img_median_scale)

            elif np.isfinite(all_actors_median_scale):
                # No valid actor scale in this image:
                # use performance-level median
                n_imputed_performance += 1
                cleaned.append(all_actors_median_scale)

            else:
                # No valid scale anywhere in the performance
                n_still_missing += 1
                cleaned.append(np.nan)

        scales_cleaned.append(cleaned)

    scale_inputation_stats = {
        "n_total": n_total,
        "n_valid_original": n_valid_original,
        "n_imputed_image": n_imputed_image,
        "n_imputed_performance": n_imputed_performance,
        "n_still_missing": n_still_missing,
    }

    # Attach local poses to the projected actor positions
    projected_3D_kps = []
    for (img_kps_3d, img_proj_pos, img_scale, vggt_extrinsic) in zip(perf_df["pred_keypoints_3d"], 
                                                                    projected_actor_positions, 
                                                                    scales_cleaned, 
                                                                    vggt_extrinsic_per_img):


        img_projected_kps = []
        for actor_kps_3d, actor_world, actor_scale in zip(img_kps_3d, img_proj_pos, img_scale):

            actor_world = np.asarray(actor_world)

            if (
                actor_world.shape != (3,)
                or not np.all(np.isfinite(actor_world))
                or not np.isfinite(actor_scale)
            ):
                # Placeholder at the same actor index
                img_projected_kps.append(
                    np.full_like(actor_kps_3d, np.nan, dtype=float)
                )
                continue

            pose_world = attach_local_pose_to_actor_world_position(
                pose_local=actor_kps_3d,
                actor_world=actor_world,
                vggt_extrinsic=vggt_extrinsic,
                extrinsic_convention=extrinsic_convention,
                axis_adapter=np.eye(3),
                scale=actor_scale,
            )

            img_projected_kps.append(pose_world)
            
        projected_3D_kps.append(img_projected_kps)

    # Project forward directions to VGGT world space
    projected_forward_dirs = project_forward_directions(
        forward_dirs_per_img=perf_df["forward_direction"].tolist(),
        projected_actor_positions=projected_actor_positions,
        vggt_extrinsic_per_img=vggt_extrinsic_per_img,
        extrinsic_convention=extrinsic_convention,
        axis_adapter=np.eye(3),
    )

    # Verify that the projected 3D keypoints match the number of actors and images
    if len(projected_actor_positions) != len(perf_df):
        raise ValueError("Mismatch between number of images and projected actor positions.")
    if len(projected_3D_kps) != len(perf_df):
        raise ValueError("Mismatch between number of images and projected 3D keypoints.")
    if len(projected_forward_dirs) != len(perf_df):
        raise ValueError("Mismatch between number of images and projected forward directions.")
    
    for img_idx, (img_proj_kps, img_proj_pos, img_proj_dirs) in enumerate(zip(projected_3D_kps, projected_actor_positions, projected_forward_dirs)):
        if len(img_proj_kps) != len(img_proj_pos) or len(img_proj_kps) != len(img_proj_dirs):
            raise ValueError(f"Mismatch between number of actors, projected 3D keypoints, and projected forward directions for image index {img_idx}.")

    # Save results to perf_df
    perf_df["pose_scales"] = scales_cleaned
    perf_df["pose_scale_origin"] = [
        ["estimated" if np.isfinite(raw) else
         "image_median" if any(np.isfinite(s) for s in image_raw) else
         "performance_median" if np.isfinite(all_actors_median_scale) else "missing"
         for raw in image_raw]
        for image_raw in scales
    ]
    perf_df["projected_actor_positions"] = projected_actor_positions
    perf_df["projected_3D_kps"] = projected_3D_kps
    perf_df["projected_forward_dirs"] = projected_forward_dirs
    
    return perf_df, scale_inputation_stats
