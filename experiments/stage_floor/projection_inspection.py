"""Camera diagnostics and inspection of saved projection artifacts.

Geometry is NumPy-only. Visualisation dependencies are imported only when an
inspector is created. Inspection never loads raw poses or recomputes projection.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from perf_analytics.stage_space.artifacts import MANIFEST_KEY, ReconstructionManifest, validate_scene
from perf_analytics.stage_space.geometry import (
    TORSO_IDXS, attach_local_pose_to_actor_world_position,
    project_forward_directions, preprocess_keypoints2d_like_vggt,
)
from experiments.stage_floor.batch_projection import fingerprint
from perf_analytics import provenance as artifact_files

DIAGNOSTIC_JOINTS = np.array([0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])

def world_to_camera(points_world, extrinsic, convention):
    points = np.asarray(points_world, dtype=float)
    R, t = extrinsic[:3, :3], extrinsic[:3, 3]
    if convention == "w2c":
        return points @ R.T + t
    if convention == "c2w":
        return (points - t) @ np.linalg.inv(R).T
    raise ValueError(convention)

def camera_to_pixels(points_camera, intrinsic):
    points_camera = np.asarray(points_camera, dtype=float)
    valid = np.isfinite(points_camera).all(axis=-1) & (points_camera[..., 2] > 1e-8)
    uv = np.full(points_camera.shape[:-1] + (2,), np.nan)
    homogeneous = points_camera[valid] @ intrinsic.T
    uv[valid] = homogeneous[:, :2] / homogeneous[:, 2:3]
    return uv, valid

def reattach_for_convention(frame, scene, convention):
    compared = frame.copy(deep=True)
    skeletons = []
    for i, row in frame.iterrows():
        actors = []
        for local_pose, anchor, scale in zip(row.pred_keypoints_3d, row.projected_actor_positions, row.pose_scales):
            anchor_array = np.asarray(anchor, dtype=float)
            if anchor_array.shape != (3,) or not np.isfinite(anchor_array).all() or not np.isfinite(scale):
                actors.append(np.full_like(local_pose, np.nan, dtype=float))
            else:
                actors.append(attach_local_pose_to_actor_world_position(
                    local_pose, anchor_array, scene["extrinsic"][i],
                    extrinsic_convention=convention, axis_adapter=np.eye(3), scale=scale))
        skeletons.append(actors)
    compared["projected_3D_kps"] = skeletons
    compared["projected_forward_dirs"] = project_forward_directions(
        frame.forward_direction.tolist(), frame.projected_actor_positions.tolist(), scene["extrinsic"],
        extrinsic_convention=convention, axis_adapter=np.eye(3))
    # Prevent the copied historical c2w provenance from labelling an alternative.
    compared.attrs = {"diagnostic_only": True, "rotation_extrinsic_convention": convention}
    return compared

def reconstruction_checks(predictions, manifest):
    if "intrinsic" not in predictions:
        raise ValueError("This diagnostic requires saved VGGT intrinsic matrices")
    checks = []
    for i, points in enumerate(predictions["world_points_from_depth"]):
        yy, xx = np.mgrid[0:points.shape[0]:32, 0:points.shape[1]:32]
        world = points[yy, xx].reshape(-1, 3)
        expected_uv = np.stack([xx, yy], axis=-1).reshape(-1, 2)
        finite = np.isfinite(world).all(axis=1)
        for convention in ("c2w", "w2c"):
            camera = world_to_camera(world, predictions["extrinsic"][i], convention)
            uv, valid = camera_to_pixels(camera, predictions["intrinsic"][i])
            errors = np.linalg.norm(uv[valid] - expected_uv[valid], axis=1)
            checks.append(dict(frame_index=i, img_name=manifest.images.iloc[i].img_name,
                               extrinsic_interpretation=convention, finite_world_points=int(finite.sum()),
                               positive_depth_points=int(valid.sum()),
                               nonpositive_depth_points=int((finite & ~valid).sum()),
                               median_error_px=float(np.median(errors)) if len(errors) else np.nan))
    return pd.DataFrame(checks)


def pose_reprojection_diagnostics(comparisons, predictions, manifest):
    """Per-actor canvas-pixel errors and scale/status diagnostics, cameras fixed to w2c."""
    baseline = next(iter(comparisons.values()))
    targets, _, _ = preprocess_keypoints2d_like_vggt(
        baseline.pred_keypoints_2d.tolist(),
        list(zip(manifest.images.img_height, manifest.images.img_width)),
        mode="balanced", image_resolution=512, patch_size=16, clip=False,
        invalidate_outside=True, return_metadata=True)

    pose_pixels = {}
    rows = []
    for convention, frame in comparisons.items():
        image_pixels = []
        for i, row in frame.iterrows():
            actors_pixels = []
            for actor_index, (detection_id, skeleton) in enumerate(zip(row.detection_ids, row.projected_3D_kps)):
                uv, visible = camera_to_pixels(
                    world_to_camera(skeleton, predictions["extrinsic"][i], "w2c"), predictions["intrinsic"][i])
                actors_pixels.append(uv)
                target = targets[i][actor_index, :, :2]
                joints = DIAGNOSTIC_JOINTS
                valid = visible[joints] & np.isfinite(target[joints]).all(axis=1)
                errors = np.linalg.norm(uv[joints][valid] - target[joints][valid], axis=1)
                torso_valid = visible[TORSO_IDXS] & np.isfinite(target[TORSO_IDXS]).all(axis=1)
                centred = np.array([])
                if torso_valid.all():
                    uv_offsets = uv[joints][valid] - uv[TORSO_IDXS].mean(axis=0)
                    target_offsets = target[joints][valid] - target[TORSO_IDXS].mean(axis=0)
                    centred = np.linalg.norm(uv_offsets - target_offsets, axis=1)
                rows.append(dict(frame_index=i, img_name=row.img_name, detection_id=detection_id,
                                 rotation_convention=convention, valid_joints=int(valid.sum()),
                                 actor_index=actor_index, scale=row.pose_scales[actor_index],
                                 status=row.projection_status[actor_index],
                                 behind_or_invalid_joints=int((~visible).sum()),
                                 scale_origin=row.pose_scale_origin[actor_index],
                                 median_error_px=float(np.median(errors)) if len(errors) else np.nan,
                                 torso_centred_error_px=float(np.median(centred)) if len(centred) else np.nan))
            image_pixels.append(actors_pixels)
        pose_pixels[convention] = image_pixels
    pose_reprojection = pd.DataFrame(rows, columns=["frame_index", "img_name", "detection_id", "rotation_convention",
                                                   "valid_joints", "scale_origin", "median_error_px", "torso_centred_error_px",
                                                   "actor_index", "scale", "status", "behind_or_invalid_joints"])
    return pose_reprojection, pose_pixels, targets


def load_inspection_scene(path, manifest):
    """Load only display/diagnostic arrays, checking embedded order when available."""
    with np.load(artifact_files.resolve(path), allow_pickle=False) as saved:
        if MANIFEST_KEY in saved.files:
            actual = ReconstructionManifest.from_json(str(saved[MANIFEST_KEY].item()))
            if actual.to_json() != manifest.to_json():
                raise ValueError('Scene manifest differs from the saved projection manifest')
        keys = ['world_points_from_depth', 'extrinsic', 'intrinsic', 'images', 'depth_conf', 'img_names']
        scene = {key: saved[key] for key in keys if key in saved.files}
    validate_scene(scene, manifest)
    return scene


def load_case_inspection_scene(path, provenance, images, *, historical_manifest=None):
    """Use the saved projection's ordered manifest, including historical scenes.

    An absent embedded manifest is accepted only when the saved projection
    explicitly records caller-supplied historical order, or for unrecorded legacy
    projections with a separately supplied historical manifest. This does not
    upgrade historical correspondence to independently verified image order.
    """
    metadata = provenance.get('stage_space') or {}
    path = artifact_files.resolve(path, expected=provenance.get('scene_fingerprint') or metadata.get('scene_fingerprint'))
    expected = metadata.get('manifest')
    with np.load(path, allow_pickle=False) as saved:
        embedded = (ReconstructionManifest.from_json(str(saved[MANIFEST_KEY].item()))
                    if MANIFEST_KEY in saved.files else None)
    if expected is not None:
        manifest = ReconstructionManifest.from_json(json.dumps(expected))
        if embedded is not None:
            if json.loads(embedded.to_json()) != json.loads(manifest.to_json()):
                raise ValueError('Inspection manifest differs from the saved projection provenance')
            correspondence = 'embedded_manifest'
        elif metadata.get('correspondence') == 'caller_supplied_legacy_order_unverifiable':
            correspondence = metadata['correspondence']
        else:
            raise ValueError('Missing embedded inspection manifest without saved historical correspondence')
    elif provenance.get('provenance_status') == 'legacy_unrecorded' and historical_manifest is not None:
        manifest = historical_manifest.validate()
        if embedded is not None and embedded.to_json() != manifest.to_json():
            raise ValueError('Historical and embedded inspection manifests differ')
        correspondence = ('embedded_manifest' if embedded is not None
                          else 'caller_supplied_legacy_order_unverifiable')
    else:
        raise ValueError('Need saved projection provenance or an explicit historical manifest')
    keys = ['performance_id', 'img_name']
    if images[keys].isna().any().any() or images.duplicated(keys).any():
        raise ValueError('Missing or duplicate case-study image identities')
    if set(map(tuple, manifest.images[keys].to_numpy())) != set(map(tuple, images[keys].to_numpy())):
        raise ValueError('Inspection scene image identities differ from the analysis projection')
    return load_inspection_scene(path, manifest), manifest, correspondence


def load_saved_projection(batch_directory, performance_id, source_name):
    """Inspect a successful batch output without consulting changing pose inputs.

    Reject failed/stale jobs, mismatched identities, conventions and scene files.
    Older frozen pose snapshots remain inspectable after raw extraction advances.
    """
    directory = artifact_files.resolve(batch_directory)
    jobs = pd.read_csv(directory / 'jobs.csv')
    selected = jobs.loc[jobs.performance_id.eq(performance_id) & jobs.source.eq(source_name)]
    if len(selected) != 1:
        raise ValueError('Need exactly one saved job for this performance/source; include it in the batch or select its existing BATCH_DIR')
    job = selected.iloc[0]
    if job.job_status not in {'projected', 'projected_pending', 'reused', 'reused_pending'} or pd.isna(job.projection_path):
        raise ValueError(f'Job has no current usable saved projection: {job.job_status}')
    path = artifact_files.resolve(job.projection_path)
    projected = pd.read_pickle(path)  # trusted local artifact
    metadata, batch = projected.attrs.get('stage_space', {}), projected.attrs.get('batch_projection', {})
    if metadata.get('projection', {}).get('rotation_extrinsic_convention') != 'w2c':
        raise ValueError('Saved projection is not production w2c')
    if batch.get('source') != source_name:
        raise ValueError('Saved artifact source differs from the selected job')
    manifest = ReconstructionManifest.from_json(json.dumps(metadata['manifest']))
    keys = ['performance_id', 'img_name']
    if (not manifest.images.performance_id.eq(performance_id).all()
            or projected[keys].to_dict('records') != manifest.images[keys].to_dict('records')):
        raise ValueError('Saved projection identities/order differ from the manifest')
    for row in projected.itertuples():
        n = len(row.detection_ids)
        for column in ['projected_actor_positions', 'projected_3D_kps', 'projected_forward_dirs',
                       'pred_keypoints_2d', 'pose_scales', 'pose_scale_origin', 'projection_status']:
            if len(getattr(row, column)) != n:
                raise ValueError('Saved projection actor arrays are unaligned')
    signature = json.loads(batch['signature'])
    if json.loads(signature['manifest']) != json.loads(manifest.to_json()):
        raise ValueError('Batch signature and projection manifest differ')
    try:
        scene_path = artifact_files.resolve(metadata['scene_path'], expected=signature['scene'])
    except ValueError as error:
        raise ValueError(f'Scene changed since this saved projection: {error}') from error
    if scene_path != artifact_files.resolve(job.scene_path, expected=signature['scene']):
        raise ValueError('Job and saved projection refer to different scenes')
    if not artifact_files.equivalent(signature['scene'], fingerprint(scene_path)):
        raise ValueError('Scene changed since this saved projection; select the matching frozen scene snapshot')
    scene = load_inspection_scene(scene_path, manifest)
    return projected, scene, manifest, path


def make_projection_inspector(frames, scene, manifest, *, images_root, max_points=40000,
                              forward_length=.02, title='Pose projection'):
    """One inspector for a convention comparison or a saved production artifact.

    The returned function closes over its own data; later notebook stages cannot
    redirect earlier widgets to another performance or corpus.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import plotly.graph_objects as go
    from PIL import Image
    from IPython.display import display
    from perf_analytics.config.corpus import image_path
    from perf_analytics.floor_detection.vizs_utils import (
        vggt_predictions_to_plotly_pointcloud, add_projected_keypoint_markers,
        add_projected_skeleton_edges, MAIN_SKELETON_EDGES,
    )
    diagnostics, pixels, targets = pose_reprojection_diagnostics(frames, scene, manifest)
    baseline = next(iter(frames.values()))
    base_cloud = vggt_predictions_to_plotly_pointcloud(scene, conf_thres=20., max_points=max_points)
    colours = {label: 'royalblue' if label == 'c2w' else 'darkorange' for label in frames}

    def inspect(frame_index, actor_index=-1, show_other_frames=False):
        if not 0 <= frame_index < len(baseline):
            raise ValueError('Frame index outside reconstruction')
        row = baseline.iloc[frame_index]
        if actor_index < -1 or actor_index >= len(row.detection_ids):
            raise ValueError('Use -1 for all actors or a valid zero-based actor index')
        actors = list(range(len(row.detection_ids))) if actor_index == -1 else [actor_index]
        fig = go.Figure(base_cloud)
        for label, frame in frames.items():
            current = frame.iloc[frame_index]
            if show_other_frames:
                context = [r.projected_3D_kps for i,r in frame.iterrows() if i != frame_index]
                before = len(fig.data)
                add_projected_skeleton_edges(fig, context, name=f'{label}: other frames')
                for trace in fig.data[before:]:
                    trace.line.color, trace.opacity = colours[label], .15
            selected = [current.projected_3D_kps[a] for a in actors]
            before = len(fig.data)
            if selected:
                add_projected_keypoint_markers(fig, [selected], name=f'{label}: joints')
                add_projected_skeleton_edges(fig, [selected], name=f'{label}: skeletons', line_width=5)
            for trace in fig.data[before:]:
                trace.legendgroup = label
                if trace.mode == 'markers':
                    trace.marker.color = colours[label]
                else:
                    trace.line.color = colours[label]
            segments, anchors, labels = [], [], []
            for a in actors:
                anchor, direction = np.asarray(current.projected_actor_positions[a]), np.asarray(current.projected_forward_dirs[a])
                if anchor.shape != (3,) or not np.isfinite(anchor).all():
                    continue
                anchors.append(anchor)
                labels.append(f'actor {a}: {current.detection_ids[a]}')
                if direction.shape == (3,) and np.isfinite(direction).all():
                    segments.extend([anchor, anchor + forward_length*direction, [np.nan]*3])
            if anchors:
                xyz = np.asarray(anchors)
                fig.add_trace(go.Scatter3d(x=xyz[:,0], y=xyz[:,1], z=xyz[:,2], mode='markers+text',
                    text=labels, marker=dict(color=colours[label],size=5), name=f'{label}: anchors'))
            if segments:
                xyz = np.asarray(segments)
                fig.add_trace(go.Scatter3d(x=xyz[:,0], y=xyz[:,1], z=xyz[:,2], mode='lines',
                    line=dict(color=colours[label],width=6), name=f'{label}: forward'))
        fig.update_layout(title=f'{title}: {frame_index}: {row.img_name}', showlegend=True, uirevision=title)
        fig.show()
        photos, axes = plt.subplots(1,2,figsize=(16,7))
        path = image_path(row.performance_id, row.img_name, corpus_root=images_root)
        if path.is_file():
            with Image.open(path) as image:
                axes[0].imshow(image.convert('RGB'))
            for a in actors:
                box = np.asarray(row.bboxes[a], dtype=float)
                if box.shape == (4,) and np.isfinite(box).all():
                    x1,y1,x2,y2 = box
                    axes[0].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='darkorange'))
                    axes[0].text(x1,y1,f'{a}: {row.detection_ids[a]}',color='darkorange')
        else:
            axes[0].text(.05,.5,f'Photo missing: {path}',wrap=True)
        axes[0].set_title('Original photograph and source boxes'); axes[0].axis('off')
        rgb = scene['images'][frame_index]
        if rgb.shape[0] in (1,3,4):
            rgb = np.moveaxis(rgb,0,-1)
        axes[1].imshow(np.clip(rgb,0,1))
        for position,a in enumerate(actors):
            target = targets[frame_index][a,DIAGNOSTIC_JOINTS,:2]
            axes[1].scatter(target[:,0],target[:,1],c='black',marker='x',s=25,
                            label='Detected 2D' if position == 0 else None)
            for label in frames:
                uv = pixels[label][frame_index][a]
                axes[1].scatter(uv[DIAGNOSTIC_JOINTS,0],uv[DIAGNOSTIC_JOINTS,1],c=colours[label],s=18,
                                label=f'{label}: projected 3D' if position == 0 else None)
                for j,k in MAIN_SKELETON_EDGES:
                    if max(j,k)<len(uv) and np.isfinite(uv[[j,k]]).all():
                        axes[1].plot(uv[[j,k],0],uv[[j,k],1],color=colours[label],alpha=.6)
        axes[1].set(xlim=(0,rgb.shape[1]),ylim=(rgb.shape[0],0),title='VGGT canvas; reprojection camera fixed to w2c')
        if actors:
            axes[1].legend()
        photos.tight_layout(); plt.show()
        display(diagnostics.loc[diagnostics.frame_index.eq(frame_index) & diagnostics.detection_id.isin(
            [row.detection_ids[a] for a in actors])])
    return inspect, diagnostics
