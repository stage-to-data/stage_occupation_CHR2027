"""VGGT point-cloud, skeleton and top-down views in reconstruction units."""
import numpy as np
import pandas as pd
import base64
import html
import mimetypes
from pathlib import Path

import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display

from perf_analytics.config.paths import CRDL_CORPUS_FOLDER
from perf_analytics.poses.mhr70 import MAIN_BODY_KPS, MAIN_SKELETON_EDGES


def vggt_predictions_to_plotly_pointcloud(
    predictions,
    projected_actor_positions=None,
    conf_thres=20.0,
    max_points=300000,
):
    points = predictions["world_points_from_depth"]
    conf = predictions["depth_conf"]
    images = predictions["images"]

    # points: N, H, W, 3
    vertices = points.reshape(-1, 3)

    # images: N, C, H, W -> N, H, W, C
    if images.ndim == 4 and images.shape[1] in [1, 3, 4]:
        colors = np.transpose(images, (0, 2, 3, 1))
    else:
        colors = images

    colors = colors.reshape(-1, colors.shape[-1])
    colors = (colors[:, :3] * 255).clip(0, 255).astype(np.uint8)

    conf_flat = conf.reshape(-1)

    mask = np.isfinite(vertices).all(axis=1) & np.isfinite(conf_flat)

    if conf_thres is not None and conf_thres > 0 and np.any(mask):
        threshold = np.percentile(conf_flat[mask], conf_thres)
        mask &= conf_flat >= threshold

    vertices = vertices[mask]
    colors = colors[mask]

    if len(vertices) > max_points:
        idx = np.random.choice(len(vertices), max_points, replace=False)
        vertices = vertices[idx]
        colors = colors[idx]

    color_strings = [
        f"rgb({r},{g},{b})"
        for r, g, b in colors
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            mode="markers",
            marker=dict(
                size=1,
                color=color_strings,
                opacity=0.8,
            ),
            name="VGGT point cloud",
        )
    )

    if projected_actor_positions is not None:
        for img_idx, positions in enumerate(projected_actor_positions):
            positions = [pos for pos in positions if pos is not None]
            if positions:
                positions = np.array(positions)
                fig.add_trace(
                    go.Scatter3d(
                        x=positions[:, 0],
                        y=positions[:, 1],
                        z=positions[:, 2],
                        mode="markers",
                        marker=dict(
                            size=5,
                            color="red",
                            opacity=1.0,
                        ),
                        name=f"Actors Image {img_idx}"
                    )
                )

    fig.update_layout(
        scene=dict(
            xaxis_title="VGGT world X",
            yaxis_title="VGGT world Y",
            zaxis_title="VGGT world Z",
            aspectmode="data",
        ),
        scene_camera=dict(
            eye=dict(x=0.0, y=-0.4, z=-2.0),   # view from negative Z
            center=dict(x=0.0, y=0.0, z=0.0),
            up=dict(x=0.0, y=-1.0, z=0.0),     # Y is up
        ),
        showlegend=False,
        width=900,
        height=800,
    )

    return fig


def add_projected_keypoint_markers(
    fig,
    projected_3D_kps_list,
    marker_size=3,
    name="Projected 3D keypoints",
    kps_to_show=MAIN_BODY_KPS
):
    """
    Add projected 3D keypoints as markers to an existing Plotly 3D figure.

    projected_3D_kps_list:
        List of arrays, one per image.
        Each array should have shape (N_actors, J, 3).
    """

    all_points = []
    hover_text = []

    if kps_to_show is not None:
        kps_to_show = set(kps_to_show.values())

    for img_idx, img_kps in enumerate(projected_3D_kps_list):
        img_kps = np.asarray(img_kps, dtype=np.float32)

        if img_kps.size == 0:
            continue

        # If one pose is passed as (J, 3), convert to (1, J, 3)
        if img_kps.ndim == 2:
            img_kps = img_kps[None, :, :]

        if img_kps.ndim != 3 or img_kps.shape[-1] != 3:
            raise ValueError(
                f"Expected image keypoints to have shape (N, J, 3), "
                f"got {img_kps.shape} for image {img_idx}."
            )

        n_actors, n_joints, _ = img_kps.shape

        for actor_idx in range(n_actors):
            for joint_idx in range(n_joints):
                if kps_to_show is not None and joint_idx not in kps_to_show:
                    continue
                
                p = img_kps[actor_idx, joint_idx]

                if not np.isfinite(p).all():
                    continue

                all_points.append(p)
                hover_text.append(
                    f"image={img_idx}<br>"
                    f"actor={actor_idx}<br>"
                    f"joint={joint_idx}"
                )

    if len(all_points) == 0:
        print("No valid keypoints to plot.")
        return fig

    all_points = np.asarray(all_points)

    fig.add_trace(
        go.Scatter3d(
            x=all_points[:, 0],
            y=all_points[:, 1],
            z=all_points[:, 2],
            mode="markers",
            marker=dict(size=marker_size),
            text=hover_text,
            hoverinfo="text",
            name=name,
        )
    )

    return fig

def add_projected_skeleton_edges(
    fig,
    projected_3D_kps_list,
    edges=MAIN_SKELETON_EDGES,
    line_width=2,
    name="Projected skeletons",
):
    """
    Add skeleton edges as 3D line segments to an existing Plotly figure.

    edges:
        List of (joint_a, joint_b) pairs.
    """

    line_points = []
    hover_text = []

    for img_idx, img_kps in enumerate(projected_3D_kps_list):
        img_kps = np.asarray(img_kps, dtype=np.float32)

        if img_kps.size == 0:
            continue

        if img_kps.ndim == 2:
            img_kps = img_kps[None, :, :]

        if img_kps.ndim != 3 or img_kps.shape[-1] != 3:
            raise ValueError(
                f"Expected image keypoints to have shape (N, J, 3), "
                f"got {img_kps.shape} for image {img_idx}."
            )

        n_actors, n_joints, _ = img_kps.shape

        for actor_idx in range(n_actors):
            pose = img_kps[actor_idx]

            for a, b in edges:
                if a >= n_joints or b >= n_joints:
                    continue

                pa = pose[a]
                pb = pose[b]

                if not np.isfinite(pa).all() or not np.isfinite(pb).all():
                    continue

                # Add None separator so Plotly does not connect different bones.
                line_points.extend([pa, pb, [np.nan, np.nan, np.nan]])

                hover_text.extend([
                    f"image={img_idx}<br>actor={actor_idx}<br>edge={a}-{b}",
                    f"image={img_idx}<br>actor={actor_idx}<br>edge={a}-{b}",
                    "",
                ])

    if len(line_points) == 0:
        print("No valid skeleton edges to plot.")
        return fig

    line_points = np.asarray(line_points, dtype=np.float32)

    fig.add_trace(
        go.Scatter3d(
            x=line_points[:, 0],
            y=line_points[:, 1],
            z=line_points[:, 2],
            mode="lines",
            line=dict(width=line_width),
            text=hover_text,
            hoverinfo="text",
            name=name,
        )
    )

    return fig


def get_actor_plot_df(perf_df):
    perf_plot_df = perf_df.reset_index(drop=True).copy()

    rows = []

    for img_id, row in perf_plot_df.iterrows():
        actor_positions = row["projected_actor_positions"]
        actor_directions = row.get("projected_forward_dirs", None)

        if actor_positions is None or len(actor_positions) == 0:
            continue

        for actor_idx, pos in enumerate(actor_positions):
            if pos is None:
                continue

            pos = np.asarray(pos, dtype=float).reshape(-1)

            if pos.shape != (3,) or not np.all(np.isfinite(pos)):
                continue

            direction = np.full(3, np.nan)

            if (
                actor_directions is not None
                and actor_idx < len(actor_directions)
            ):
                candidate_direction = np.asarray(
                    actor_directions[actor_idx],
                    dtype=float,
                ).reshape(-1)

                if (
                    candidate_direction.shape == (3,)
                    and np.all(np.isfinite(candidate_direction))
                ):
                    direction = candidate_direction

            rows.append({
                "img_id": img_id,
                "img_name": row["img_name"],
                "img_path": str(
                    CRDL_CORPUS_FOLDER
                    / row["performance_id"]
                    / row["img_name"]
                ),
                "performance_id": row["performance_id"],
                "actor_idx": actor_idx,

                "x_world": pos[0],
                "y_world": pos[1],
                "z_world": pos[2],

                "forward_x_world": direction[0],
                "forward_y_world": direction[1],
                "forward_z_world": direction[2],
            })

    return pd.DataFrame(rows)

def format_top_down_arrows(df, forward_x_col, forward_z_col, arrow_length, arrowhead_length_fraction, arrowhead_angle_degrees):
    dx = pd.to_numeric(df[forward_x_col], errors="coerce").to_numpy()
    dz = pd.to_numeric(df[forward_z_col], errors="coerce").to_numpy()

    direction_norm = np.sqrt(dx**2 + dz**2)

    valid_direction = (
        np.isfinite(dx)
        & np.isfinite(dz)
        & np.isfinite(direction_norm)
        & (direction_norm > 1e-12)
    )

    dx_normalized = np.full(len(df), np.nan)
    dz_normalized = np.full(len(df), np.nan)

    dx_normalized[valid_direction] = (
        dx[valid_direction] / direction_norm[valid_direction]
    )
    dz_normalized[valid_direction] = (
        dz[valid_direction] / direction_norm[valid_direction]
    )

    x_start = df["x_world"].to_numpy(dtype=float)
    z_start = df["z_world"].to_numpy(dtype=float)

    x_tip = x_start + arrow_length * dx_normalized
    z_tip = z_start + arrow_length * dz_normalized

    # Arrowhead geometry
    head_length = arrow_length * arrowhead_length_fraction
    head_half_width = (
        head_length
        * np.tan(np.deg2rad(arrowhead_angle_degrees))
    )

    # Unit vector perpendicular to the direction in the X-Z plane
    perpendicular_x = -dz_normalized
    perpendicular_z = dx_normalized

    # Base centre of each arrowhead
    head_base_x = x_tip - head_length * dx_normalized
    head_base_z = z_tip - head_length * dz_normalized

    head_left_x = (
        head_base_x + head_half_width * perpendicular_x
    )
    head_left_z = (
        head_base_z + head_half_width * perpendicular_z
    )

    head_right_x = (
        head_base_x - head_half_width * perpendicular_x
    )
    head_right_z = (
        head_base_z - head_half_width * perpendicular_z
    )

    # Plotly line segments are separated using None.
    arrow_x = []
    arrow_z = []

    for actor_idx in range(len(df)):
        if not valid_direction[actor_idx]:
            continue

        if not (
            np.isfinite(x_start[actor_idx])
            and np.isfinite(z_start[actor_idx])
        ):
            continue

        # Shaft
        arrow_x.extend([
            x_start[actor_idx],
            x_tip[actor_idx],
            None,
        ])
        arrow_z.extend([
            z_start[actor_idx],
            z_tip[actor_idx],
            None,
        ])

        # Left side of arrowhead
        arrow_x.extend([
            x_tip[actor_idx],
            head_left_x[actor_idx],
            None,
        ])
        arrow_z.extend([
            z_tip[actor_idx],
            head_left_z[actor_idx],
            None,
        ])

        # Right side of arrowhead
        arrow_x.extend([
            x_tip[actor_idx],
            head_right_x[actor_idx],
            None,
        ])
        arrow_z.extend([
            z_tip[actor_idx],
            head_right_z[actor_idx],
            None,
        ])

    return arrow_x, arrow_z

def plot_topdown_viewer(
    perf_df,
    point_size=8,
    arrow_length=0.08,
    arrowhead_length_fraction=0.30,
    arrowhead_angle_degrees=28,
    forward_x_col="forward_x_world",
    forward_z_col="forward_z_world",
    image_width=600,
    image_height=600,
):
    """
    Display actor positions and their forward directions in a top-down view.

    Parameters
    ----------
    arrow_length : float
        Arrow length in VGGT world units.

    arrowhead_length_fraction : float
        Arrowhead length relative to the complete arrow length.

    forward_x_col, forward_z_col : str
        Columns containing the world-space forward-direction components.
        The X-Z projection is normalised before plotting.
    """
    df = get_actor_plot_df(perf_df)

    required_columns = {
        "img_id",
        "img_name",
        "img_path",
        "actor_idx",
        "x_world",
        "z_world",
        forward_x_col,
        forward_z_col,
    }

    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df["img_order"] = df.groupby("img_id").cumcount() + 1

    # -------------------------------------------------------------
    # Prepare top-down forward directions
    # -------------------------------------------------------------

    arrow_x, arrow_z = format_top_down_arrows(
        df=df,
        forward_x_col=forward_x_col,
        forward_z_col=forward_z_col,
        arrow_length=arrow_length,
        arrowhead_length_fraction=arrowhead_length_fraction,
        arrowhead_angle_degrees=arrowhead_angle_degrees,
    )

    fig = go.FigureWidget()

    # Arrows
    fig.add_trace(
        go.Scatter(
            x=arrow_x,
            y=arrow_z,
            mode="lines",
            line=dict(width=1.5),
            hoverinfo="skip",
            showlegend=False,
            name="Forward directions",
        )
    )
    arrow_trace = fig.data[-1]

    # Clickable actor markers
    fig.add_trace(
        go.Scatter(
            x=df["x_world"],
            y=df["z_world"],
            mode="markers",
            marker=dict(
                size=point_size,
                opacity=0.75,
            ),
            customdata=np.stack(
                [
                    df["img_name"].astype(str),
                    df["img_path"].astype(str),
                    df["actor_idx"].astype(str),
                    df["img_order"].astype(str),
                ],
                axis=1,
            ),
            hovertemplate=(
                "Image: %{customdata[0]}<br>"
                "Actor: %{customdata[2]}<br>"
                "Image order: %{customdata[3]}<br>"
                "X: %{x:.3f}<br>"
                "Z: %{y:.3f}"
                "<extra></extra>"
            ),
            name="Actor positions",
        )
    )
    actor_trace = fig.data[-1]

    # Selected marker
    # Highlight all actors from the selected image
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="markers",
            marker=dict(
                size=point_size + 5,
                symbol="circle-open",
                line=dict(width=2),
            ),
            hoverinfo="skip",
            showlegend=False,
            name="Actors in selected image",
        )
    )
    same_image_trace = fig.data[-1]

    # Stronger highlight for the specifically clicked actor
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="markers",
            marker=dict(
                size=point_size + 10,
                symbol="circle-open",
                line=dict(width=4),
            ),
            hoverinfo="skip",
            showlegend=False,
            name="Selected actor",
        )
    )
    selected_actor_trace = fig.data[-1]
    
    fig.add_trace(selected_actor_trace)

    fig.update_layout(
        title="Top-down actor positions and forward directions",
        xaxis_title="",
        yaxis_title="",
        width=700,
        height=700,
        showlegend=False,
        margin=dict(l=40, r=20, t=60, b=40),
    )

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1,
    )

    # -------------------------------------------------------------
    # Right-side widgets
    # -------------------------------------------------------------

    image_widget = widgets.HTML(
        value="",
        layout=widgets.Layout(
            width=f"{image_width}px",
            height=f"{image_height}px",
            min_width=f"{image_width}px",
            min_height=f"{image_height}px",
            max_width=f"{image_width}px",
            max_height=f"{image_height}px",
            overflow="hidden",
        ),
    )

    image_container = widgets.Box(
        [image_widget],
        layout=widgets.Layout(
            width=f"{image_width}px",
            height=f"{image_height}px",
            min_width=f"{image_width}px",
            min_height=f"{image_height}px",
            max_width=f"{image_width}px",
            max_height=f"{image_height}px",
            overflow="hidden",
            align_items="center",
            justify_content="center",
            flex="0 0 auto",
        ),
    )

    label_widget = widgets.HTML(
        value="<b>Click a point to load an image.</b>"
    )

    right_panel = widgets.VBox(
        [
            label_widget,
            image_container,
        ],
        layout=widgets.Layout(
            width=f"{image_width}px",
            min_width=f"{image_width}px",
            max_width=f"{image_width}px",
            overflow="hidden",
            flex="0 0 auto",
        ),
    )
    

    def load_image(img_path):
        img_path = Path(img_path)

        if not img_path.exists():
            label_widget.value = (
                f"<b>Image not found:</b><br>{html.escape(str(img_path))}"
            )
            image_widget.value = ""
            return

        try:
            image_bytes = img_path.read_bytes()
            encoded = base64.b64encode(image_bytes).decode("ascii")

            mime_type, _ = mimetypes.guess_type(str(img_path))

            if mime_type not in {
                "image/jpeg",
                "image/png",
                "image/gif",
                "image/webp",
            }:
                mime_type = "image/jpeg"

            image_widget.value = f"""
            <div style="
                width: {image_width}px;
                height: {image_height}px;
                max-width: {image_width}px;
                max-height: {image_height}px;
                overflow: hidden;
                display: flex;
                align-items: center;
                justify-content: center;
            ">
                <img
                    src="data:{mime_type};base64,{encoded}"
                    style="
                        display: block;
                        width: 100%;
                        height: 100%;
                        max-width: 100%;
                        max-height: 100%;
                        object-fit: contain;
                        object-position: center;
                    "
                />
            </div>
            """

        except Exception as exc:
            label_widget.value = (
                f"<b>Could not load image:</b><br>"
                f"{html.escape(str(img_path))}<br>"
                f"<small>{html.escape(str(exc))}</small>"
            )
            image_widget.value = ""

    def on_click(trace, points, selector):
        if len(points.point_inds) == 0:
            return

        point_idx = points.point_inds[0]

        clicked_row = df.iloc[point_idx]

        img_id = clicked_row["img_id"]
        img_name = clicked_row["img_name"]
        img_path = clicked_row["img_path"]
        actor_idx = clicked_row["actor_idx"]
        img_order = clicked_row["img_order"]

        x = clicked_row["x_world"]
        z = clicked_row["z_world"]

        # Find all actor positions belonging to the same image
        same_image_mask = df["img_id"].eq(img_id)

        same_image_x = (
            df.loc[same_image_mask, "x_world"]
            .to_numpy(dtype=float)
        )
        same_image_z = (
            df.loc[same_image_mask, "z_world"]
            .to_numpy(dtype=float)
        )

        n_actors_in_image = int(same_image_mask.sum())

        label_widget.value = (
            f"<b>{img_name}</b><br>"
            f"Image order: {img_order}<br>"
            f"Clicked actor index: {actor_idx}<br>"
            f"Actors in image: {n_actors_in_image}<br>"
            f"X: {x:.3f}, Z: {z:.3f}<br>"
            f"<small>{img_path}</small>"
        )

        with fig.batch_update():
            # All actors from the selected image
            same_image_trace.x = same_image_x
            same_image_trace.y = same_image_z

            # Specifically clicked actor
            selected_actor_trace.x = [x]
            selected_actor_trace.y = [z]

        load_image(img_path)

    actor_trace.on_click(on_click)

    viewer = widgets.HBox(
        [
            fig,
            right_panel,
        ],
        layout=widgets.Layout(
            align_items="flex-start",
            overflow="auto",
        ),
    )

    display(viewer)