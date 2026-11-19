import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree


#################################
### Spread metrics ##############
#################################

def vertical_span(centers_xyz, lower_q=0.10, upper_q=0.90):
    """
    Robust vertical extent of performer centres.
    """
    C = np.asarray(centers_xyz, dtype=np.float64)

    if C.ndim != 2 or C.shape[1] < 3:
        return np.nan

    y = C[:, 1]
    y = y[np.isfinite(y)]

    if len(y) <= 1:
        return np.nan

    return float(
        np.quantile(y, upper_q) - np.quantile(y, lower_q)
    )

def vertical_spread(centers_xyz):
    """
    Robust vertical spread of performer centres.
    """
    C = np.asarray(centers_xyz, dtype=np.float64)

    if C.ndim != 2 or C.shape[1] < 3:
        return np.nan

    y = C[:, 1]
    y = y[np.isfinite(y)]

    return float(np.median(y))

def median_distance_between_actors(centers_xyz):
    C = np.asarray(centers_xyz, dtype=np.float64)
    C_floor = C[:, [0, 2]]  # Consider only x and z coordinates for distance computation, ignoring height (y coordinate)
    return float(np.median(pdist(C_floor, metric="euclidean"))) if len(C) > 1 else np.nan

def median_mst_edge_distance(centers_xyz):
    C = np.asarray(centers_xyz, dtype=np.float64)

    if len(C) <= 1:
        return np.nan

    C_floor = C[:, [0, 2]]  # Consider only x and z coordinates for distance computation, ignoring height (y coordinate)
    D = squareform(pdist(C_floor, metric="euclidean"))

    mst = minimum_spanning_tree(D)

    edge_lengths = mst.data

    if len(edge_lengths) == 0:
        return np.nan

    return float(np.median(edge_lengths))

def median_centroid_spread(centers_xyz):
    """
    Compute the median horizontal distance of performers from the
    coordinate-wise median position.

    Parameters
    ----------
    centers_xyz : array-like, shape (n_performers, 3)
        Performer positions in camera coordinates.

    Returns
    -------
    float
        Median distance from the robust group centre on the x-z plane.
    """
    C = np.asarray(centers_xyz, dtype=np.float64)

    if len(C) <= 1:
        return np.nan

    # Retain horizontal stage coordinates only
    C_floor = C[:, [0, 2]]

    # Remove invalid positions
    C_floor = C_floor[np.all(np.isfinite(C_floor), axis=1)]

    if len(C_floor) <= 1:
        return np.nan

    robust_center = np.median(C_floor, axis=0)
    distances = np.linalg.norm(C_floor - robust_center, axis=1)

    return float(np.median(distances))


#################################
### Shape metrics ###############
#################################

def actor_pca_shape(centers_xyz):
    """
    Characterise the shape and orientation of performer positions on the
    horizontal x-z plane using PCA.

    Parameters
    ----------
    centers_xyz : array-like, shape (n_performers, 3)
        Performer positions in camera coordinates.

    Returns
    -------
    dict
        PCA-based spread, elongation, and orientation measures.
    """
    C = np.asarray(centers_xyz, dtype=np.float64)

    if len(C) <= 1:
        return {
            "pca_major_spread": np.nan,
            "pca_minor_spread": np.nan,
            "pca_elongation": np.nan,
            "pca_major_axis_angle_degrees": np.nan,
        }

    # Retain horizontal coordinates only: x and z
    C_floor = C[:, [0, 2]]

    # Remove invalid performer positions
    C_floor = C_floor[np.all(np.isfinite(C_floor), axis=1)]

    if len(C_floor) <= 1:
        return {
            "pca_major_spread": np.nan,
            "pca_minor_spread": np.nan,
            "pca_elongation": np.nan,
            "pca_major_axis_angle_degrees": np.nan,
        }

    # Centre positions around their arithmetic mean
    Q = C_floor - C_floor.mean(axis=0)

    # Covariance matrix of the x-z positions
    cov = np.cov(Q, rowvar=False)

    # Eigenvalues and eigenvectors of the covariance matrix
    eigvals, eigvecs = np.linalg.eigh(cov)

    # Sort from largest to smallest variance
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Standard deviations along the principal axes
    major = np.sqrt(max(eigvals[0], 0.0))
    minor = np.sqrt(max(eigvals[1], 0.0))

    # Ratio of major-axis to minor-axis spread
    elongation = major / minor if minor > 1e-12 else np.nan

    # Orientation of the major axis in the x-z plane
    major_axis = eigvecs[:, 0]
    angle = np.degrees(
        np.arctan2(major_axis[1], major_axis[0])
    )

    # PCA axes are undirected, so fold the angle into [-90°, 90°]
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180

    return {
        "pca_major_spread": float(major),
        "pca_minor_spread": float(minor),
        "pca_elongation": float(elongation),
        "pca_major_axis_angle_degrees": float(angle),
    }


#################################
## SUMMARY FUNCTION FOR SPREAD ##
#################################

def compute_spatial_metrics(centers_xyz):
    """
    Compute spatial metrics for performer positions.
    Horizontal metrics are computed on the x-z floor plane.
    Vertical metrics are computed on the y axis.
    """
    if len(centers_xyz) <= 1:
        return {
            "median_spread": np.nan,
            "median_centroid_spread": np.nan,
            "median_mst_spread": np.nan,
            "vertical_span": np.nan,
            "vertical_spread": np.nan,
            **{
                k: np.nan for k in [
                    "pca_major_spread",
                    "pca_minor_spread",
                    "pca_elongation",
                    "pca_major_axis_angle_degrees",
                ]
            }
        }

    metrics = {
        "median_spread": median_distance_between_actors(centers_xyz),
        "median_centroid_spread": median_centroid_spread(centers_xyz),
        "median_mst_spread": median_mst_edge_distance(centers_xyz),
        "vertical_span": vertical_span(centers_xyz),
        "vertical_spread": vertical_spread(centers_xyz),
        **actor_pca_shape(centers_xyz),
    }

    return metrics


#################################
### Centre-periphery metrics ####
#################################

def get_floor_positions(list_of_centers_xyz):
    """
    Flatten a list of actor-position arrays into one x-z array.
    Input can be all actor positions from all photos in one performance.
    """
    points = []

    for centers_xyz in list_of_centers_xyz:
        C = np.asarray(centers_xyz, dtype=np.float64)

        if C.ndim != 2 or C.shape[1] < 3:
            continue

        C_floor = C[:, [0, 2]]
        C_floor = C_floor[np.all(np.isfinite(C_floor), axis=1)]

        if len(C_floor) > 0:
            points.append(C_floor)

    if not points:
        return np.empty((0, 2))

    return np.vstack(points)


def compute_occupied_center_reference(list_of_centers_xyz, radius_quantile=0.90):
    """
    Compute robust performance-level centre and observed occupied radius.
    """
    P = get_floor_positions(list_of_centers_xyz)

    if len(P) == 0:
        return {
            "center": np.array([np.nan, np.nan]),
            "radius": np.nan,
        }

    center = np.median(P, axis=0)
    distances = np.linalg.norm(P - center, axis=1)

    radius = np.quantile(distances, radius_quantile)

    return {
        "center": center,
        "radius": radius,
    }


def center_periphery_metrics(
    centers_xyz,
    reference_center,
    reference_radius=None,
):
    C = np.asarray(centers_xyz, dtype=np.float64)

    empty = {
        "median_distance_to_reference_center": np.nan,
        "mean_distance_to_reference_center": np.nan,
        "max_distance_to_reference_center": np.nan,
        "relative_peripherality": np.nan,
    }

    if C.ndim != 2 or C.shape[1] < 3 or len(C) == 0:
        return empty

    C_floor = C[:, [0, 2]]
    C_floor = C_floor[np.all(np.isfinite(C_floor), axis=1)]

    if len(C_floor) == 0:
        return empty

    reference_center = np.asarray(reference_center, dtype=np.float64)

    if reference_center.shape != (2,) or not np.all(np.isfinite(reference_center)):
        return empty

    distances = np.linalg.norm(C_floor - reference_center, axis=1)

    median_dist = float(np.median(distances))

    if (
        reference_radius is not None
        and np.isfinite(reference_radius)
        and reference_radius > 0
    ):
        relative_peripherality = float(median_dist / reference_radius)
    else:
        relative_peripherality = np.nan

    return {
        "median_distance_to_reference_center": median_dist,
        "mean_distance_to_reference_center": float(np.mean(distances)),
        "max_distance_to_reference_center": float(np.max(distances)),
        "relative_peripherality": relative_peripherality,
    }



#################################
### Orientation metrics #########
#################################


def orientation_polarisation(forward_dirs_xyz, min_horizontal_norm=1e-8):
    """
    Compute the orientation polarisation of performers on the horizontal
    x-z plane.

    Polarisation is the magnitude of the mean unit forward-direction vector:

        P = ||mean(u_i)||

    Parameters
    ----------
    forward_dirs_xyz : array-like, shape (n_performers, 3)
        Performer forward-direction vectors in VGGT world coordinates.

    min_horizontal_norm : float, default=1e-8
        Minimum norm required for a direction after projection onto the
        x-z plane. Directions below this threshold are discarded.

    Returns
    -------
    float
        Orientation polarisation in the interval [0, 1].

        - 1 indicates that performers face the same direction.
        - Values near 0 indicate dispersed or mutually opposing directions.
        - Returns 0 if fewer than two valid directions are available.
    """
    D = np.asarray(forward_dirs_xyz, dtype=np.float64)

    if len(D) <= 1:
        return np.nan

    # Retain horizontal stage components only
    D_floor = D[:, [0, 2]]

    # Remove invalid directions
    D_floor = D_floor[np.all(np.isfinite(D_floor), axis=1)]

    if len(D_floor) <= 1:
        return np.nan

    # Remove directions with an unstable horizontal projection
    norms = np.linalg.norm(D_floor, axis=1)
    valid = norms > min_horizontal_norm

    D_floor = D_floor[valid]
    norms = norms[valid]

    if len(D_floor) <= 1:
        return np.nan

    # Normalise each direction independently
    unit_directions = D_floor / norms[:, None]

    # Magnitude of the mean orientation vector
    mean_direction = np.mean(unit_directions, axis=0)
    polarisation = np.linalg.norm(mean_direction)

    # Protect against minor floating-point excursions above 1
    return float(np.clip(polarisation, 0.0, 1.0))