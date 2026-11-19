"""MHR70 body joint indices and anatomical connections used by the viewers.

Factual index conventions extracted from the existing SAM-3D-Body MHR70 metadata.
No model code, weights, images or research measurements are included.
"""

MAIN_BODY_KPS = {'nose': 0, 'left_eye': 1, 'right_eye': 2, 'left_ear': 3, 'right_ear': 4, 'left_shoulder': 5, 'right_shoulder': 6, 'left_elbow': 7, 'right_elbow': 8, 'left_hip': 9, 'right_hip': 10, 'left_knee': 11, 'right_knee': 12, 'left_ankle': 13, 'right_ankle': 14, 'right_wrist': 41, 'left_wrist': 62}
MAIN_SKELETON_EDGES = [(13, 11), (11, 9), (14, 12), (12, 10), (9, 10), (5, 9), (6, 10), (5, 6), (5, 7), (6, 8), (7, 62), (8, 41), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
