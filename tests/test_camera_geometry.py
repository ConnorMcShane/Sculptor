import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine_ext"))

from sculptor_ext.camera_geometry import (  # noqa: E402
    original_to_preprocessed,
    preprocessed_to_original,
    project,
)

CAMERA = {"camera_angle_x": 0.8575560450553894, "distance": 1.0937500142266299}
R = 512


def test_origin_projects_to_centre():
    u, v, _ = project(np.array([[0.0, 0.0, 0.0]]), CAMERA, R)
    assert np.allclose(u, R / 2)
    assert np.allclose(v, R / 2)


def test_positive_x_is_right_and_positive_y_is_up():
    u, v, _ = project(np.array([[0.1, 0.1, 0.0]]), CAMERA, R)
    assert u[0] > R / 2
    assert v[0] < R / 2


def test_geometry_round_trip():
    meta = {"scale": 0.6667, "crop": [-167.5, -39.5, 938.5, 1066.5]}
    points = np.array([[10.0, 20.0], [300.5, 77.25], [1023.0, 1535.0]])
    back = preprocessed_to_original(original_to_preprocessed(points, meta), meta)
    assert np.allclose(back, points)
