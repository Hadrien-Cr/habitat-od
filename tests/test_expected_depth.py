"""
common/env_utils/visibility_utils.py's expected object depth: entry_depths of a box_shape or hull_shape along the
crop_rays of a frame's 2D box, a lower bound of the depth of anything inside the solid. A unit cube 3 m ahead of a camera
at the origin looking down -z shows its front face 2.5 m deep at the center pixel and over its projected square only;
the hull of its corners gives the same depths; a crop's depths are the full frame's over the crop; and points sampled
inside a rotated box are never nearer than the bound along their own ray (it holds per ray: a pixel's center ray can
enter the box beyond a point elsewhere in the pixel). Pure numpy, no simulator.
"""

import numpy as np
import quaternion

from common.env_utils.visibility_utils import box_shape, crop_rays, entry_depths, hull_shape

_SIZE, _HFOV = 101, 90.0
_CAMERA = np.zeros(3)
_LOOKING_DOWN_MINUS_Z = quaternion.one
_CUBE = box_shape(np.array([0.0, 0.0, -3.0]), np.ones(3), np.eye(3))


def full_frame_depths(shape):
    return entry_depths(shape, _CAMERA, crop_rays(_LOOKING_DOWN_MINUS_Z, (_SIZE, _SIZE), _HFOV, (0, 0, _SIZE, _SIZE)))


def test_cube_front_face_depth_over_its_projected_square():
    depths = full_frame_depths(_CUBE)
    assert np.isclose(depths[_SIZE // 2, _SIZE // 2], 2.5)
    assert np.isinf(depths[0, 0])
    half_width_px = (_SIZE / 2) * 0.5 / 2.5
    assert abs(np.isfinite(depths[_SIZE // 2]).sum() - 2 * half_width_px) <= 2
    assert np.allclose(depths[np.isfinite(depths)], 2.5)


def test_hull_of_cube_corners_matches_cube():
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-3.5, -2.5)])
    assert np.allclose(full_frame_depths(hull_shape(corners)), full_frame_depths(_CUBE))


def test_crop_is_the_full_frame_over_its_box():
    crop = (40, 45, 70, 58)
    cropped = entry_depths(_CUBE, _CAMERA, crop_rays(_LOOKING_DOWN_MINUS_Z, (_SIZE, _SIZE), _HFOV, crop))
    assert np.array_equal(cropped, full_frame_depths(_CUBE)[45:58, 40:70])


def test_points_inside_rotated_box_never_nearer_than_bound():
    rotation = quaternion.as_rotation_matrix(quaternion.from_rotation_vector([0.3, 0.8, -0.2]))
    center, extents = np.array([0.4, -0.2, -2.5]), np.array([0.6, 0.3, 0.9])
    points = center + (np.random.default_rng(0).uniform(-0.5, 0.5, (2000, 3)) * extents) @ rotation.T
    point_depths = -points[:, 2]
    bounds = entry_depths(box_shape(center, extents, rotation), _CAMERA, points / point_depths[:, None])
    assert np.all(bounds <= point_depths + 1e-9)
