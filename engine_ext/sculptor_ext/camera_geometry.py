"""Camera projection and preprocessing geometry for region refinement.

Mesh vertices live in the grid frame, inside [-0.5, 0.5]^3. The camera sits on
the +z axis and looks toward -z, with image right along +x and image up along
+y. These functions map grid-frame points to pixels of the preprocessed image,
and map pixel coordinates between the original photo and that image.

The preprocessing steps repeat trellmlx/preprocess.py. That file is not
edited, so any change upstream must be mirrored here.
"""

import math

import numpy as np
from PIL import Image


def project(points, camera, size):
    """Project grid-frame points into pixels of a size x size image.

    Args:
        points: [N, 3] array in the grid frame.
        camera: dict with camera_angle_x (radians) and distance, as in camera.json.
        size: image side in pixels, R.

    Returns:
        (u, v, depth): pixel column, pixel row (top to bottom) and depth from the
        camera, each an [N] float array.
    """
    points = np.asarray(points, dtype=np.float64)
    fov = float(camera["camera_angle_x"])
    d = float(camera["distance"])
    f = size / (2.0 * math.tan(fov / 2.0))
    depth = d - points[:, 2]
    u = f * points[:, 0] / depth + size / 2.0
    v = -f * points[:, 1] / depth + size / 2.0
    return u, v, depth


def project_axes(xs, ys, zs, camera, size):
    """Project a grid of points given by three 1-D axes, with broadcasting.

    Equivalent to project() on every (x, y, z) combination, without building
    the N x 3 array. Each argument may be shaped for broadcasting, for example
    xs[:, None, None], ys[None, :, None], zs[None, None, :].
    """
    fov = float(camera["camera_angle_x"])
    d = float(camera["distance"])
    f = size / (2.0 * math.tan(fov / 2.0))
    depth = d - np.asarray(zs, dtype=np.float32)
    u = f * np.asarray(xs, dtype=np.float32) / depth + size / 2.0
    v = -f * np.asarray(ys, dtype=np.float32) / depth + size / 2.0
    return u, v


def focal_length(camera, size):
    """Focal length in pixels for an image of side size."""
    return size / (2.0 * math.tan(float(camera["camera_angle_x"]) / 2.0))


def preprocess_geometry(original_path, max_size=1024, crop_scale=1.1):
    """Recompute the preprocessing transform for an original photo.

    Returns a dict with:
        scale: s0, the downscale factor applied before background removal.
        crop: [x0, y0, x1, y1] in downscaled pixels (floats, as preprocess_image
            passes them to PIL).
        size: R, the side of the preprocessed image in pixels.
        alpha: the downscaled image's alpha as a uint8 array.
    """
    img = Image.open(original_path)
    has_alpha = False
    if img.mode == "RGBA":
        if not np.all(np.array(img)[:, :, 3] == 255):
            has_alpha = True

    scale = min(1.0, max_size / max(img.size))
    if scale < 1:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    if has_alpha:
        output = img
    else:
        from rembg import remove  # imported here so RGBA inputs need no model

        output = remove(img.convert("RGB"))

    alpha = np.array(output)[:, :, 3]
    foreground = np.argwhere(alpha > 0.8 * 255)
    if len(foreground) == 0:
        raise ValueError("rembg found no foreground in the image")
    y_min, x_min = foreground.min(axis=0)
    y_max, x_max = foreground.max(axis=0)
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    side = int(max(x_max - x_min, y_max - y_min) * crop_scale)
    crop = [
        float(center_x - side // 2),
        float(center_y - side // 2),
        float(center_x + side // 2),
        float(center_y + side // 2),
    ]
    return {
        "scale": float(scale),
        "crop": crop,
        # PIL keeps the crop's float width, so the saved image is one pixel
        # narrower than side when the centre is fractional.
        "size": int(round(crop[2] - crop[0])),
        "alpha": alpha.astype(np.uint8),
    }


def original_to_preprocessed(points, meta):
    """Map [N, 2] pixel coordinates in the original photo to the preprocessed image."""
    points = np.asarray(points, dtype=np.float64)
    x0, y0 = meta["crop"][0], meta["crop"][1]
    return points * meta["scale"] - np.array([x0, y0])


def preprocessed_to_original(points, meta):
    """Inverse of original_to_preprocessed."""
    points = np.asarray(points, dtype=np.float64)
    x0, y0 = meta["crop"][0], meta["crop"][1]
    return (points + np.array([x0, y0])) / meta["scale"]
