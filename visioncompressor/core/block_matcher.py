import cv2
import numpy as np
from visioncompressor.utils.mse import mse
from visioncompressor.core.types import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_SEARCH_PADDING,
    DEFAULT_THRESHOLD,
    DEFAULT_STEP,
)


def get_box_cor_from_center(center, block_size):
    x, y = center
    half = block_size // 2
    return ((int(x - half), int(y - half)), (int(x + half), int(y + half)))


def pad_image_to_block_size(image, block_size):
    h, w = image.shape[:2]
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size
    if pad_h == 0 and pad_w == 0:
        return image
    return cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)


def calculate_search_area(source_image, block_x, block_y, block_size, search_padding):
    search_area_x1 = max(0, block_x - search_padding)
    search_area_y1 = max(0, block_y - search_padding)
    search_area_x2 = min(source_image.shape[1], block_x + block_size + search_padding)
    search_area_y2 = min(source_image.shape[0], block_y + block_size + search_padding)
    return search_area_x1, search_area_y1, search_area_x2, search_area_y2


def generate_search_points(step, center):
    x1, y1 = center
    return [
        (x1, y1),
        (x1 - step, y1 - step),
        (x1, y1 - step),
        (x1 + step, y1 - step),
        (x1 - step, y1),
        (x1 + step, y1),
        (x1 - step, y1 + step),
        (x1, y1 + step),
        (x1 + step, y1 + step),
    ]


def convert_to_ycrcb(target_block, search_area):
    target_block_ycrcb = cv2.cvtColor(target_block, cv2.COLOR_BGR2YCrCb)
    search_area_ycrcb = cv2.cvtColor(search_area, cv2.COLOR_BGR2YCrCb)
    target_y = target_block_ycrcb[:, :, 0]
    search_area_y = search_area_ycrcb[:, :, 0]
    return target_block_ycrcb, search_area_ycrcb, target_y, search_area_y


def evaluate_search_points(
    search_area_x1,
    search_area_y1,
    search_area,
    target_block_bgr,
    target_block_ycrcb,
    search_area_ycrcb,
    target_y,
    search_area_y,
    min_mse,
    points,
    current_center,
    current_best_position,
    current_best_residual,
    block_size,
    mode,
):
    best_center = current_center
    best_match_position = current_best_position
    best_residual = current_best_residual

    for p in points:
        box = get_box_cor_from_center(p, block_size)
        if (
            box[0][1] < 0
            or box[0][0] < 0
            or box[1][1] > search_area.shape[0]
            or box[1][0] > search_area.shape[1]
        ):
            continue

        window_y = search_area_y[box[0][1] : box[1][1], box[0][0] : box[1][0]]
        window_ycrcb = search_area_ycrcb[box[0][1] : box[1][1], box[0][0] : box[1][0]]

        if window_y.shape != target_y.shape:
            continue

        error = mse(target_y, window_y)
        if error < min_mse:
            min_mse = error
            best_match_position = (
                box[0][0] + search_area_x1,
                box[0][1] + search_area_y1,
            )
            if mode == "y_only":
                best_residual = target_y.astype(np.int16) - window_y.astype(np.int16)
            elif mode == "bgr":
                window_bgr = search_area[
                    box[0][1] : box[1][1], box[0][0] : box[1][0]
                ]
                best_residual = target_block_bgr.astype(np.int16) - window_bgr.astype(
                    np.int16
                )
            else:
                best_residual = target_block_ycrcb.astype(np.int16) - window_ycrcb.astype(
                    np.int16
                )
            best_center = p

    return min_mse, best_match_position, best_residual, best_center


def process_block(
    source_image,
    target_image,
    block_x,
    block_y,
    block_size=DEFAULT_BLOCK_SIZE,
    search_padding=DEFAULT_SEARCH_PADDING,
    threshold=DEFAULT_THRESHOLD,
    mode="ycbcr",
):
    target_block_bgr = target_image[
        block_y : block_y + block_size, block_x : block_x + block_size
    ]

    search_area_x1, search_area_y1, search_area_x2, search_area_y2 = (
        calculate_search_area(source_image, block_x, block_y, block_size, search_padding)
    )

    search_area = source_image[
        search_area_y1:search_area_y2, search_area_x1:search_area_x2
    ]

    target_block_ycrcb, search_area_ycrcb, target_y, search_area_y = (
        convert_to_ycrcb(target_block_bgr, search_area)
    )

    min_mse = float("inf")
    best_match_position = None
    best_residual = None

    step = DEFAULT_STEP
    h, w = search_area.shape[:2]
    p1 = int(h // 2), int(w // 2)

    while step > 1:
        points = generate_search_points(step, p1)
        min_mse, best_match_position, best_residual, p1 = evaluate_search_points(
            search_area_x1,
            search_area_y1,
            search_area,
            target_block_bgr,
            target_block_ycrcb,
            search_area_ycrcb,
            target_y,
            search_area_y,
            min_mse,
            points,
            p1,
            best_match_position,
            best_residual,
            block_size,
            mode,
        )
        step = step / 2

    if best_match_position is not None:
        motion_vector = (
            best_match_position[0] - block_x,
            best_match_position[1] - block_y,
        )
        if min_mse < threshold and best_residual is not None:
            if mode == "y_only":
                residual = np.zeros((block_size, block_size), dtype=np.int16)
            else:
                residual = np.zeros((block_size, block_size, 3), dtype=np.int16)
        else:
            residual = best_residual
        return motion_vector, residual

    return None, None
