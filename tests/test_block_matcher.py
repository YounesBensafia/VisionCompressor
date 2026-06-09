import cv2
import numpy as np
from visioncompressor.core.block_matcher import (
    process_block,
    get_box_cor_from_center,
    pad_image_to_block_size,
    calculate_search_area,
    generate_search_points,
)
from visioncompressor.utils.mse import mse


def test_mse():
    a = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    b = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    assert mse(a, b) == 0.0

    c = np.array([[0, 0], [0, 0]], dtype=np.uint8)
    assert mse(a, c) == np.mean([1, 4, 9, 16])


def test_get_box_cor_from_center():
    box = get_box_cor_from_center((10, 10), 16)
    assert box == ((2, 2), (18, 18))

    box = get_box_cor_from_center((8, 8), 8)
    assert box == ((4, 4), (12, 12))


def test_pad_image_to_block_size():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    padded = pad_image_to_block_size(img, 16)
    assert padded.shape == (16, 16, 3)

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    padded = pad_image_to_block_size(img, 16)
    assert padded.shape == (16, 16, 3)
    assert padded is img


def test_calculate_search_area():
    source = np.zeros((100, 100, 3), dtype=np.uint8)
    x1, y1, x2, y2 = calculate_search_area(source, 10, 10, 16, 64)
    assert x1 == 0
    assert y1 == 0
    assert x2 == 90
    assert y2 == 90

    x1, y1, x2, y2 = calculate_search_area(source, 50, 50, 16, 64)
    assert x1 == 0
    assert y1 == 0
    assert x2 == 100
    assert y2 == 100


def test_generate_search_points():
    points = generate_search_points(32, (50, 50))
    assert len(points) == 9
    assert (50, 50) in points
    assert (18, 18) in points
    assert (82, 82) in points


def test_process_block_returns_valid_result():
    img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    result = process_block(img, img, 16, 16)
    assert result is not None
    motion_vector, residual = result
    assert len(motion_vector) == 2
    assert residual is not None


def test_process_block_zero_residual_uniform_below_threshold():
    img = np.ones((64, 64, 3), dtype=np.uint8) * 128
    _, residual = process_block(img, img, 16, 16, threshold=999)
    assert np.all(residual == 0)


def test_process_block_all_modes():
    src = np.zeros((64, 64, 3), dtype=np.uint8)
    tgt = np.ones((64, 64, 3), dtype=np.uint8) * 255
    for mode in ["ycbcr", "bgr", "y_only"]:
        result = process_block(src, tgt, 16, 16, mode=mode)
        assert result is not None
        assert result[0] is not None


def test_process_block_edge_blocks():
    src = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    tgt = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    for bx, by in [(0, 0), (16, 16)]:
        result = process_block(src, tgt, bx, by)
        assert result is not None
        assert result[0] is not None


def test_motion_vector_within_search_bounds():
    h, w = 64, 64
    src = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    shift = 4
    tgt = np.zeros_like(src)
    tgt[shift:, shift:] = src[:h-shift, :w-shift]

    result = process_block(tgt, src, 16, 16, search_padding=32)
    assert result is not None
    mv, _ = result
    # motion vector should be within search bounds
    assert -32 <= mv[0] <= 32
    assert -32 <= mv[1] <= 32


def test_process_block_no_crash_on_various_sizes():
    for size in [32, 48, 64, 96]:
        src = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
        tgt = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
        result = process_block(src, tgt, 0, 0)
        assert result is not None
        assert result[0] is not None
