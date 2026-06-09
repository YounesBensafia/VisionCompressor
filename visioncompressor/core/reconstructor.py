import cv2
import numpy as np
import os
from visioncompressor.core.block_matcher import (
    process_block,
    pad_image_to_block_size,
    get_box_cor_from_center,
)
from visioncompressor.core.types import DEFAULT_BLOCK_SIZE


def reconstruct_single_block(
    source_image, motion_vector, residual, block_x, block_y, block_size, mode
):
    source_x = block_x + motion_vector[0]
    source_y = block_y + motion_vector[1]
    best_match_block = source_image[
        source_y : source_y + block_size, source_x : source_x + block_size
    ]

    if mode == "y_only":
        best_match_ycrcb = cv2.cvtColor(best_match_block, cv2.COLOR_BGR2YCrCb)
        reconstructed_y = np.clip(
            best_match_ycrcb[:, :, 0].astype(np.int16) + residual, 0, 255
        ).astype("uint8")
        return cv2.merge([reconstructed_y, reconstructed_y, reconstructed_y])
    elif mode == "bgr":
        return np.clip(
            best_match_block.astype(np.int16) + residual.astype(np.int16), 0, 255
        ).astype("uint8")
    else:
        best_match_ycrcb = cv2.cvtColor(best_match_block, cv2.COLOR_BGR2YCrCb)
        reconstructed_ycrcb = np.clip(
            best_match_ycrcb.astype(np.int16) + residual, 0, 255
        ).astype("uint8")
        return cv2.cvtColor(reconstructed_ycrcb, cv2.COLOR_YCrCb2BGR)


def process_pframe(
    source_image,
    target_image,
    threshold=24,
    block_size=DEFAULT_BLOCK_SIZE,
    padding=64,
    mode="ycbcr",
):
    padded_source = pad_image_to_block_size(source_image, block_size)
    padded_target = pad_image_to_block_size(target_image, block_size)

    blocks_vertical = padded_target.shape[0] // block_size
    blocks_horizontal = padded_target.shape[1] // block_size

    if mode == "y_only":
        residual_image = np.zeros(
            (padded_target.shape[0], padded_target.shape[1]), dtype=np.int16
        )
    else:
        residual_image = np.zeros_like(padded_target, dtype=np.int16)
    motion_vectors = []

    for by in range(blocks_vertical):
        for bx in range(blocks_horizontal):
            y = by * block_size
            x = bx * block_size

            result = process_block(
                padded_source,
                padded_target,
                x,
                y,
                block_size=block_size,
                search_padding=padding,
                threshold=threshold,
                mode=mode,
            )

            if result is not None:
                motion_vector, residual = result
                motion_vectors.append(motion_vector)

                if mode == "y_only":
                    residual_image[y : y + block_size, x : x + block_size] = residual
                else:
                    residual_image[y : y + block_size, x : x + block_size] = residual

    reconstructed_image = np.zeros_like(padded_source)
    for by in range(blocks_vertical):
        for bx in range(blocks_horizontal):
            y = by * block_size
            x = bx * block_size
            motion_vector = motion_vectors[by * blocks_horizontal + bx]
            residual = residual_image[
                y : y + block_size, x : x + block_size
            ]
            block = reconstruct_single_block(
                padded_source, motion_vector, residual, x, y, block_size, mode
            )
            reconstructed_image[y : y + block_size, x : x + block_size] = block

    return reconstructed_image, residual_image


def process_all_frames(
    image_folder,
    output_folder,
    threshold=24,
    block_size=DEFAULT_BLOCK_SIZE,
    padding=64,
    mode="ycbcr",
):
    image_files = sorted(
        os.listdir(image_folder),
        key=lambda x: int(os.path.splitext(x)[0]),
    )

    residuals_folder = os.path.join(output_folder, "residuals")
    reconstructed_folder = os.path.join(output_folder, "reconstructed")
    os.makedirs(residuals_folder, exist_ok=True)
    os.makedirs(reconstructed_folder, exist_ok=True)

    first_image_path = os.path.join(image_folder, image_files[0])
    first_image = cv2.imread(first_image_path)
    first_reconstructed_path = os.path.join(
        reconstructed_folder, "reconstructed_0.png"
    )
    cv2.imwrite(first_reconstructed_path, first_image)

    for i in range(len(image_files) - 1):
        source_path = os.path.join(reconstructed_folder, f"reconstructed_{i}.png")
        target_path = os.path.join(image_folder, image_files[i + 1])

        source_image = cv2.imread(source_path)
        target_image = cv2.imread(target_path)

        reconstructed, residual = process_pframe(
            source_image,
            target_image,
            threshold=threshold,
            block_size=block_size,
            padding=padding,
            mode=mode,
        )

        if mode == "y_only":
            residual_display = np.abs(residual).astype(np.uint8)
        else:
            residual_8u = cv2.convertScaleAbs(residual)
            residual_display = cv2.cvtColor(residual_8u, cv2.COLOR_YCrCb2RGB)
            residual_display = cv2.cvtColor(residual_display, cv2.COLOR_RGB2GRAY)

        cv2.imwrite(
            os.path.join(residuals_folder, f"residual_{i+1}.png"), residual_display
        )
        cv2.imwrite(
            os.path.join(reconstructed_folder, f"reconstructed_{i+1}.png"),
            reconstructed,
        )


def create_video_from_reconstructed(
    reconstructed_folder,
    output_video,
    fps=30,
):
    image_files = sorted(
        os.listdir(reconstructed_folder),
        key=lambda x: int(os.path.splitext(x)[0].split("_")[-1]),
    )

    if not image_files:
        print("No reconstructed images found.")
        return

    first_image_path = os.path.join(reconstructed_folder, image_files[0])
    first_frame = cv2.imread(first_image_path)
    height, width = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    for image_file in image_files:
        image_path = os.path.join(reconstructed_folder, image_file)
        frame = cv2.imread(image_path)
        video_writer.write(frame)
        cv2.imshow("Reconstructed Video", frame)
        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
            break

    video_writer.release()
    cv2.destroyAllWindows()
    print(f"Video saved as {output_video}")
