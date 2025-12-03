"""
CLI tool for removing lighting from images using FAL AI.

Usage:
    uv run remove_lighting.py <image_path> [--output <output_path>]
"""

import os
import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import requests
import typer
from dotenv import load_dotenv
from PIL import Image
import fal_client

# Load environment variables
load_dotenv()

app = typer.Typer(help="Remove lighting from images using FAL AI")


def downscale_to_2k(image: Image.Image) -> Image.Image:
    """Downscale image to 2K resolution (max 2048px on longest side) while maintaining aspect ratio."""
    max_size = 2048
    width, height = image.size

    if width <= max_size and height <= max_size:
        return image

    if width > height:
        new_width = max_size
        new_height = int(height * (max_size / width))
    else:
        new_height = max_size
        new_width = int(width * (max_size / height))

    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def image_to_jpeg_bytes(image: Image.Image, quality: int = 95) -> bytes:
    """Convert PIL Image to JPEG bytes."""
    buffer = io.BytesIO()
    # Convert to RGB if necessary (e.g., from RGBA or other modes)
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return buffer.read()


def align_images(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Align source image to target using feature matching and homography.

    Args:
        source: Image to be aligned (will be warped)
        target: Reference image to align to

    Returns:
        Aligned source image with same dimensions as target
    """
    # Convert to grayscale for feature detection
    source_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)

    # Detect ORB features
    orb = cv2.ORB_create(5000)
    kp1, desc1 = orb.detectAndCompute(source_gray, None)
    kp2, desc2 = orb.detectAndCompute(target_gray, None)

    if desc1 is None or desc2 is None or len(kp1) < 4 or len(kp2) < 4:
        typer.echo("Warning: Not enough features found, using simple resize")
        return cv2.resize(source, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_CUBIC)

    # Match features
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(desc1, desc2)
    matches = sorted(matches, key=lambda x: x.distance)

    if len(matches) < 4:
        typer.echo("Warning: Not enough matches found, using simple resize")
        return cv2.resize(source, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_CUBIC)

    # Use top matches
    good_matches = matches[:min(100, len(matches))]

    # Extract matched keypoints
    src_pts = np.float32(
        [kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32(
        [kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # Find homography
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H is None:
        typer.echo("Warning: Could not find homography, using simple resize")
        return cv2.resize(source, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_CUBIC)

    # Warp source to align with target
    aligned = cv2.warpPerspective(
        source, H, (target.shape[1], target.shape[0]))

    inliers = mask.sum() if mask is not None else 0
    typer.echo(f"Alignment: {inliers}/{len(good_matches)} inlier matches")

    return aligned


def guided_filter_upscale(
    processed_image: np.ndarray,
    guide_image: np.ndarray,
    downscaled_original: np.ndarray,
    radius: int = 8,
    eps: float = 0.01
) -> np.ndarray:
    """
    Upscale processed image using guided filtering with detail transfer.

    This approach:
    1. Aligns the processed image to the downscaled original
    2. Computes the color/lighting difference (ratio) between processed and original
    3. Upscales this difference map
    4. Applies guided filtering to smooth the difference while preserving edges
    5. Applies the filtered difference to the high-res original

    Args:
        processed_image: The processed (low-res) image from FAL
        guide_image: The original high-res image to use as guide
        downscaled_original: The downscaled version of the original (same scale as processed)
        radius: Radius of the guided filter
        eps: Regularization parameter (smaller = more edge-preserving)

    Returns:
        High-res image with lighting changes from processed but details from original
    """
    target_height, target_width = guide_image.shape[:2]
    ds_height, ds_width = downscaled_original.shape[:2]

    # Step 1: Align processed image to downscaled original
    typer.echo("  Aligning processed image to original...")
    aligned_processed = align_images(processed_image, downscaled_original)

    # Step 2: Compute the color ratio/difference in LAB space for better color handling
    # Convert to float
    aligned_float = aligned_processed.astype(np.float32)
    ds_orig_float = downscaled_original.astype(np.float32)

    # Compute ratio (multiplicative difference) with safety for division
    # This captures "how much darker/lighter" each pixel became
    epsilon = 1.0  # Prevent division by zero
    ratio = (aligned_float + epsilon) / (ds_orig_float + epsilon)

    # Clip extreme ratios to prevent artifacts
    ratio = np.clip(ratio, 0.2, 5.0)

    # Step 3: Upscale the ratio map to full resolution
    ratio_upscaled = cv2.resize(
        ratio, (target_width, target_height), interpolation=cv2.INTER_LINEAR)

    # Step 4: Apply guided filter to smooth the ratio while preserving edges from original
    guide_float = guide_image.astype(np.float32) / 255.0
    guide_gray = cv2.cvtColor(guide_float, cv2.COLOR_BGR2GRAY)

    ratio_filtered = np.zeros_like(ratio_upscaled)
    for i in range(3):
        ratio_filtered[:, :, i] = cv2.ximgproc.guidedFilter(
            guide=guide_gray,
            src=ratio_upscaled[:, :, i],
            radius=radius,
            eps=eps
        )

    # Step 5: Apply the filtered ratio to the high-res original
    guide_float_full = guide_image.astype(np.float32)
    result_float = guide_float_full * ratio_filtered

    # Clip and convert back to uint8
    result = np.clip(result_float, 0, 255).astype(np.uint8)

    return result


def process_with_fal(image_path: Path) -> str:
    """
    Upload image to FAL and process with remove-lighting endpoint.

    Returns:
        URL of the processed image
    """
    # Set up FAL API key
    api_key = os.getenv("FAL_API_KEY")
    if not api_key:
        raise ValueError("FAL_API_KEY not found in environment variables")

    os.environ["FAL_KEY"] = api_key

    typer.echo("Uploading image to FAL...")
    image_url = fal_client.upload_file(str(image_path))
    typer.echo(f"Uploaded: {image_url}")

    typer.echo("Processing with remove-lighting model...")

    def on_queue_update(update):
        if isinstance(update, fal_client.InProgress):
            for log in update.logs:
                typer.echo(f"  {log['message']}")

    result = fal_client.subscribe(
        "fal-ai/qwen-image-edit-plus-lora-gallery/remove-lighting",
        arguments={
            "image_urls": [image_url],
            "output_format": "png",
            "num_images": 1,
        },
        with_logs=True,
        on_queue_update=on_queue_update,
    )

    if not result.get("images"):
        raise ValueError("No images returned from FAL API")

    return result["images"][0]["url"]


def download_image(url: str) -> np.ndarray:
    """Download image from URL and return as numpy array (BGR)."""
    response = requests.get(url)
    response.raise_for_status()

    image_array = np.frombuffer(response.content, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Failed to decode downloaded image")

    return image


@app.command()
def main(
    image_path: Path = typer.Argument(
        ...,
        help="Path to the input image",
        exists=True,
        readable=True,
    ),
    output: Path = typer.Option(
        None,
        "--output", "-o",
        help="Output path for the processed image. Defaults to <input>_delighted.png",
    ),
    filter_radius: int = typer.Option(
        8,
        "--radius", "-r",
        help="Radius for guided filter (larger = smoother)",
    ),
    filter_eps: float = typer.Option(
        0.01,
        "--eps", "-e",
        help="Epsilon for guided filter (smaller = more edge-preserving)",
    ),
):
    """
    Remove lighting from an image using FAL AI's remove-lighting model.

    The image is downscaled to 2K, processed by FAL, then upscaled back
    to original resolution using guided filtering with the original as guide.
    """
    # Determine output path
    if output is None:
        output = image_path.parent / f"{image_path.stem}_delighted.png"

    typer.echo(f"Processing: {image_path}")

    # Load original image
    typer.echo("Loading original image...")
    original_pil = Image.open(image_path)
    original_size = original_pil.size
    typer.echo(f"Original size: {original_size[0]}x{original_size[1]}")

    # Keep original as numpy array for guided filtering (convert to BGR for OpenCV)
    original_rgb = original_pil.convert("RGB")
    original_np = np.array(original_rgb)
    original_bgr = cv2.cvtColor(original_np, cv2.COLOR_RGB2BGR)

    # Downscale to 2K
    typer.echo("Downscaling to 2K...")
    downscaled = downscale_to_2k(original_pil)
    downscaled_size = downscaled.size
    typer.echo(f"Downscaled size: {downscaled_size[0]}x{downscaled_size[1]}")

    # Keep downscaled as numpy for alignment
    downscaled_rgb = downscaled.convert("RGB")
    downscaled_np = np.array(downscaled_rgb)
    downscaled_bgr = cv2.cvtColor(downscaled_np, cv2.COLOR_RGB2BGR)

    # Save downscaled as temporary JPEG for upload
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        if downscaled.mode != "RGB":
            downscaled = downscaled.convert("RGB")
        downscaled.save(tmp_path, format="JPEG", quality=95)

    try:
        # Process with FAL
        processed_url = process_with_fal(tmp_path)
        typer.echo(f"Processed image URL: {processed_url}")

        # Download processed image
        typer.echo("Downloading processed image...")
        processed_bgr = download_image(processed_url)
        typer.echo(
            f"Processed size: {processed_bgr.shape[1]}x{processed_bgr.shape[0]}")

        # Save the processed image (before upscaling)
        processed_output = image_path.parent / \
            f"{image_path.stem}_processed_2k.png"
        cv2.imwrite(str(processed_output), processed_bgr)
        typer.echo(f"Saved processed 2K image: {processed_output}")

        # Upscale using guided filtering with detail transfer
        typer.echo("Upscaling with guided filter + detail transfer...")
        upscaled = guided_filter_upscale(
            processed_bgr,
            original_bgr,
            downscaled_bgr,
            radius=filter_radius,
            eps=filter_eps
        )
        typer.echo(f"Upscaled size: {upscaled.shape[1]}x{upscaled.shape[0]}")

        # Save final result
        cv2.imwrite(str(output), upscaled)
        typer.echo(f"Saved final image: {output}")

    finally:
        # Clean up temp file
        tmp_path.unlink(missing_ok=True)

    typer.echo("Done!")


if __name__ == "__main__":
    app()
