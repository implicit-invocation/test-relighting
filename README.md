# Remove Lighting Tool

CLI tool for removing lighting from images using FAL AI's remove-lighting model.

## Setup

1. Create a `.env` file with your FAL API key:

   ```
   FAL_API_KEY=your-api-key-here
   ```

2. Install dependencies:
   ```bash
   uv sync
   ```

## Usage

```bash
uv run python remove_lighting.py <image_path> [OPTIONS]
```

### Arguments

- `image_path`: Path to the input image (required)

### Options

- `-o, --output PATH`: Output path for the processed image. Defaults to `<input>_delighted.png`
- `-r, --radius INTEGER`: Radius for guided filter (larger = smoother). Default: 8
- `-e, --eps FLOAT`: Epsilon for guided filter (smaller = more edge-preserving). Default: 0.01

### Example

```bash
uv run python remove_lighting.py test-image.tiff
uv run python remove_lighting.py photo.jpg -o output.png -r 12 -e 0.005
```

## How it works

1. **Load** the original high-resolution image
2. **Downscale** to 2K resolution (max 2048px on longest side) as JPEG
3. **Upload** to FAL and process with the remove-lighting model
4. **Download** the processed image
5. **Upscale** back to original resolution using guided filtering with the original image as guide
6. **Save** both the 2K processed image and the final upscaled result

The guided filter preserves edges and details from the original image while applying the lighting removal from the processed version.
