# img-shuffle

Morph one image into another by shuffling its pieces.

img-shuffle cuts a **source** image into ~10,000 small blocks, then finds the
optimal way to rearrange those blocks so their color layout matches a
**target** image — the result looks like the source image repainting itself
into the target's silhouette. An optional animation shows every block gliding
from its original spot to its assigned one.

| Result (`mosaic.png`) | Animation (`morph.gif`) |
| --- | --- |
| ![Result](examples/mosaic.png) | ![Morph animation](examples/morph.gif) |

In the example above, the blocks come from `images/colorful.jpg` and the
layout they match is `images/lady.jpg`.

## How it works

1. Both images are resized to the same dimensions and cut into an `o x o`
   block grid (sized so the total number of blocks is close to the target
   block count).
2. Each block is summarized by its average RGB color.
3. Colors are converted to **CIELAB**, a perceptual color space where
   Euclidean distance closely tracks how humans perceive color differences.
4. A cost matrix of pairwise distances between source blocks and target
   slots is built, and the **Hungarian algorithm** (`scipy.optimize.
   linear_sum_assignment`) finds the assignment minimizing the total color
   distance.
5. The source blocks are reassembled in their assigned slots, producing a
   mosaic of the source that follows the target's layout.
6. For the animation, every block interpolates from its original position to
   its assigned one along a smoothstep ease curve. Blocks are drawn in order
   of travel distance so long-traveling blocks glide over short-traveling
   ones, all composited with vectorized NumPy writes per frame.

## Usage

```bash
uv run img-shuffle SOURCE TARGET -o out.png [-g out.gif] [-b BLOCKS] [-f FRAMES]
```

| Option | Description |
| --- | --- |
| `source` | image providing the blocks / colors |
| `target` | image whose layout the blocks must match |
| `-o, --out` | output mosaic image (default `out.png`) |
| `-g, --gif` | also render a morph animation GIF |
| `-b, --blocks` | approximate block count (default 10000) |
| `-f, --frames` | animation frame count (default 60) |

Examples:

```bash
# Mosaic only
uv run img-shuffle images/colorful.jpg images/lady.jpg -o out.png

# Mosaic + morph animation
uv run img-shuffle images/colorful.jpg images/lady.jpg -o out.png -g morph.gif

# Chunkier blocks, quick preview
uv run img-shuffle images/colorful.jpg images/lady.jpg -b 400 -o preview.png
```

## Project layout

```
src/img_shuffle/morph.py   # pipeline: blockify -> assign -> reassemble -> animate
images/                    # sample input images
examples/                  # generated results
```

## Requirements

- Python 3.11+
- Dependencies are managed with [uv](https://docs.astral.sh/uv/);
  `uv sync` installs everything (`numpy`, `scipy`, `scikit-image`, `pillow`).
