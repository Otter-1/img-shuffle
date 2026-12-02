"""Morph one image into another by reassigning its blocks.

The source image is cut into small blocks. Each block is treated as an
agent that must move to a slot in the target image; the assignment that
minimizes total perceptual color distance (in CIELAB space) is found
with the Hungarian algorithm. The result looks like the source image
repainted as a mosaic of itself that follows the target's layout.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.color import rgb2lab


def match_sizes(source: Image.Image, target: Image.Image) -> Image.Image:
    """Resize the source so both images share the same dimensions."""
    return source.resize(target.size, Image.Resampling.LANCZOS)


def compute_grid(image: Image.Image, block_count: int) -> tuple[int, int, int, int, int]:
    """Pick a block grid (rows, cols, block size) close to `block_count`.

    Returns (r_blocks, c_blocks, o, height, width) where every block is
    an o x o patch of pixels.
    """
    ratio = image.width / image.height
    r_blocks = int(math.sqrt(block_count / ratio))
    c_blocks = int(ratio * r_blocks)
    o = max(1, int(min(image.width / c_blocks, image.height / r_blocks)))
    height, width = r_blocks * o, c_blocks * o
    return r_blocks, c_blocks, o, height, width


def blockify(
    image: Image.Image, r_blocks: int, c_blocks: int, o: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split an image into blocks.

    Returns (blocks, tiles):
      blocks: (r_blocks, c_blocks, 3) average RGB color of each block.
      tiles:  (r_blocks*c_blocks, o, o, 3) raw pixel patch of each block.
    """
    arr = np.asarray(image).reshape(r_blocks, o, c_blocks, o, 3)
    blocks = np.round(np.mean(arr, axis=(1, 3))).astype(np.uint8)
    tiles = arr.transpose(0, 2, 1, 3, 4).reshape(-1, o, o, 3)
    return blocks, tiles


def solve_assignment(
    source_blocks: np.ndarray, target_blocks: np.ndarray
) -> np.ndarray:
    """Assign each source block to a target slot.

    Colors are compared in CIELAB so distances track human perception.
    Returns col_ind: source tile i goes to target slot col_ind[i].
    """
    src_lab = rgb2lab(source_blocks).reshape(-1, 3)
    tgt_lab = rgb2lab(target_blocks).reshape(-1, 3)
    cost = cdist(tgt_lab, src_lab, metric="euclidean")
    _, col_ind = linear_sum_assignment(cost)
    return col_ind


def reassemble(
    tiles: np.ndarray, col_ind: np.ndarray, r_blocks: int, c_blocks: int, o: int
) -> np.ndarray:
    """Place the reordered tiles back into a full image array."""
    height, width = r_blocks * o, c_blocks * o
    reordered = tiles[col_ind]
    return (
        reordered.reshape(r_blocks, c_blocks, o, o, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(height, width, 3)
    )


def render_morph(
    tiles: np.ndarray,
    col_ind: np.ndarray,
    r_blocks: int,
    c_blocks: int,
    o: int,
    frame_count: int = 60,
    hold_frames: int = 15,
    fps: int = 30,
) -> list[Image.Image]:
    """Render frames where every block glides to its assigned slot.

    Blocks are drawn in order of travel distance so short-distance
    blocks stay visible under long-distance ones.
    """
    height, width = r_blocks * o, c_blocks * o
    n = r_blocks * c_blocks
    target_idx = np.arange(n)

    start_y = (col_ind // c_blocks) * o
    start_x = (col_ind % c_blocks) * o
    end_y = (target_idx // c_blocks) * o
    end_x = (target_idx % c_blocks) * o

    draw_order = np.argsort(np.hypot(end_x - start_x, end_y - start_y))
    sorted_tiles = tiles[col_ind][draw_order]
    start_x, start_y = start_x[draw_order], start_y[draw_order]
    end_x, end_y = end_x[draw_order], end_y[draw_order]

    # Local (o x o) pixel offsets for vectorized canvas stamping.
    dy, dx = np.divmod(np.arange(o * o), o)
    dy, dx = dy.reshape(1, o, o), dx.reshape(1, o, o)

    frames = []
    for raw_t in np.linspace(0.0, 1.0, frame_count):
        t = raw_t * raw_t * (3.0 - 2.0 * raw_t)  # smoothstep easing
        curr_x = np.rint((1.0 - t) * start_x + t * end_x).astype(np.int32)
        curr_y = np.rint((1.0 - t) * start_y + t * end_y).astype(np.int32)
        all_y = curr_y[:, None, None] + dy
        all_x = curr_x[:, None, None] + dx
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        canvas[all_y, all_x] = sorted_tiles
        frames.append(Image.fromarray(canvas))

    return (
        [frames[0]] * hold_frames
        + frames
        + [frames[-1]] * hold_frames
    )


def save_gif(
    frames: list[Image.Image],
    path: str,
    fps: int = 30,
) -> None:
    """Save frames as a looping animated GIF."""
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=2 * int(1000 / fps),
        loop=0,
    )


def morph(
    source_path: str,
    target_path: str,
    out_path: str,
    gif_path: str | None = None,
    block_count: int = 10_000,
    frame_count: int = 60,
) -> None:
    """Full pipeline: load, match, assign, reassemble, save."""
    start = time.perf_counter()
    print("Loading images and matching sizes...")
    source = Image.open(source_path).convert("RGB")
    target = Image.open(target_path).convert("RGB")
    source = match_sizes(source, target)
    print(f"Done in {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    print("Calculating block grid...")
    r_blocks, c_blocks, o, height, width = compute_grid(target, block_count)
    source = source.resize((width, height), Image.Resampling.LANCZOS)
    target = target.resize((width, height), Image.Resampling.LANCZOS)
    print(f"Done in {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    print("Extracting blocks and average colors...")
    source_blocks, source_tiles = blockify(source, r_blocks, c_blocks, o)
    target_blocks, _ = blockify(target, r_blocks, c_blocks, o)
    print(f"Done in {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    print("Finding optimal block assignment (Hungarian algorithm)...")
    col_ind = solve_assignment(source_blocks, target_blocks)
    print(f"Done in {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    print(f"Saving {out_path}...")
    final_img = reassemble(source_tiles, col_ind, r_blocks, c_blocks, o)
    Image.fromarray(final_img).save(out_path)
    print(f"Done in {time.perf_counter() - start:.2f}s")

    if gif_path:
        start = time.perf_counter()
        print(f"Rendering morph animation to {gif_path}...")
        frames = render_morph(
            source_tiles, col_ind, r_blocks, c_blocks, o, frame_count=frame_count
        )
        save_gif(frames, gif_path)
        print(f"Done in {time.perf_counter() - start:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="img-shuffle",
        description=(
            "Morph an image into another by optimally reassigning its "
            "blocks to match the target's color layout (CIELAB + "
            "Hungarian algorithm), with an optional morph animation."
        ),
    )
    parser.add_argument("source", help="image providing the blocks/colors")
    parser.add_argument("target", help="image whose layout the blocks must match")
    parser.add_argument("-o", "--out", default="out.png", help="output mosaic image")
    parser.add_argument("-g", "--gif", help="output morph animation GIF")
    parser.add_argument("-b", "--blocks", type=int, default=10_000, help="approximate block count")
    parser.add_argument("-f", "--frames", type=int, default=60, help="morph animation frames")
    args = parser.parse_args()

    morph(
        source_path=args.source,
        target_path=args.target,
        out_path=args.out,
        gif_path=args.gif,
        block_count=args.blocks,
        frame_count=args.frames,
    )


if __name__ == "__main__":
    main()
