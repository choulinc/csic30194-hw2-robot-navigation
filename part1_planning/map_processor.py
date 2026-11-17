import argparse
import os
import sys

import numpy as np
from scipy.ndimage import convolve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import paths
from scene import PROJECTION, SEMANTIC_COLORS, load_scan, save_map, world_to_pixel


def filter_obstacles(coords, colors):
    """Keep supported obstacle returns in the robot's vertical body band.

    The floor's median height provides a robust reference for this scan.  Floor
    and ceiling labels are never obstacles; black origin placeholders are also
    discarded.  The 0.10--1.65 m band above the floor suppresses ground noise and
    overhead returns while keeping furniture and wall surfaces.  Rug points are
    deliberately exempt from the height cut: a rug is a required semantic goal
    even though it is nearly coplanar with the floor.

    A return needs three observations in its 3x3 projected-cell neighbourhood.
    This removes isolated scan speckles without changing retained colours or
    point order, and preserves thin vertical objects supported at one cell.
    """
    coords = np.asarray(coords)
    colors = np.asarray(colors)
    if coords.ndim != 2 or coords.shape[1] != 3 or colors.shape != coords.shape:
        raise ValueError("Coordinates and semantic colours must be aligned (N, 3) arrays")

    finite = np.isfinite(coords).all(axis=1) & np.isfinite(colors).all(axis=1)
    floor = np.all(colors == SEMANTIC_COLORS["floor"], axis=1)
    ceiling = np.all(colors == SEMANTIC_COLORS["ceiling"], axis=1)
    rug = np.all(colors == SEMANTIC_COLORS["rug"], axis=1)
    if not np.any(finite & floor):
        raise ValueError("The semantic scan has no finite floor returns")
    floor_height = float(np.median(coords[finite & floor, 1]))

    px = np.zeros(len(coords), dtype=np.int64)
    pz = np.zeros(len(coords), dtype=np.int64)
    px[finite], pz[finite] = world_to_pixel(
        coords[finite, 0], coords[finite, 2], PROJECTION)
    in_bounds = ((px >= 0) & (px < PROJECTION.size)
                 & (pz >= 0) & (pz < PROJECTION.size))
    body_band = ((coords[:, 1] >= floor_height + 0.10)
                 & (coords[:, 1] <= floor_height + 1.65))
    keep = (finite & in_bounds & ~floor & ~ceiling
            & np.any(colors != 0, axis=1) & (body_band | rug))

    counts = np.zeros((PROJECTION.size, PROJECTION.size), dtype=np.int32)
    np.add.at(counts, (pz[keep], px[keep]), 1)
    support = convolve(counts, np.ones((3, 3), dtype=np.int32), mode="constant")
    candidates = np.flatnonzero(keep)
    keep[candidates] = support[pz[candidates], px[candidates]] >= 3
    return coords[keep], colors[keep]


def main():
    parser = argparse.ArgumentParser(
        description="Clean the scan into the one map all ten cases are planned on.")
    parser.add_argument("--part1-output", default=paths.PART1_OUTPUT,
                        help=f"Folder to write {paths.MAP_NAME} into "
                             f"(default: {paths.PART1_OUTPUT}).")
    args = parser.parse_args()

    coords, colors = load_scan()
    scanned = len(coords)

    coords, colors = filter_obstacles(coords, colors)

    # Convert the remaining points to the pixel space. Which you will plan path on in main.py.
    x_img, z_img = world_to_pixel(coords[:, 0], coords[:, 2], PROJECTION)

    os.makedirs(args.part1_output, exist_ok=True)
    destination = os.path.join(args.part1_output, paths.MAP_NAME)
    save_map(destination, x_img, z_img, colors)
    print(f"kept {len(x_img)} of {scanned} points -> {destination}")


if __name__ == "__main__":
    main()
