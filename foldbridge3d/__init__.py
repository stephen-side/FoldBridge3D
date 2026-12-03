# SPDX-License-Identifier: MIT
"""FoldBridge3D: Curvature-Adaptive 3D Dipole-Locked Coupled Viterbi Fold-Crossing Unwrapper."""

from .core import (
    FoldBridgeConfig,
    calibrate_signed_dipole_template,
    compute_2d_sheet_tangent_field,
    export_foldbridge_to_tifxyz,
    extract_centerline_anchor_from_tifxyz,
    march_coupled_viterbi_direction,
    render_fold_crossing_proof_png,
    run_foldbridge_on_slices,
    save_rgb_png,
)
from .s3_zarr_streamer import OMEZarrStreamer
from .tifxyz_io import INVALID_SENTINEL, TifxyzSurface, load_tifxyz, save_tifxyz

__version__ = "3.0.1"
__all__ = [
    "FoldBridgeConfig",
    "INVALID_SENTINEL",
    "OMEZarrStreamer",
    "TifxyzSurface",
    "calibrate_signed_dipole_template",
    "compute_2d_sheet_tangent_field",
    "export_foldbridge_to_tifxyz",
    "extract_centerline_anchor_from_tifxyz",
    "load_tifxyz",
    "march_coupled_viterbi_direction",
    "render_fold_crossing_proof_png",
    "run_foldbridge_on_slices",
    "save_rgb_png",
    "save_tifxyz",
]
