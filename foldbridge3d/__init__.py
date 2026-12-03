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
from .vc3d_bridge_cli import (
    DetectedGap,
    GeometryValidationReport,
    SurfaceGapReport,
    bridge_and_extend_vc3d_segment,
    detect_surface_gaps,
    stream_l1_axial_slices,
    validate_tifxyz_geometry,
)

__version__ = "3.1.0"
__all__ = [
    "DetectedGap",
    "FoldBridgeConfig",
    "GeometryValidationReport",
    "INVALID_SENTINEL",
    "OMEZarrStreamer",
    "SurfaceGapReport",
    "TifxyzSurface",
    "bridge_and_extend_vc3d_segment",
    "calibrate_signed_dipole_template",
    "compute_2d_sheet_tangent_field",
    "detect_surface_gaps",
    "export_foldbridge_to_tifxyz",
    "extract_centerline_anchor_from_tifxyz",
    "load_tifxyz",
    "march_coupled_viterbi_direction",
    "render_fold_crossing_proof_png",
    "run_foldbridge_on_slices",
    "save_rgb_png",
    "save_tifxyz",
    "stream_l1_axial_slices",
    "validate_tifxyz_geometry",
]
