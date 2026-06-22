"""
airway3d — one input-driven pipeline that turns ANY airway source into the same
canonical 3D airway mesh series (series.json the 4D viewer plays).

Contract:  source -> loader -> AirwayInput(frames=[(label, volume)], spacing, has_hu)
                   -> segment(lumen, wall) -> mesh -> series.json

Loaders adapt heterogeneous inputs (DICOM CT volume, axial cine video, ...) to a
single intermediate; the segmentation backend is chosen from the input (real-HU
DICOM -> TotalSegmentator; 8-bit video -> intensity airway extraction). Every
source compiles down to the identical series schema, so 4D-Lung (breathing axis)
and CMH (PEEP axis) are the same object downstream.
"""
from .loaders import AirwayInput, load_axial_cine, load_dicom_volume  # noqa: F401
