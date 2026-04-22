"""Crop key regions from screenshots for focused PPT slides."""
import os
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(BASE, "screenshots")
CROPS = os.path.join(BASE, "screenshots", "crops")
os.makedirs(CROPS, exist_ok=True)

def crop(src, name, box):
    """box = (left, top, right, bottom) in pixels"""
    p = os.path.join(SHOTS, src)
    if not os.path.exists(p): return
    im = Image.open(p)
    c = im.crop(box)
    out = os.path.join(CROPS, name)
    c.save(out)
    print(f"  {name}: {c.size[0]}x{c.size[1]}")

# From 03_mmkg_default.png (1902x2252)
# Top header + query bar
crop("03_mmkg_default.png", "mmkg_header.png", (0, 0, 1902, 220))
# First patient card (3D + axial + KG row)
crop("03_mmkg_default.png", "mmkg_patient_3d_row.png", (0, 220, 1902, 680))
# CORAL text + data row
crop("03_mmkg_default.png", "mmkg_coral_row.png", (0, 680, 1902, 1050))
# LiTs evidence panel
crop("03_mmkg_default.png", "mmkg_lits_panel.png", (0, 1050, 1902, 1500))
# FLARE23 evidence panel
crop("03_mmkg_default.png", "mmkg_flare_panel.png", (0, 1500, 1902, 1900))

# From 07_mmkg_cohort_analytics.png (1902x2852)
# Metrics row
crop("07_mmkg_cohort_analytics.png", "mmkg_metrics_row.png", (0, 0, 1902, 400))
# Charts area
crop("07_mmkg_cohort_analytics.png", "mmkg_charts.png", (0, 400, 1902, 1200))

# From 08_tkg_patient.png (1902x1852)
# Patient card + clinical summary
crop("08_tkg_patient.png", "tkg_patient_card.png", (0, 100, 1902, 800))
# KG subgraph area
crop("08_tkg_patient.png", "tkg_patient_kg.png", (0, 800, 1902, 1400))

# From 11_vkg_previews.png (1902x1652)
# Dataset switcher controls
crop("11_vkg_previews.png", "vkg_controls.png", (0, 0, 1902, 350))
# CT preview images row
crop("11_vkg_previews.png", "vkg_ct_previews.png", (0, 700, 1902, 1300))
# LiTs preview row (bottom)
crop("11_vkg_previews.png", "vkg_lits_previews.png", (0, 1300, 1902, 1652))

# From 09_tkg_kg.png
crop("09_tkg_kg.png", "tkg_full_kg.png", (0, 100, 1902, 932))

# From 10_tkg_queries.png
crop("10_tkg_queries.png", "tkg_query_results.png", (0, 100, 1902, 1000))

print("\nAll crops saved.")
