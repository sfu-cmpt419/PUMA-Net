import os
import json
import rasterio
from rasterio import features
import numpy as np
from shapely.geometry import shape
from shutil import copyfile

# ---------------------------
# Set directory paths
# ---------------------------
TIF_DIR = "./data/01_training_dataset_tif_ROIs"  # Input images
NUCLEI_GEOJSON_DIR = "./data/01_training_dataset_geojson_nuclei"  # Input nuclei labels (geojson)
TISSUE_GEOJSON_DIR = "./data/01_training_dataset_geojson_tissue"  # Input tissue labels (geojson)

OUTPUT_DIR = "./src/MONAI_data_clean"  # Output base directory
IMAGES_OUT = os.path.join(OUTPUT_DIR, "images")
NUCLEI_LABELS_OUT = os.path.join(OUTPUT_DIR, "nuclei_labels")
TISSUE_LABELS_OUT = os.path.join(OUTPUT_DIR, "tissue_labels")

# ---------------------------
# Create output folders
# ---------------------------
os.makedirs(IMAGES_OUT, exist_ok=True)
os.makedirs(NUCLEI_LABELS_OUT, exist_ok=True)
os.makedirs(TISSUE_LABELS_OUT, exist_ok=True)

# ---------------------------
# Define class mappings
# ---------------------------
NUCLEI_CLASSES = {
    "nuclei_tumor": 1,
    "nuclei_lymphocyte": 2,
    "nuclei_plasma_cell": 2,
    "nuclei_histiocyte": 3,
    "nuclei_melanophage": 3,
    "nuclei_neutrophil": 3,
    "nuclei_stromal_cell": 3,
    "nuclei_epithelium": 3,
    "nuclei_endothelium": 3,
    "nuclei_apoptotic_cell": 3,
}

TISSUE_CLASSES = {
    "tissue_tumor": 1,
    "tissue_stroma": 2,
    "tissue_epidermis": 3,
    "tissue_epithelium": 3,
    "tissue_blood_vessel": 4,
    "tissue_necrosis": 5,
    "tissue_background": 0,
}

# ---------------------------
# Helper to extract class ID from GeoJSON
# ---------------------------
def get_class_id(feature, class_type='nuclei'):
    properties = feature.get("properties", {})
    classification = properties.get("classification", {})
    class_name = classification.get("name", "").lower() if isinstance(classification, dict) else str(classification).lower()
    if class_type == 'nuclei':
        return NUCLEI_CLASSES.get(class_name, 3)
    else:
        return TISSUE_CLASSES.get(class_name, 0)

# ---------------------------
# Process single TIF file and generate masks
# ---------------------------
def process_sample(tif_file):
    if not tif_file.startswith("training_set_"):
        return

    # Extract ROI identifier
    roi_part = tif_file[len("training_set_") : -len(".tif")]

    # Build input paths
    nuclei_geojson_path = os.path.join(NUCLEI_GEOJSON_DIR, f"training_set_{roi_part}_nuclei.geojson")
    tissue_geojson_path = os.path.join(TISSUE_GEOJSON_DIR, f"training_set_{roi_part}_tissue.geojson")
    tif_path = os.path.join(TIF_DIR, tif_file)

    # Skip if nuclei annotation doesn't exist
    if not os.path.exists(nuclei_geojson_path):
        return

    # ---------------------------
    # Load the image
    # ---------------------------
    with rasterio.open(tif_path) as src:
        width, height = src.width, src.height
        crs = src.crs
        image_output_path = os.path.join(IMAGES_OUT, tif_file)
        if not os.path.exists(image_output_path):
            copyfile(tif_path, image_output_path)

    # ---------------------------
    # Generate nuclei mask
    # ---------------------------
    with open(nuclei_geojson_path, "r") as f:
        nuclei_data = json.load(f)

    nuclei_mask = np.zeros((height, width), dtype=np.uint8)

    for feature in nuclei_data.get("features", []):
        class_id = get_class_id(feature, 'nuclei')
        geom = shape(feature["geometry"])
        nucleus_mask = features.rasterize([(geom, 1)], out_shape=(height, width), fill=0, all_touched=False)
        nuclei_mask = np.where(nucleus_mask > 0, class_id, nuclei_mask)

    nuclei_path = os.path.join(NUCLEI_LABELS_OUT, f"{roi_part}_nuclei.tif")
    with rasterio.open(nuclei_path, "w", driver="GTiff", height=height, width=width, count=1, dtype=np.uint8, crs=crs) as dst:
        dst.write(nuclei_mask, 1)

    # ---------------------------
    # Generate tissue mask
    # ---------------------------
    if os.path.exists(tissue_geojson_path):
        with open(tissue_geojson_path, "r") as f:
            tissue_data = json.load(f)

        tissue_mask = np.zeros((height, width), dtype=np.uint8)

        for feature in reversed(tissue_data.get("features", [])):
            class_id = get_class_id(feature, 'tissue')
            geom = shape(feature["geometry"])
            region_mask = features.rasterize([(geom, class_id)], out_shape=(height, width), fill=0, all_touched=False)
            tissue_mask = np.where(region_mask > 0, region_mask, tissue_mask)

        tissue_path = os.path.join(TISSUE_LABELS_OUT, f"{roi_part}_tissue.tif")
        with rasterio.open(tissue_path, "w", driver="GTiff", height=height, width=width, count=1, dtype=np.uint8, crs=crs) as dst:
            dst.write(tissue_mask, 1)

# ---------------------------
# Process up to all TIF files
# ---------------------------
tif_files = sorted([f for f in os.listdir(TIF_DIR) if f.endswith(".tif")])
for tif_file in tif_files:
    process_sample(tif_file)

print("✅ Image, nuclei label, and tissue label masks generated.")