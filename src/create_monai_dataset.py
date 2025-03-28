import os
import json
import rasterio
from rasterio import features
import numpy as np
from shapely.geometry import shape
from shutil import copyfile

# Paths (change these as needed)
TIF_DIR = "src/data/01_training_dataset_tif_ROIs"
GEOJSON_DIR = "src/data/01_training_dataset_geojson_nuclei"
OUTPUT_DIR = "src/MONAI_data"

# Output subfolders
IMAGES_OUT = os.path.join(OUTPUT_DIR, "images")
LABELS_OUT = os.path.join(OUTPUT_DIR, "labels")

os.makedirs(IMAGES_OUT, exist_ok=True)
os.makedirs(LABELS_OUT, exist_ok=True)

tif_files = [f for f in os.listdir(TIF_DIR) if f.endswith(".tif")]
tif_files.sort()

for tif_file in tif_files:
    if not tif_file.startswith("training_set_"):
        print(f"Skipping {tif_file}, doesn't match naming pattern 'training_set_..._roi_XXX.tif'")
        continue

    roi_part = tif_file[len("training_set_") : -len(".tif")]  

    geojson_name = f"training_set_{roi_part}_nuclei.geojson"
    geojson_path = os.path.join(GEOJSON_DIR, geojson_name)

    if not os.path.exists(geojson_path):
        print(f"Skipping {tif_file}, no matching {geojson_name}")
        continue

    tif_path = os.path.join(TIF_DIR, tif_file)
    print(f"Processing {tif_path} with {geojson_path}")

    with rasterio.open(tif_path) as src:
        width = src.width
        height = src.height
        transform = src.transform
        crs = src.crs  

        image_output_path = os.path.join(IMAGES_OUT, tif_file)
        if not os.path.exists(image_output_path):
            copyfile(tif_path, image_output_path)

    with open(geojson_path, "r") as f:
        geojson_data = json.load(f)

    shapes = []
    for feature in geojson_data["features"]:
        geom = shape(feature["geometry"])
        # Label all nuclei as 1 
        shapes.append((geom, 1))

    # This handles rasterizing the polygons -> 2d mask
    mask_array = features.rasterize(
        shapes = shapes,
        out_shape = (height, width),
        transform = transform,
        fill = 0,
        dtype = np.uint8,
        all_touched=False
    )

    mask_filename = tif_file.replace(".tif", "_mask.tif")
    mask_output_path = os.path.join(LABELS_OUT, mask_filename)

    with rasterio.open(
        mask_output_path,
        "w",
        driver = "GTiff",
        height = height,
        width = width,
        count = 1,
        dtype = np.uint8,
        crs = crs,
        transform = transform,
    ) as dst:
        dst.write(mask_array, 1)

    print(f"Saved mask for {tif_file} -> {mask_output_path}")

print("MONAI_data folder created, data pre-processing complete!")


