import os
import numpy as np
import json
import cv2
from PIL import Image
from shapely.geometry import shape, Polygon, MultiPolygon
from tqdm import tqdm

# === CONFIG ===
TIF_DIR = "src/data/01_training_dataset_tif_ROIs"
NUCLEI_GEOJSON_DIR = "src/data/01_training_dataset_geojson_nuclei"
TISSUE_GEOJSON_DIR = "src/data/01_training_dataset_geojson_tissue"
OUTPUT_DIR = "src/output_npy"

OUTPUT_FOLDERS = ["images", "nuclei_masks", "nuclei_class_maps", "offset_maps", "tissue_masks"]
for folder in OUTPUT_FOLDERS:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

# === FUNCTIONS ===
def load_geojson_nuclei(filepath):
    with open(filepath) as f:
        gj = json.load(f)

    coords = []
    classes = []

    name_to_class = {
        "nuclei_tumor": 0,
        "nuclei_lymphocyte": 1,
        "nuclei_plasma": 1,
        "nuclei_histiocyte": 2,
        "nuclei_melanophage": 2,
        "nuclei_neutrophil": 2,
        "nuclei_stromal": 2,
        "nuclei_epithelium": 2,
        "nuclei_endothelium": 2,
        "nuclei_apoptotic": 2,
    }

    for feature in gj["features"]:
        geom = shape(feature["geometry"])
        name = feature["properties"]["classification"]["name"]
        cls = name_to_class.get(name.lower(), 2)  # fallback to class 2

        if isinstance(geom, Polygon):
            coords.append(list(geom.exterior.coords))
            classes.append(cls)

        elif isinstance(geom, MultiPolygon):
            for poly in geom.geoms:
                coords.append(list(poly.exterior.coords))
                classes.append(cls)

        else:
            print(f"[!] Unknown geometry type: {type(geom)} — skipping.")

    return coords, classes

def create_instance_mask(coords_list, class_list, image_shape):
    instance_mask = np.zeros(image_shape, dtype=np.uint16)
    class_mask = np.zeros(image_shape, dtype=np.uint8)
    instance_id = 1

    for poly, cls in zip(coords_list, class_list):
        mask = np.zeros(image_shape, dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(poly, dtype=np.int32)], 1)
        instance_mask[mask == 1] = instance_id
        class_mask[mask == 1] = cls
        instance_id += 1

    return instance_mask, class_mask

def compute_offset_map(instance_mask):
    h, w = instance_mask.shape
    offset_map = np.zeros((2, h, w), dtype=np.float32)

    for instance_id in np.unique(instance_mask):
        if instance_id == 0:
            continue
        ys, xs = np.where(instance_mask == instance_id)
        cy, cx = np.mean(ys), np.mean(xs)
        offset_map[0, ys, xs] = cx - xs
        offset_map[1, ys, xs] = cy - ys

    return offset_map

def create_tissue_mask(filepath, image_shape):
    with open(filepath) as f:
        gj = json.load(f)

    tissue_mask = np.zeros(image_shape, dtype=np.uint8)

    name_to_class = {
        "tissue_tumor": 0,
        "tissue_stroma": 1,
        "tissue_epithelium": 2,
        "tissue_vessel": 3,
        "tissue_necrosis": 4
    }

    for feature in gj["features"]:
        geom = shape(feature["geometry"])
        name = feature["properties"]["classification"]["name"]
        cls = name_to_class.get(name.lower(), 0)

        # Handle Polygon
        if isinstance(geom, Polygon):
            coords = np.array(geom.exterior.coords, dtype=np.int32)
            cv2.fillPoly(tissue_mask, [coords], cls)

        # Handle MultiPolygon
        elif isinstance(geom, MultiPolygon):
            for poly in geom.geoms:
                coords = np.array(poly.exterior.coords, dtype=np.int32)
                cv2.fillPoly(tissue_mask, [coords], cls)

        else:
            print(f"[!] Unknown geometry type in tissue: {type(geom)}")

    return tissue_mask
# === MAIN PROCESSING LOOP ===
def main():
    for filename in tqdm(os.listdir(TIF_DIR)):
        if not filename.endswith(".tif"):
            continue

        base = os.path.splitext(filename)[0]
        image_path = os.path.join(TIF_DIR, filename)
        nuclei_path = os.path.join(NUCLEI_GEOJSON_DIR, f"{base}_nuclei.geojson")
        tissue_path = os.path.join(TISSUE_GEOJSON_DIR, f"{base}_tissue.geojson")


        if not os.path.exists(nuclei_path):
            print(f"[!] Missing nuclei geojson for: {base}")
            continue
        if not os.path.exists(tissue_path):
            print(f"[!] Missing tissue geojson for: {base}")
            continue

        # === Load image ===
        image = np.array(Image.open(image_path))
        if image.ndim == 2:
            image = np.expand_dims(image, axis=2)
        image = image.transpose(2, 0, 1)  # [C, H, W]

        # === Load annotations ===
        coords_list, class_list = load_geojson_nuclei(nuclei_path)
        instance_mask, nuclei_class_map = create_instance_mask(coords_list, class_list, image.shape[1:])
        offset_map = compute_offset_map(instance_mask)
        binary_nuclei_mask = (instance_mask > 0).astype(np.uint8)

        tissue_mask = create_tissue_mask(tissue_path, image.shape[1:])

        # === Save results ===
        np.save(os.path.join(OUTPUT_DIR, "images", f"{base}.npy"), image)
        np.save(os.path.join(OUTPUT_DIR, "nuclei_masks", f"{base}.npy"), instance_mask)
        np.save(os.path.join(OUTPUT_DIR, "nuclei_class_maps", f"{base}.npy"), nuclei_class_map)
        np.save(os.path.join(OUTPUT_DIR, "offset_maps", f"{base}.npy"), offset_map)
        np.save(os.path.join(OUTPUT_DIR, "tissue_masks", f"{base}.npy"), tissue_mask)

if __name__ == "__main__":
    main()