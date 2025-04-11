import os
import json
import numpy as np
import cv2
from PIL import Image
from shapely.geometry import shape, Polygon, MultiPolygon
from tqdm import tqdm
from pycocotools import mask as mask_utils
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# === CONFIG ===
TIF_DIR = os.path.join(BASE_DIR, "data/01_training_dataset_tif_ROIs")
NUCLEI_GEOJSON_DIR = os.path.join(BASE_DIR, "data/01_training_dataset_geojson_nuclei")
TISSUE_GEOJSON_DIR = os.path.join(BASE_DIR, "data/01_training_dataset_geojson_tissue")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_npy")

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
        "tissue_white_background": 0,
        "tissue_tumor": 1,
        "tissue_stroma": 2,
        "tissue_epithelium": 3,
        "tissue_epidermis": 3, 
        "tissue_blood_vessel": 4,
        "tissue_vessel": 4,  
        "tissue_necrosis": 5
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
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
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
        
    
    npy_dir = os.path.join(BASE_DIR, "output_npy")
    image_dir = os.path.join(BASE_DIR, "datasets", "train")
    output_base = os.path.join(BASE_DIR, "datasets", "annotations")
    os.makedirs(output_base, exist_ok=True)

    categories = [
        {"id": 0, "name": "tumor"},
        {"id": 1, "name": "tils"},
        {"id": 2, "name": "other"},
    ]

    # 1. Load and split image files
    all_image_files = sorted([f for f in os.listdir(os.path.join(npy_dir, "images")) if f.endswith(".npy")])

    train_files, valtest_files = train_test_split(all_image_files, test_size=0.3, random_state=42)
    val_files, test_files = train_test_split(valtest_files, test_size=0.5, random_state=42)

    splits = {
        "train": train_files,
        "val": val_files,
        "test": test_files
    }

    # 2. Generate COCO annotations per split
    for split_name, file_list in splits.items():
        images = []
        annotations = []
        ann_id = 1

        for i, fname in enumerate(tqdm(file_list, desc=f"Processing {split_name}")):
            base = os.path.splitext(fname)[0]
            img_path = os.path.join(npy_dir, "images", fname)
            mask_path = os.path.join(npy_dir, "nuclei_masks", fname)
            class_map_path = os.path.join(npy_dir, "nuclei_class_maps", fname)

            image = np.load(img_path)
            instance_mask = np.load(mask_path)
            class_map = np.load(class_map_path)

            height, width = instance_mask.shape
            images.append({
                "id": i,
                "file_name": f"{base}.png",
                "width": width,
                "height": height
            })

            for inst_id in np.unique(instance_mask):
                if inst_id == 0:
                    continue

                binary_mask = (instance_mask == inst_id).astype(np.uint8)
                class_id = int(np.bincount(class_map[binary_mask == 1]).argmax())

                encoded_mask = mask_utils.encode(np.asfortranarray(binary_mask))
                encoded_mask["counts"] = encoded_mask["counts"].decode("utf-8")
                area = mask_utils.area(encoded_mask).item()
                bbox = mask_utils.toBbox(encoded_mask).tolist()

                annotations.append({
                    "id": ann_id,
                    "image_id": i,
                    "category_id": class_id,
                    "segmentation": encoded_mask,
                    "area": area,
                    "bbox": bbox,
                    "iscrowd": 0
                })
                ann_id += 1

        coco_dict = {
            "images": images,
            "annotations": annotations,
            "categories": categories
        }

        output_json_path = os.path.join(output_base, f"instances_{split_name}.json")
        with open(output_json_path, "w") as f:
            json.dump(coco_dict, f)
        print(f"Saved {split_name} annotations to {output_json_path}")
    
    npy_dir = os.path.join(BASE_DIR, "output_npy", "images")
    output_dir = os.path.join(BASE_DIR, "datasets", "nuclei_dataset", "train")

    os.makedirs(output_dir, exist_ok=True)

    for f in tqdm(os.listdir(npy_dir), desc="Converting .npy to .png"):
        if not f.endswith(".npy"):
            continue

        arr = np.load(os.path.join(npy_dir, f))

        # Handle [C, H, W] format
        if arr.ndim == 3 and arr.shape[0] <= 4:  # assume [C, H, W]
            arr = arr.transpose(1, 2, 0)

        # Normalize if float image
        if arr.dtype == np.float32 or arr.max() <= 1.0:
            arr = (arr * 255).clip(0, 255)

        arr = arr.astype(np.uint8)

        # Handle grayscale
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)  # [H, W] -> [H, W, 3]

        # Drop extra channels
        if arr.shape[2] > 3:
            arr = arr[:, :, :3]

        out_path = os.path.join(output_dir, f.replace(".npy", ".png"))
        Image.fromarray(arr).save(out_path)

if __name__ == "__main__":
    main()