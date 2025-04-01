import os
import json
import rasterio
from rasterio import features
import numpy as np
from shapely.geometry import shape
from shutil import copyfile
import matplotlib.pyplot as plt
import warnings


# Paths (adjust as needed)
TIF_DIR = "./data/01_training_dataset_tif_ROIs"
NUCLEI_GEOJSON_DIR = "./data/01_training_dataset_geojson_nuclei"
TISSUE_GEOJSON_DIR = "./data/01_training_dataset_geojson_tissue"
OUTPUT_DIR = "./MONAI_data"
PREVIEW_DIR = os.path.join(OUTPUT_DIR, "previews")

# Output subfolders
# IMAGES_OUT = os.path.join(OUTPUT_DIR, "images")
NUCLEI_LABELS_OUT = os.path.join(OUTPUT_DIR, "nuclei_labels")
# TISSUE_LABELS_OUT = os.path.join(OUTPUT_DIR, "tissue_labels")
# PANOPTIC_LABELS_OUT = os.path.join(OUTPUT_DIR, "panoptic_labels")

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
# os.makedirs(IMAGES_OUT, exist_ok=True)
os.makedirs(NUCLEI_LABELS_OUT, exist_ok=True)
# os.makedirs(TISSUE_LABELS_OUT, exist_ok=True)
# os.makedirs(PANOPTIC_LABELS_OUT, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

# Define class mappings for nuclei and tissues
NUCLEI_CLASSES = {
    "nuclei_tumor": 1,          # Tumor cells
    "nuclei_lymphocyte": 2,     # TIL
    "nuclei_plasma_cell": 2,    # TIL
    "nuclei_histiocyte": 3,     # Other
    "nuclei_melanophage": 3,    # Other
    "nuclei_neutrophil": 3,     # Other
    "nuclei_stromal_cell": 3,   # Other
    "nuclei_epithelium": 3,     # Other
    "nuclei_endothelium": 3,    # Other
    "nuclei_apoptotic_cell": 3, # Other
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

DEFAULT_COLORS = {
    "nuclei_tumor": [0, 0.7, 0.9],  # Tumor (cyan)
    "nuclei_lymphocyte": [0, 0, 0.9],  # TILs (deep blue)
    "nuclei_plasma_cell": [0, 0, 0.9],  # TILs (deep blue)
    "nuclei_other": [1, 0.5, 0],       # Other (orange)
    
    "tissue_background": [1, 1, 1],     # Background (white)
    "tissue_tumor": [0.8, 0, 0],       # Tumor (bright red)
    "tissue_stroma": [0, 0.7, 0],      # Stroma (green)
    "tissue_epidermis": [1, 0.8, 0],   # Epidermis (gold)
    "tissue_blood_vessel": [0, 0.7, 0.9], # Blood vessel (sky blue)
    "tissue_necrosis": [0.8, 0, 0.8]    # Necrosis (magenta)
}

def get_class_and_color_from_feature(feature, class_type='nuclei'):
    properties = feature.get("properties", {})
    classification = properties.get("classification", {})
    
    # Get class name
    if isinstance(classification, dict) and "name" in classification:
        class_name = classification["name"].lower()
    else:
        class_name = str(classification).lower()
    
    if class_type == 'nuclei':
        class_id = NUCLEI_CLASSES.get(class_name, 3)
        if class_id == 1:
            color = DEFAULT_COLORS["nuclei_tumor"]
        elif class_id == 2:
            color = DEFAULT_COLORS["nuclei_lymphocyte"]
        else:
            color = DEFAULT_COLORS["nuclei_other"]
    else:  
        class_id = TISSUE_CLASSES.get(class_name, 0) 
        if class_id == 0:
            color = DEFAULT_COLORS["tissue_background"]
        elif class_id == 1:
            color = DEFAULT_COLORS["tissue_tumor"]
        elif class_id == 2:
            color = DEFAULT_COLORS["tissue_stroma"]
        elif class_id == 3:
            color = DEFAULT_COLORS["tissue_epidermis"]
        elif class_id == 4:
            color = DEFAULT_COLORS["tissue_blood_vessel"]
        else:
            color = DEFAULT_COLORS["tissue_necrosis"]

    # Get the class ID
    if class_type == 'nuclei':
        class_id = NUCLEI_CLASSES.get(class_name, 3)
    else:  
        class_id = TISSUE_CLASSES.get(class_name, 0) 
    
    return class_id, color

def create_preview_image(image_data, mask_data, mask_type, output_path):
    # 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Display original image
    ax1.imshow(image_data)
    ax1.set_title("Original Image")
    ax1.axis('off')
    
    if mask_type == 'nuclei':
        # For nuclei masks, extract class ID
        class_mask = mask_data
        height, width = class_mask.shape
        colored_mask = np.zeros((height, width, 4), dtype=np.float32)
        
        # Set colors for each class
        for class_id in range(1, 4):
            mask = (class_mask == class_id)
            if np.any(mask):
                if class_id == 1:  # Tumor
                    color = DEFAULT_COLORS["nuclei_tumor"] + [0.7]
                elif class_id == 2:  # TILs
                    color = DEFAULT_COLORS["nuclei_lymphocyte"] + [0.7]
                else:  # Other
                    color = DEFAULT_COLORS["nuclei_other"] + [0.7]
                
                for c in range(4):
                    colored_mask[mask, c] = color[c]
        
        # Display mask
        ax2.imshow(image_data)
        ax2.imshow(colored_mask)
        ax2.set_title("Nuclei Segmentation")
        
        # Add legend
        handles = [
            plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["nuclei_tumor"]),
            plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["nuclei_lymphocyte"]),
            plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["nuclei_other"])
        ]
        labels = ["Tumor", "TILs", "Other"]
        ax2.legend(handles, labels, loc='upper right')
    
    # elif mask_type == 'tissue':
    #     height, width = mask_data.shape
    #     colored_mask = np.zeros((height, width, 4), dtype=np.float32)
    #     
    #     # Set colors for each class
    #     for class_id in range(6):
    #         mask = (mask_data == class_id)
    #         if np.any(mask):
    #             if class_id == 0:  # Background
    #                 color = [1, 1, 1, 1]  # white
    #             elif class_id == 1:  # Tumor
    #                 color = DEFAULT_COLORS["tissue_tumor"] + [0.7]
    #             elif class_id == 2:  # Stroma
    #                 color = DEFAULT_COLORS["tissue_stroma"] + [0.7]
    #             elif class_id == 3:  # Epidermis
    #                 color = DEFAULT_COLORS["tissue_epidermis"] + [0.7]
    #             elif class_id == 4:  # Blood vessel
    #                 color = DEFAULT_COLORS["tissue_blood_vessel"] + [0.7]
    #             else:  # Necrosis
    #                 color = DEFAULT_COLORS["tissue_necrosis"] + [0.7]
    #             
    #             for c in range(4):
    #                 colored_mask[mask, c] = color[c]
    #     
    #     ax2.imshow(image_data)
    #     ax2.imshow(colored_mask)
    #     ax2.set_title("Tissue Segmentation")
    #     
    #     handles = [
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_tumor"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_stroma"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_epidermis"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_blood_vessel"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_necrosis"])
    #     ]
    #     labels = ["Tumor", "Stroma", "Epidermis", "Blood Vessel", "Necrosis"]
    #     ax2.legend(handles, labels, loc='upper right')
    #     
    # elif mask_type == 'panoptic':
    #     height, width = mask_data.shape
    #     colored_mask = np.zeros((height, width, 4), dtype=np.float32)
    #     
    #     # Extract tissue class (upper bits) and nuclei class (from bits 12-15)
    #     tissue_class = (mask_data >> 16) & 0xFF
    #     nuclei_class = (mask_data >> 12) & 0xF
    #     
    #     for class_id in range(6):
    #         mask = (tissue_class == class_id)
    #         if np.any(mask):
    #             if class_id == 0:  # Background
    #                 color = [1, 1, 1, 1.0]  # White
    #             elif class_id == 1:  # Tumor
    #                 color = DEFAULT_COLORS["tissue_tumor"] + [0.5]
    #             elif class_id == 2:  # Stroma
    #                 color = DEFAULT_COLORS["tissue_stroma"] + [0.5]
    #             elif class_id == 3:  # Epidermis
    #                 color = DEFAULT_COLORS["tissue_epidermis"] + [0.5]
    #             elif class_id == 4:  # Blood vessel
    #                 color = DEFAULT_COLORS["tissue_blood_vessel"] + [0.5]
    #             else:  # Necrosis
    #                 color = DEFAULT_COLORS["tissue_necrosis"] + [0.5]
    #             
    #             for c in range(4):
    #                 colored_mask[mask, c] = color[c]
    #     
    #     # Overlay nuclei colors (more opaque)
    #     for class_id in range(1, 4):
    #         mask = (nuclei_class == class_id)
    #         if np.any(mask):
    #             if class_id == 1:  # Tumor
    #                 color = DEFAULT_COLORS["nuclei_tumor"] + [0.9]
    #             elif class_id == 2:  # TILs
    #                 color = DEFAULT_COLORS["nuclei_lymphocyte"] + [0.9]
    #             else:  # Other
    #                 color = DEFAULT_COLORS["nuclei_other"] + [0.9]
    #             
    #             for c in range(4):
    #                 colored_mask[mask, c] = color[c]
    #     
    #     # Display mask
    #     ax2.imshow(image_data)
    #     ax2.imshow(colored_mask)
    #     ax2.set_title("Panoptic Segmentation")
    #     
    #     # Add separate legends for tissue and nuclei
    #     tissue_handles = [
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_tumor"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_stroma"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_epidermis"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_blood_vessel"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["tissue_necrosis"])
    #     ]
    #     
    #     nuclei_handles = [
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["nuclei_tumor"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["nuclei_lymphocyte"]),
    #         plt.Rectangle((0,0),1,1, color=DEFAULT_COLORS["nuclei_other"])
    #     ]
    #     
    #     tissue_labels = ["T-Tumor", "T-Stroma", "T-Epidermis", "T-Blood Vessel", "T-Necrosis"]
    #     nuclei_labels = ["N-Tumor", "N-TILs", "N-Other"]
    #     
    #     handles = tissue_handles + nuclei_handles
    #     labels = tissue_labels + nuclei_labels
    #     ax2.legend(handles, labels, loc='upper right', fontsize='small')
    
    ax2.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=250, bbox_inches='tight')
    plt.close()
    
    print(f"Preview saved to {output_path}")

def process_sample(tif_file):
    if not tif_file.startswith("training_set_"):
        print(f"Skipping {tif_file}, doesn't match naming pattern")
        return
    
    roi_part = tif_file[len("training_set_") : -len(".tif")]
    nuclei_geojson_name = f"training_set_{roi_part}_nuclei.geojson"
    # tissue_geojson_name = f"training_set_{roi_part}_tissue.geojson"
    
    nuclei_geojson_path = os.path.join(NUCLEI_GEOJSON_DIR, nuclei_geojson_name)
    # tissue_geojson_path = os.path.join(TISSUE_GEOJSON_DIR, tissue_geojson_name)
    
    if not os.path.exists(nuclei_geojson_path):
        print(f"Skipping {tif_file}, no matching nuclei GeoJSON")
        return
    
    tif_path = os.path.join(TIF_DIR, tif_file)
    print(f"Processing {tif_path}")
    
    # Open the TIF image to get dimensions and image data for preview
    with rasterio.open(tif_path) as src:
        width = src.width
        height = src.height
        
        image_data = src.read([1, 2, 3])
        image_data = np.transpose(image_data, (1, 2, 0))
        image_data = image_data / np.max(image_data)
        
        crs = src.crs
        
        # image_output_path = os.path.join(IMAGES_OUT, tif_file)
        # if not os.path.exists(image_output_path):
        #     copyfile(tif_path, image_output_path)
    
    with open(nuclei_geojson_path, "r") as f:
        nuclei_data = json.load(f)
    
    nuclei_mask = np.zeros((height, width), dtype=np.uint8)
    nuclei_instance_mask = np.zeros((height, width), dtype=np.uint16)
    instance_counter = {1: 1, 2: 1, 3: 1}
    
    # Process each nucleus
    for feature in nuclei_data.get("features", []):
        class_id, color = get_class_and_color_from_feature(feature, 'nuclei')
        
        instance_id = instance_counter[class_id]
        instance_counter[class_id] += 1
        
        panoptic_id = (class_id << 12) | (instance_id & 0xFFF)
        
        # Convert geometry to shape
        geom = shape(feature["geometry"])
        
        nucleus_mask = features.rasterize(
            [(geom, 1)],
            out_shape=(height, width),
            fill=0,
            all_touched=False
        )
        
        nuclei_mask = np.where(nucleus_mask > 0, class_id, nuclei_mask)
        
        nuclei_instance_mask = np.where(nucleus_mask > 0, panoptic_id, nuclei_instance_mask)
    
    nuclei_path = os.path.join(NUCLEI_LABELS_OUT, f"{roi_part}_nuclei.tif")
    with rasterio.open(
        nuclei_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=np.uint8,
        crs=crs,
    ) as dst:
        dst.write(nuclei_mask, 1)
    
    # tissue_mask = np.zeros((height, width), dtype=np.uint8)
    # 
    # if os.path.exists(tissue_geojson_path):
    #     with open(tissue_geojson_path, "r") as f:
    #         tissue_data = json.load(f)
    #     
    #     for feature in reversed(tissue_data.get("features", [])):
    #         class_id, color = get_class_and_color_from_feature(feature, 'tissue')
    #         
    #         geom = shape(feature["geometry"])
    #         
    #         region_mask = features.rasterize(
    #             [(geom, class_id)],
    #             out_shape=(height, width),
    #             fill=0,
    #             all_touched=False
    #         )
    #         
    #         tissue_mask = np.where(region_mask > 0, region_mask, tissue_mask)
    # 
    #     tissue_path = os.path.join(TISSUE_LABELS_OUT, f"{roi_part}_tissue.tif")
    #     with rasterio.open(
    #         tissue_path,
    #         "w",
    #         driver="GTiff",
    #         height=height,
    #         width=width,
    #         count=1,
    #         dtype=np.uint8,
    #         crs=crs,
    #     ) as dst:
    #         dst.write(tissue_mask, 1)
    
    # panoptic_mask = (tissue_mask.astype(np.uint32) << 16) | nuclei_instance_mask.astype(np.uint32)
    # 
    # panoptic_path = os.path.join(PANOPTIC_LABELS_OUT, f"{roi_part}_panoptic.tif")
    # with rasterio.open(
    #     panoptic_path,
    #     "w",
    #     driver="GTiff",
    #     height=height,
    #     width=width,
    #     count=1,
    #     dtype=np.uint32,
    #     crs=crs,
    # ) as dst:
    #     dst.write(panoptic_mask, 1)
    
    nuclei_preview_path = os.path.join(PREVIEW_DIR, f"{roi_part}_nuclei.png")
    create_preview_image(image_data, nuclei_mask, 'nuclei', nuclei_preview_path)
    
    # if os.path.exists(tissue_geojson_path):
    #     tissue_preview_path = os.path.join(PREVIEW_DIR, f"{roi_part}_tissue.png")
    #     create_preview_image(image_data, tissue_mask, 'tissue', tissue_preview_path)
    # 
    # panoptic_preview_path = os.path.join(PREVIEW_DIR, f"{roi_part}_panoptic.png")
    # create_preview_image(image_data, panoptic_mask, 'panoptic', panoptic_preview_path)
    
    print(f"Processed {tif_file}: created nuclei masks and previews")


tif_files = [f for f in os.listdir(TIF_DIR) if f.endswith(".tif")]
tif_files.sort()

# Process each file (max 10 for testing only)
for tif_file in tif_files[:10]:
    process_sample(tif_file)

print("MONAI_data folder created with nuclei masks only, data pre-processing complete!")