import json
import pandas as pd
import os
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import shape


# # Nuclei CSV
# base_path = "01_training_dataset_geojson_nuclei/training_set_metastatic_roi_{:03d}_nuclei.geojson"

# output_dir = "Training_nuclei_csv/"
# os.makedirs(output_dir, exist_ok=True)

# for i in range(1, 103):
#     file_name = base_path.format(i)
    
#     try:
#         with open(file_name, "r") as file:
#             data = json.load(file)

#         if "features" in data:
#             df = pd.json_normalize(data["features"])
#         else:
#             df = pd.DataFrame(data)

#         csv_file_path = os.path.join(output_dir, f"geojson_data_{i:03d}.csv")
#         df.to_csv(csv_file_path, index=False)
        
#         print(f"Saved: {csv_file_path}")

#     except FileNotFoundError:
#         print(f"File not found: {file_name}, skipping...")
#     except Exception as e:
#         print(f"Error processing {file_name}: {e}")

# # Tissue CSV
# base_path = "01_training_dataset_geojson_tissue/training_set_metastatic_roi_{:03d}_tissue.geojson"

# output_dir = "Training_tissue_csv/"
# os.makedirs(output_dir, exist_ok=True)

# for i in range(1, 103):
#     file_name = base_path.format(i)
    
#     try:
#         with open(file_name, "r") as file:
#             data = json.load(file)

#         if "features" in data:
#             df = pd.json_normalize(data["features"])
#         else:
#             df = pd.DataFrame(data)

#         csv_file_path = os.path.join(output_dir, f"geojson_data_{i:03d}.csv")
#         df.to_csv(csv_file_path, index=False)
        
#         print(f"Saved: {csv_file_path}")

#     except FileNotFoundError:
#         print(f"File not found: {file_name}, skipping...")
#     except Exception as e:
#         print(f"Error processing {file_name}: {e}")


# Nuclei PNG Paths (change these as needed)
base_path = "src/data/01_training_dataset_geojson_nuclei/training_set_metastatic_roi_{:03d}_nuclei.geojson"

output_dir = "Training_nuclei_png/"
os.makedirs(output_dir, exist_ok=True)

for i in range(1, 103):
    file_name = base_path.format(i)
    
    try:
        with open(file_name, "r") as file:
            data = json.load(file)

        fig, ax = plt.subplots(figsize=(10, 10))

        for feature in data["features"]:
            geom = shape(feature["geometry"]) 
            
            if geom.geom_type == "Polygon":
                x, y = geom.exterior.xy 
                ax.plot(x, y, color="red")

            elif geom.geom_type == "MultiPolygon":
                for polygon in geom.geoms:
                    x, y = polygon.exterior.xy
                    ax.plot(x, y, color="red")

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
        
        image_path = os.path.join(output_dir, f"geojson_visualization_{i:03d}.png")
        plt.savefig(image_path, dpi=300, bbox_inches="tight")
        
        print(f"Saved: {image_path}")

    except FileNotFoundError:
        print(f"File not found: {file_name}, skipping...")
    except Exception as e:
        print(f"Error processing {file_name}: {e}")

# # Tissue PNG
# base_path = "01_training_dataset_geojson_tissue/training_set_metastatic_roi_{:03d}_tissue.geojson"

# output_dir = "Training_tissue_png/"
# os.makedirs(output_dir, exist_ok=True)

# for i in range(1, 103):
#     file_name = base_path.format(i)
    
#     try:
#         with open(file_name, "r") as file:
#             data = json.load(file)

#         fig, ax = plt.subplots(figsize=(10, 10))

#         for feature in data["features"]:
#             geom = shape(feature["geometry"]) 
            
#             if geom.geom_type == "Polygon":
#                 x, y = geom.exterior.xy 
#                 ax.plot(x, y, color="red")

#             elif geom.geom_type == "MultiPolygon":
#                 for polygon in geom.geoms:
#                     x, y = polygon.exterior.xy
#                     ax.plot(x, y, color="red")

#         ax.set_xticks([])
#         ax.set_yticks([])
#         ax.set_frame_on(False)
        
#         image_path = os.path.join(output_dir, f"geojson_visualization_{i:03d}.png")
#         plt.savefig(image_path, dpi=300, bbox_inches="tight")
        
#         print(f"Saved: {image_path}")

#     except FileNotFoundError:
#         print(f"File not found: {file_name}, skipping...")
#     except Exception as e:
#         print(f"Error processing {file_name}: {e}")

