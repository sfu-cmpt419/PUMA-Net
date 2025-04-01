import json
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from shapely.geometry import shape

# Paths (change these as needed)
tif_path = "src/data/01_training_dataset_tif_ROIs/training_set_metastatic_roi_001.tif" 
geojson_path = "src/data/01_training_dataset_geojson_nuclei/training_set_metastatic_roi_001_nuclei.geojson" 

with rasterio.open(tif_path) as tif:
    tif_image = tif.read([1, 2, 3]) 
    tif_extent = [tif.bounds.left, tif.bounds.right, tif.bounds.bottom, tif.bounds.top]

with open(geojson_path, "r") as file:
    data = json.load(file)

fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(np.moveaxis(tif_image, 0, -1), extent=tif_extent) 

for feature in data["features"]:
    geom = shape(feature["geometry"])
    
    if geom.geom_type == "Polygon":
        x, y = geom.exterior.xy 
        ax.plot(x, y, color="red", linewidth=2)

    elif geom.geom_type == "MultiPolygon":
        for polygon in geom.geoms:
            x, y = polygon.exterior.xy
            ax.plot(x, y, color="red", linewidth=2)

ax.set_xticks([])
ax.set_yticks([])
ax.set_frame_on(False)

output_path = "segmentation_overlay.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")

print(f"Overlay saved as {output_path}")
plt.show()
