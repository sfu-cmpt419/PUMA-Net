import json
import pandas as pd
import matplotlib.pyplot as plt

# Load the JSON data
nuclei_file_path = "2025_1_project_04-segmentation_code/src/output_maskrcnn/metrics.json"
with open(nuclei_file_path, "r") as f:
    nuclei_data = [json.loads(line) for line in f if line.strip()]

# Convert to DataFrame
nuclei_df = pd.DataFrame(nuclei_data)

# List of metrics to plot
nuclei_metrics_to_plot = [
    "total_loss", 
    "loss_cls", 
    "loss_box_reg", 
    "loss_mask", 
    "loss_rpn_cls", 
    "loss_rpn_loc",
    "fast_rcnn/cls_accuracy",
    "fg_cls_accuracy",
    "mask_rcnn/accuracy"
]

# Plot each metric over training iterations
for metric in nuclei_metrics_to_plot:
    if metric in nuclei_df.columns:
        plt.figure()
        plt.plot(nuclei_df["iteration"], nuclei_df[metric])
        plt.xlabel("Iteration")
        plt.ylabel(metric)
        plt.title(f"{metric} over Iterations")
        plt.grid(True)
        plt.tight_layout()

plt.show()

file_path = "2025_1_project_04-segmentation_code/src/checkpoints/tissue_performance_metrics.json"
with open(file_path, "r") as f:
    data = json.load(f)

# Convert JSON data to a DataFrame
df = pd.DataFrame(data)

# Define plots
figures = []

# Plot 1: Training Loss over Epochs
plt.figure()
plt.plot(df["epoch"], df["train_loss"], label="Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Over Epochs")
plt.legend()
figures.append(plt.gcf())

# Plot 2: Validation Dice Score over Epochs
plt.figure()
plt.plot(df["epoch"], df["val_dice"], label="Val Dice", color='orange')
plt.xlabel("Epoch")
plt.ylabel("Dice Score")
plt.title("Validation Dice Score Over Epochs")
plt.legend()
figures.append(plt.gcf())

# Plot 3: Validation IOU over Epochs
plt.figure()
plt.plot(df["epoch"], df["val_iou"], label="Val IOU", color='green')
plt.xlabel("Epoch")
plt.ylabel("IOU")
plt.title("Validation IOU Over Epochs")
plt.legend()
figures.append(plt.gcf())

# Plot 4: Validation Accuracy over Epochs
plt.figure()
plt.plot(df["epoch"], df["val_acc"], label="Val Accuracy", color='red')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Validation Accuracy Over Epochs")
plt.legend()
figures.append(plt.gcf())

plt.show()