import os
import random
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from tqdm import tqdm
from shapely.geometry import shape
from sklearn.model_selection import train_test_split

from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, ResizeD,
    ScaleIntensityd, RandFlipd, RandRotate90d, ToTensord,
    AsDiscrete, MapTransform
)
from monai.data import CacheDataset
from monai.networks.nets import SwinUNETR
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.utils import set_determinism

# =============================================================================
# Helper to compute IoU and pixel accuracy
# =============================================================================
def compute_iou_and_acc(pred: torch.Tensor, label: torch.Tensor, num_classes: int):
    """
    pred, label: torch.LongTensor of shape [B, H, W]
    returns: mean_iou (float), pixel_acc (float)
    """
    pred_flat  = pred.view(-1)
    label_flat = label.view(-1)
    correct    = (pred_flat == label_flat).sum().item()
    total      = label_flat.numel()

    ious = []
    for c in range(num_classes):
        pred_c  = (pred_flat == c)
        label_c = (label_flat == c)
        inter   = (pred_c & label_c).sum().item()
        union   = (pred_c | label_c).sum().item()
        if union > 0:
            ious.append(inter / union)
        else:
            # class c absent in both pred and label → perfect overlap
            ious.append(1.0)

    mean_iou = float(np.mean(ious)) if ious else 0.0
    pixel_acc = correct / total
    return mean_iou, pixel_acc


# =============================================================================
# Dataset and transforms for demonstration
# =============================================================================
class PanopticMelanomaDataset(Dataset):
    def __init__(self, data_root, id_list):
        self.data_root = data_root
        self.ids = id_list

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sample_id = self.ids[idx]
        image = np.load(os.path.join(self.data_root, "images", f"{sample_id}.npy"))
        # The training focuses on tissue segmentation; here we use tissue masks as the label.
        tissue_mask = np.load(os.path.join(self.data_root, "tissue_masks", f"{sample_id}.npy"))
        return {
            "image": torch.tensor(image, dtype=torch.float32),
            "label": torch.tensor(tissue_mask, dtype=torch.long),
            "id": sample_id
        }

class ConvertTo3Channel(MapTransform):
    def __call__(self, data):
        d = dict(data)
        img = d[self.keys[0]]
        # Remove any singleton dimensions.
        img = torch.squeeze(img)
        if img.ndim == 2:  # [H, W]
            img = img.unsqueeze(0)
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)  # Convert grayscale to RGB.
        elif img.shape[0] > 3:
            img = img[:3, :, :]  # Discard extra channels (e.g., alpha).
        d[self.keys[0]] = img
        return d

def show_random_examples(dataset, n=3):
    random.seed(42)
    indices = random.sample(range(len(dataset)), n)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    for i, idx in enumerate(indices):
        sample = dataset[idx]
        image = sample["image"].numpy().transpose(1, 2, 0)  # [H, W, C]
        tissue = sample["label"].numpy()

        # Fix channel mismatch for display.
        if image.shape[2] > 3:
            image = image[:, :, :3]
        elif image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)
        image = image / image.max()

        axes[i, 0].imshow(image)
        axes[i, 0].set_title("Original Image")
        axes[i, 1].imshow(tissue, cmap="tab10", vmin=0, vmax=5)
        axes[i, 1].set_title("Tissue Mask (0–5)")
        for j in range(2):
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.show()

def visualize_prediction(dataset, model, device):
    idx = random.randint(0, len(dataset) - 1)
    sample = dataset[idx]
    print("Selected sample index:", idx)
    model.eval()
    with torch.no_grad():
        image = sample["image"].unsqueeze(0).to(device)  # [1, C, H, W]
        label = sample["label"].unsqueeze(0).to(device)  # [1, 1, H, W]
        output = model(image)
        # Interpolate output to match label size.
        output = F.interpolate(output, size=label.shape[-2:], mode="bilinear", align_corners=False)
        pred = torch.argmax(output, dim=1).squeeze().cpu().numpy()  # [H, W]
        label_np = label.squeeze().cpu().numpy()  # [H, W]
        image_np = image.squeeze().cpu().numpy().transpose(1, 2, 0)  # [H, W, C]
        if image_np.ndim == 2:
            image_np = np.repeat(image_np[:, :, np.newaxis], 3, axis=2)
        elif image_np.shape[2] > 3:
            image_np = image_np[:, :, :3]
        image_np = image_np / image_np.max()
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image_np)
        axes[0].set_title("Original Image")
        axes[0].axis("off")
        axes[1].imshow(label_np, cmap="tab20")
        axes[1].set_title("Ground Truth Mask")
        axes[1].axis("off")
        axes[2].imshow(pred, cmap="tab20")
        axes[2].set_title("Predicted Mask")
        axes[2].axis("off")
        plt.tight_layout()
        plt.show()

def my_one_hot(tensor, num_classes):
    """
    Converts an integer label tensor of shape [B, 1, H, W] into one-hot encoding
    with shape [B, num_classes, H, W].

    Parameters:
        tensor (torch.Tensor): A tensor with shape [B, 1, H, W] containing class indices.
        num_classes (int): The total number of classes.
    
    Returns:
        torch.Tensor: One-hot encoded tensor with shape [B, num_classes, H, W].
    """
    # Ensure the tensor is of integer type.
    tensor = tensor.long()
    # Remove the singleton channel dimension: [B, 1, H, W] -> [B, H, W]
    tensor = tensor.squeeze(1)
    # Use torch.nn.functional.one_hot to convert. This returns shape [B, H, W, num_classes]
    one_hot = F.one_hot(tensor, num_classes=num_classes)
    # Permute the dimensions to obtain shape [B, num_classes, H, W]
    one_hot = one_hot.permute(0, 3, 1, 2).float()
    return one_hot


def main():
    set_determinism(seed=42)

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    IMG_DIR = os.path.join(BASE_DIR, "output_npy", "images")
    all_ids = sorted([f.replace(".npy", "") for f in os.listdir(IMG_DIR) if f.endswith(".npy")])
    print(f"Found {len(all_ids)} samples.")

    from sklearn.model_selection import train_test_split
    train_ids, valtest_ids = train_test_split(all_ids, test_size=0.30, random_state=42)
    val_ids, test_ids = train_test_split(valtest_ids, test_size=0.5, random_state=42)
    print(f"Train: {len(train_ids)}  Val: {len(val_ids)}  Test: {len(test_ids)}")

    def mk_list(ids):
        return [{
            "image": os.path.join(BASE_DIR, "output_npy", "images", f"{i}.npy"),
            "label": os.path.join(BASE_DIR, "output_npy", "tissue_masks", f"{i}.npy")
        } for i in ids]

    train_files = mk_list(train_ids)
    val_files   = mk_list(val_ids)

    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        ConvertTo3Channel(keys=["image"]),
        ResizeD(keys=["image"], spatial_size=(256, 256), mode="bilinear"),
        ResizeD(keys=["label"], spatial_size=(256, 256), mode="nearest"),
        ScaleIntensityd(keys=["image"]),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandRotate90d(keys=["image", "label"], prob=0.5),
        ToTensord(keys=["image", "label"]),
    ])

    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        ConvertTo3Channel(keys=["image"]),
        ResizeD(keys=["image"], spatial_size=(256, 256), mode="bilinear"),
        ResizeD(keys=["label"], spatial_size=(256, 256), mode="nearest"),
        ScaleIntensityd(keys=["image"]),
        ToTensord(keys=["image", "label"]),
    ])

    train_ds = CacheDataset(data=train_files, transform=train_transforms)
    val_ds   = CacheDataset(data=val_files,   transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=4, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SwinUNETR(
        img_size=(256, 256),
        in_channels=3,
        out_channels=6,
        feature_size=48,
        use_checkpoint=True,
        spatial_dims=2
    ).to(device)

    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)

    # IMPORTANT: For multi-class dice, pass [B, C, H, W] one-hot.
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    ckpt_dir  = os.path.join(BASE_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "tissue_best_model.pth")
    metrics_file = os.path.join(ckpt_dir, "tissue_performance_metrics.json")

    metrics_record = {
        "epoch": [], "train_loss": [], "val_dice": [], "val_iou": [], "val_acc": []
    }

    # Optionally, load existing checkpoint
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("Loaded existing checkpoint!")
        for _ in range(3):
            visualize_prediction(val_ds, model, device)
        return
    else:
        print("No checkpoint found, starting fresh.")

    best_dice = 0.0
    num_epochs = 180

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        model.train()
        epoch_loss = 0.0

        # -------------------------
        #      TRAINING LOOP
        # -------------------------
        for batch_data in tqdm(train_loader, desc="Training", leave=False):
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            optimizer.zero_grad()

            outputs = model(inputs)  # [B, 6, H_out, W_out]
            loss = loss_fn(outputs, labels)  # DiceCELoss with one-hot inside
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        print(f"Train Loss: {avg_loss:.4f}")

        # -------------------------
        #      VALIDATION LOOP
        # -------------------------
        model.eval()
        dice_metric.reset()
        iou_list, acc_list = [], []

        with torch.no_grad():
            for val_data in tqdm(val_loader, desc="Validating", leave=False):
                val_inputs = val_data["image"].to(device)
                val_labels = val_data["label"].to(device)   # [B,1,H,W]

                # Forward pass
                val_outputs = model(val_inputs)            # [B,6,H_out,W_out]
                val_outputs = F.interpolate(val_outputs,
                                            size=val_labels.shape[-2:],
                                            mode="bilinear",
                                            align_corners=False)

                # -------------------------
                #  FIXED DICE CALC
                # -------------------------
                # Convert to one-hot for the dice metric
                val_pred = torch.argmax(val_outputs, dim=1, keepdim=True)
                val_pred_1hot = my_one_hot(val_pred, 6)   # [B,6,H,W]
                val_lab_1hot  = my_one_hot(val_labels, 6)    # [B,6,H,W]

                val_pred_plain = torch.tensor(val_pred_1hot.cpu().numpy(), device=device)
                val_lab_plain  = torch.tensor(val_lab_1hot.cpu().numpy(), device=device)
                val_pred_plain = val_pred_plain.float().to(device)
                val_lab_plain  = val_lab_plain.float().to(device)
                
                dice_metric(y_pred=val_pred_plain, y=val_lab_plain)

                # For IoU and pixel accuracy, just need int labels
                preds  = torch.argmax(val_outputs, dim=1)  # [B,H,W]
                labels = val_labels.squeeze(1).long()      # [B,H,W]
                biou, bacc = compute_iou_and_acc(preds, labels, num_classes=6)
                iou_list.append(biou)
                acc_list.append(bacc)

        # Now aggregate the dice
        val_dice = dice_metric.aggregate().item()
        dice_metric.reset()

        val_iou  = float(np.mean(iou_list))
        val_acc  = float(np.mean(acc_list))
        print(f"Validation → Dice: {val_dice:.4f}, IoU: {val_iou:.4f}, Acc: {val_acc:.4f}")

        scheduler.step(val_dice)

        metrics_record["epoch"].append(epoch)
        metrics_record["train_loss"].append(avg_loss)
        metrics_record["val_dice"].append(val_dice)
        metrics_record["val_iou"].append(val_iou)
        metrics_record["val_acc"].append(val_acc)

        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved new best model with Dice = {val_dice:.4f}")

        # Periodically save checkpoints
        if epoch % 10 == 0:
            periodic_path = os.path.join(ckpt_dir, f"tissue_epoch_{epoch:03d}.pth")
            torch.save(model.state_dict(), periodic_path)
            print(f"Saved checkpoint at epoch {epoch} to {periodic_path}")

    # Save metrics to file
    with open(metrics_file, "w") as f:
        json.dump(metrics_record, f, indent=4)
    print(f"Saved performance metrics to {metrics_file}")

    # Final visualization
    for _ in range(3):
        visualize_prediction(val_ds, model, device)

if __name__ == "__main__":
    main()
