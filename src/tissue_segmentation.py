import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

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

class PanopticMelanomaDataset(Dataset):
    def __init__(self, data_root, id_list):
        self.data_root = data_root
        self.ids = id_list

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sample_id = self.ids[idx]

        image = np.load(os.path.join(self.data_root, "images", f"{sample_id}.npy"))
        nuclei_mask = np.load(os.path.join(self.data_root, "nuclei_masks", f"{sample_id}.npy"))
        nuclei_class_map = np.load(os.path.join(self.data_root, "nuclei_class_maps", f"{sample_id}.npy"))
        offset_map = np.load(os.path.join(self.data_root, "offset_maps", f"{sample_id}.npy"))
        tissue_mask = np.load(os.path.join(self.data_root, "tissue_masks", f"{sample_id}.npy"))

        return {
            "image": torch.tensor(image, dtype=torch.float32),
            "nuclei_mask": torch.tensor(nuclei_mask.astype(np.int32), dtype=torch.long),
            "nuclei_class_map": torch.tensor(nuclei_class_map, dtype=torch.long),
            "offset_map": torch.tensor(offset_map, dtype=torch.float32),
            "tissue_mask": torch.tensor(tissue_mask, dtype=torch.long),
            "id": sample_id
        }

class ConvertTo3Channel(MapTransform):
    def __call__(self, data):
        d = dict(data)
        img = d[self.keys[0]]

        # Remove any singleton dimensions
        img = torch.squeeze(img)

        if img.ndim == 2:  # [H, W]
            img = img.unsqueeze(0)

        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)  # grayscale → RGB
        elif img.shape[0] > 3:
            img = img[:3, :, :]  # RGBA or higher → RGB

        d[self.keys[0]] = img
        return d
    
def show_random_examples(dataset, n=3):
    random.seed(42)
    indices = random.sample(range(len(dataset)), n)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))

    for i, idx in enumerate(indices):
        sample = dataset[idx]
        image = sample["image"].numpy().transpose(1, 2, 0)  # [H, W, C]
        nuclei = sample["nuclei_mask"].numpy()
        tissue = sample["tissue_mask"].numpy()

        # Fix channel mismatch: make sure it's 3-channel RGB
        if image.shape[2] > 3:
            image = image[:, :, :3]  # Trim to RGB
        elif image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)  # Grayscale to RGB

        # Normalize
        image = image / image.max()

        # Overlay
        alpha = 0.7  # transparency level for the overlay

        overlay = image.copy()
        overlay[nuclei > 0] = (1 - alpha) * overlay[nuclei > 0] + alpha * np.array([1, 0, 0])   # red
        overlay[tissue > 0] = (1 - alpha) * overlay[tissue > 0] + alpha * np.array([0, 1, 0])   # green

        # Plot
        axes[i, 0].imshow(image)
        axes[i, 0].set_title("Original Image")

        axes[i, 1].imshow(nuclei, cmap="gray")
        axes[i, 1].set_title("Nuclei Mask")

        axes[i, 2].imshow(tissue, cmap="tab10")
        axes[i, 2].set_title("Tissue Mask")

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title("Overlay")

        for j in range(4):
            axes[i, j].axis("off")

    plt.tight_layout()
    plt.show()
    
def visualize_prediction(sample, model, device):
    model.eval()
    with torch.no_grad():
        image = sample["image"].unsqueeze(0).to(device)  # [1, C, H, W]
        label = sample["label"].squeeze().numpy()        # [H, W]
        
        pred = model(image)
        pred_class = torch.argmax(pred, dim=1).squeeze().cpu().numpy()  # [H, W]
        
        image_np = image.squeeze().cpu().numpy().transpose(1, 2, 0)
        if image_np.shape[2] == 1:
            image_np = np.repeat(image_np, 3, axis=2)
        if image_np.shape[2] > 3:
            image_np = image_np[:, :, :3]
        image_np = image_np / image_np.max()

    # Plot
    plt.figure(figsize=(16, 4))

    plt.subplot(1, 4, 1)
    plt.imshow(image_np)
    plt.title("Original Image")

    plt.subplot(1, 4, 2)
    plt.imshow(label, cmap="tab20")
    plt.title("Ground Truth Mask")

    plt.subplot(1, 4, 3)
    plt.imshow(pred_class, cmap="tab20")
    plt.title("Predicted Mask")

    plt.subplot(1, 4, 4)
    overlay = image_np.copy()
    overlay[label > 0] = [0, 1, 0]         # green = GT
    overlay[pred_class > 0] = [1, 0, 0]    # red = prediction
    plt.imshow(overlay)
    plt.title("Overlay (Red=Pred, Green=GT)")

    plt.tight_layout()
    plt.show()


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # Load all sample IDs
    IMG_DIR = os.path.join(BASE_DIR, "output_npy", "images")
    all_ids = sorted([f.replace(".npy", "") for f in os.listdir(IMG_DIR)])

    # First split: train vs (val + test)
    train_ids, valtest_ids = train_test_split(all_ids, test_size=0.30, random_state=42)

    # Second split: validation vs test
    val_ids, test_ids = train_test_split(valtest_ids, test_size=0.5, random_state=42)

    print(f"Train: {len(train_ids)}  Val: {len(val_ids)}  Test: {len(test_ids)}")

    dataset = PanopticMelanomaDataset(os.path.join(BASE_DIR, "output_npy"), all_ids)

    # Show the overall images and masks. Comment it out to not short the overall image
    # show_random_examples(dataset, n=3)
    
    # Create list of dicts
    train_files = [{
        "image": os.path.join(BASE_DIR, "output_npy", "images", f"{id}.npy"),
        "label": os.path.join(BASE_DIR, "output_npy", "tissue_masks", f"{id}.npy")
    } for id in train_ids]
    val_files = [{
        "image": os.path.join(BASE_DIR, "output_npy", "images", f"{id}.npy"),
        "label": os.path.join(BASE_DIR, "output_npy", "tissue_masks", f"{id}.npy")
    } for id in val_ids]

    # Transforms
    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        ConvertTo3Channel(keys=["image"]),
        ResizeD(
            keys=["image"],
            spatial_size=(256, 256),
            mode="bilinear"
        ),
        ResizeD(
            keys=["label"],
            spatial_size=(256, 256),
            mode="nearest"
        ),
        ScaleIntensityd(keys=["image"]),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandRotate90d(keys=["image", "label"], prob=0.5),
        ToTensord(keys=["image", "label"]),
    ])

    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["label"]),
        ConvertTo3Channel(keys=["image"]),
        ResizeD(
            keys=["image"],
            spatial_size=(256, 256),
            mode="bilinear"
        ),
        ResizeD(
            keys=["label"],
            spatial_size=(256, 256),
            mode="nearest"
        ),
        ScaleIntensityd(keys=["image"]),
        ToTensord(keys=["image", "label"]),
    ])

    # Datasets
    train_ds = CacheDataset(data=train_files, transform=train_transforms)
    val_ds = CacheDataset(data=val_files, transform=val_transforms)

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4)

    # Change accorcing to the device
    device = torch.device("cpu") 

    model = SwinUNETR(
        img_size=(256, 256), 
        in_channels=3,
        out_channels=6,
        feature_size=48,
        use_checkpoint=True,
        spatial_dims=2
    ).to(device)

    # Setup
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)


    post_pred = AsDiscrete(argmax=True)
    post_label = AsDiscrete()
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    set_determinism(seed=42)

    # Create output folder
    ckpt_dir = os.path.join(BASE_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    l_ckpt_path = os.path.join(ckpt_dir, "epoch_070.pth")
    ckpt_path = os.path.join(ckpt_dir, "best_model.pth")
    
    # Load checkpoint if exists
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(" Loaded existing checkpoint!")
        
        for idx in range(3):
            sample = val_ds[idx]
            visualize_prediction(sample, model, device)
    else:
        print(" No checkpoint found, starting fresh.")

        # Track best model
        best_dice = 0.0

        # Training loop
        for epoch in range(1, 101):
            print(f"\n Epoch {epoch}")
            model.train()
            epoch_loss = 0

            for batch_data in tqdm(train_loader, desc=" Training", leave=False):
                inputs = batch_data["image"].to(device)
                labels = batch_data["label"].to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            print(f" Train Loss: {avg_loss:.4f}")

            # Validation
            
            model.eval()
            dice_metric.reset()

            with torch.no_grad():
                for val_data in tqdm(val_loader, desc=" Validating", leave=False):
                    val_inputs = val_data["image"].to(device)
                    val_labels = val_data["label"].to(device)

                    val_outputs = model(val_inputs)
                    val_outputs = post_pred(val_outputs)
                    val_labels = post_label(val_labels)

                    dice_metric(y_pred=val_outputs, y=val_labels)

            val_dice = dice_metric.aggregate().item()
            print(f" Validation Dice: {val_dice:.4f}")
            scheduler.step(val_dice)

            # Save best model
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), ckpt_path)
                print(f" Saved new best model with Dice = {val_dice:.4f} ")

            dice_metric.reset()
            
            # Save every 10 epochs
            if epoch % 10 == 0:
                periodic_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pth")
                torch.save(model.state_dict(), periodic_path)
                print(f" Saved model at epoch {epoch} to {periodic_path}")
            
        
if __name__ == "__main__":
    main()
    