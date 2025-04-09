import os
import json
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

import cv2
from sklearn.model_selection import train_test_split

from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer, DefaultPredictor
from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_train_loader
from detectron2.data.datasets.coco import load_coco_json
from detectron2.data import detection_utils as utils
from detectron2.data import DatasetMapper
import detectron2.data.transforms as T
from detectron2.evaluation import COCOEvaluator
from detectron2 import model_zoo
from detectron2.structures import BoxMode
from detectron2.utils.visualizer import Visualizer
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.engine import HookBase

from pycocotools.coco import COCO
from pycocotools import mask as mask_utils

# Register train
class TrainerWithBitmasks(DefaultTrainer):
    @classmethod
    def build_train_loader(cls, cfg):
        return build_detection_train_loader(
            cfg,
            mapper=DatasetMapper(
                cfg,
                is_train=True,
                augmentations=[
                    T.ResizeShortestEdge(
                        short_edge_length=[640, 672, 704, 736, 768, 800],
                        max_size=1333,
                        sample_style='choice'
                    ),
                    T.RandomFlip()
                ],
                use_instance_mask=True
            )
        )

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, cfg, False, output_folder)
    
class BestCheckpointer(HookBase):
    def __init__(self, eval_period, checkpointer, cfg, metric_name="AP"):
        self._eval_period = eval_period
        self._checkpointer = checkpointer
        self._cfg = cfg
        self._best_metric = -float("inf")
        self._metric_name = metric_name

    def after_step(self):
        next_iter = self.trainer.iter + 1
        is_final = next_iter == self.trainer.max_iter
        is_eval = self._eval_period > 0 and next_iter % self._eval_period == 0

        if is_eval or is_final:
            results = self.trainer.test(self._cfg, self.trainer.model)
            score = results["segm"].get(self._metric_name, 0.0)
            if score > self._best_metric:
                self._best_metric = score
                self._checkpointer.save("best_model")
                print(f"\n New best {self._metric_name}: {score:.4f} saved!")
                
class ValidationLossHook(HookBase):
    def __init__(self, eval_period, patience=5, lr_decay=0.5, min_lr=1e-6):
        self._eval_period = eval_period
        self._patience = patience
        self._lr_decay = lr_decay
        self._min_lr = min_lr
        self._best_metric = -float("inf")
        self._counter = 0

    def after_step(self):
        # Only run every eval_period iterations
        next_iter = self.trainer.iter + 1
        if next_iter % self._eval_period != 0:
            return

        latest_metrics = self.trainer.storage.latest()
        curr_metric = latest_metrics.get("bbox/AP", None)  # or "segm/AP"

        if curr_metric is None:
            return

        # Compare with best so far
        if curr_metric > self._best_metric:
            self._best_metric = curr_metric
            self._counter = 0
        else:
            self._counter += 1
            if self._counter >= self._patience:
                # Decay LR
                for param_group in self.trainer.optimizer.param_groups:
                    old_lr = param_group["lr"]
                    new_lr = max(old_lr * self._lr_decay, self._min_lr)
                    param_group["lr"] = new_lr
                    print(f"\n🔁 Reducing LR from {old_lr:.2e} to {new_lr:.2e} due to no improvement.")
                self._counter = 0  # reset
    
def load_coco_json_with_bitmasks(json_file, image_root, dataset_name):
    coco_api = COCO(json_file)
    dataset_dicts = []

    for img_id in coco_api.imgs:
        record = {}

        img_info = coco_api.imgs[img_id]
        file_name = os.path.join(image_root, img_info["file_name"])
        record["file_name"] = file_name
        record["image_id"] = img_id
        record["height"] = img_info["height"]
        record["width"] = img_info["width"]

        ann_ids = coco_api.getAnnIds(imgIds=img_id)
        objs = []
        for ann in coco_api.loadAnns(ann_ids):
            obj = {
                "bbox": ann["bbox"],
                "bbox_mode": BoxMode.XYWH_ABS,
                "category_id": ann["category_id"],
                "segmentation": ann["segmentation"] if isinstance(ann["segmentation"], list) else ann["segmentation"],  # RLE or polygon
                "iscrowd": ann.get("iscrowd", 0)
            }
            objs.append(obj)
        record["annotations"] = objs
        dataset_dicts.append(record)

    return dataset_dicts

def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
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
            
    
    image_dir = os.path.join(BASE_DIR, "datasets", "nuclei_dataset", "train")
        
    # Register for the dataset
    for fname in os.listdir(image_dir):
        if not fname.endswith(".png"):
            continue
        path = os.path.join(image_dir, fname)
        try:
            with Image.open(path) as img:
                img.verify()  # Only checks for corruption
        except Exception as e:
            print(f"Removing corrupted file: {fname}")
            os.remove(path)
    
    for name in ["nuclei_train", "nuclei_val"]:
        if name in DatasetCatalog.list():
            DatasetCatalog.remove(name)
        if name in MetadataCatalog.list():
            MetadataCatalog.remove(name)

    DatasetCatalog.register("nuclei_train", lambda: load_coco_json_with_bitmasks(
        os.path.join(BASE_DIR, "datasets", "annotations", "instances_train.json"),
        os.path.join(BASE_DIR, "datasets", "nuclei_dataset", "train"),
        "nuclei_train"
    ))

    MetadataCatalog.get("nuclei_train").set(thing_classes=["tumor", "tils", "other"])

    DatasetCatalog.register("nuclei_val", lambda: load_coco_json_with_bitmasks(
        os.path.join(BASE_DIR, "datasets", "annotations", "instances_val.json"),
        os.path.join(BASE_DIR, "datasets", "nuclei_dataset", "train"),
        "nuclei_val"
    ))

    MetadataCatalog.get("nuclei_val").set(thing_classes=["tumor", "tils", "other"])
    
    #Set up for Detectron 2
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))

    # Dataset registration names
    cfg.DATASETS.TRAIN = ("nuclei_train",)
    cfg.DATASETS.TEST = ("nuclei_val",)

    cfg.INPUT.MASK_FORMAT = "bitmask"

    # Training settings
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.SOLVER.BASE_LR = 0.00025
    cfg.SOLVER.MAX_ITER = 3000
    cfg.SOLVER.STEPS = []  # no learning rate decay

    # Model setup
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3  # tumor, tils, other

    # Output directory
    cfg.OUTPUT_DIR = os.path.join(BASE_DIR, "output_maskrcnn")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    # Use pretrained weights
    cfg.MODEL.WEIGHTS = "detectron2://COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl"
    cfg.MODEL.DEVICE = "cpu"
    
    # Save each 200 iteration
    cfg.SOLVER.CHECKPOINT_PERIOD = 200

    cfg.TEST.EVAL_PERIOD = 300

    # Create trainer
    trainer = TrainerWithBitmasks(cfg)

    # Setup checkpoint path
    checkpoint_path = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")  # or "model_best.pth" if you name it differently

    # Create checkpointer
    checkpointer = DetectionCheckpointer(trainer.model, cfg.OUTPUT_DIR)

    # Check if checkpoint exists
    if os.path.exists(checkpoint_path):
        print(f" Found checkpoint at {checkpoint_path}, loading for evaluation...")
        checkpointer.load(checkpoint_path)

    # else:
    #     print(" No checkpoint found, starting training...")
        
        # Hook to save best checkpoint
        trainer.register_hooks([
            BestCheckpointer(
                eval_period=cfg.TEST.EVAL_PERIOD,
                checkpointer=checkpointer,
                cfg=cfg,
                metric_name="AP"
            )
        ])
        
        trainer.register_hooks([
            BestCheckpointer(
                eval_period=cfg.TEST.EVAL_PERIOD,
                checkpointer=checkpointer,
                cfg=cfg,
                metric_name="AP"
            ),
            ValidationLossHook(eval_period=cfg.TEST.EVAL_PERIOD, patience=3, lr_decay=0.5)
        ])

        trainer.resume_or_load(resume=False)
        trainer.train()

    # Reuse your cfg, but switch it to inference mode
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")  # or last_checkpoint
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.2  # confidence threshold for predictions
    cfg.DATASETS.TEST = ("nuclei_val",)  # pick split to preview
    predictor = DefaultPredictor(cfg)

    dataset_dicts = DatasetCatalog.get("nuclei_val")
    metadata = MetadataCatalog.get("nuclei_val")

    # Pick a random image from val set
    sample = random.choice(dataset_dicts)
    img = cv2.imread(sample["file_name"])

    # Run model inference
    outputs = predictor(img)

    # Convert to RGB for matplotlib
    img_rgb = img[:, :, ::-1]

    # Draw predictions
    v = Visualizer(img_rgb, metadata=metadata, scale=0.8)
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))

    # Show with matplotlib
    plt.figure(figsize=(10, 10))
    plt.imshow(out.get_image())
    plt.axis("off")
    plt.title("Predicted Nuclei Masks")
    plt.show()

if __name__ == "__main__":
    main()

