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
from detectron2.engine import DefaultTrainer, DefaultPredictor, HookBase
from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_train_loader, build_detection_test_loader
from detectron2.data.datasets.coco import load_coco_json
from detectron2.data import detection_utils as utils
from detectron2.data import DatasetMapper
import detectron2.data.transforms as T
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2 import model_zoo
from detectron2.structures import BoxMode
from detectron2.utils.visualizer import Visualizer
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.engine import hooks as hooks_module
from detectron2.model_zoo import get_checkpoint_url
from pycocotools.coco import COCO

# ==============================================================
# Custom Trainer with Bitmask support and extra hooks for evaluation
# ==============================================================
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
        return COCOEvaluator(
            dataset_name=dataset_name,
            tasks=("segm",),
            distributed=False,
            output_dir=output_folder
        )

    def build_hooks(self):
        hooks = super().build_hooks()
        # Remove all EvalHooks to avoid duplicates
        hooks = [h for h in hooks if not isinstance(h, hooks_module.EvalHook)]
        # Add custom hooks
        hooks.append(
            BestCheckpointer(
                eval_period=self.cfg.TEST.EVAL_PERIOD,
                checkpointer=DetectionCheckpointer(self.model, self.cfg.OUTPUT_DIR),
                cfg=self.cfg,
                metric_name="AP"
            )
        )
        hooks.append(
            ValidationLossHook(
                eval_period=self.cfg.TEST.EVAL_PERIOD,
                patience=3,
                lr_decay=0.5
            )
        )
        return hooks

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
                self._checkpointer.save("model_best")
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
        # Changed key from "bbox/AP" to "segm/AP" to match segmentation evaluation.
        curr_metric = latest_metrics.get("segm/AP", None)
        if curr_metric is None:
            return

        if curr_metric > self._best_metric:
            self._best_metric = curr_metric
            self._counter = 0
        else:
            self._counter += 1
            if self._counter >= self._patience:
                for param_group in self.trainer.optimizer.param_groups:
                    old_lr = param_group["lr"]
                    new_lr = max(old_lr * self._lr_decay, self._min_lr)
                    param_group["lr"] = new_lr
                    print(f"\n Reducing LR from {old_lr:.2e} to {new_lr:.2e} due to no improvement.")
                self._counter = 0  # reset

# ==============================================================
# Utility Function: Load COCO JSON with Bitmask Annotations
# ==============================================================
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
                "segmentation": ann["segmentation"],
                "iscrowd": ann.get("iscrowd", 0)
            }
            objs.append(obj)
        record["annotations"] = objs
        dataset_dicts.append(record)
    return dataset_dicts

# ==============================================================
# Main Function: Dataset Setup, Training, Evaluation, Inference, and Visualization
# ==============================================================
def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # Ensure the training image directory is clean
    image_dir = os.path.join(BASE_DIR, "datasets", "nuclei_dataset", "train")
    for fname in os.listdir(image_dir):
        if not fname.endswith(".png"):
            continue
        path = os.path.join(image_dir, fname)
        try:
            with Image.open(path) as img:
                img.verify()  # Verify image integrity
        except Exception as e:
            print(f"Removing corrupted file: {fname}")
            os.remove(path)
    
    # Register datasets
    for name in ["nuclei_train", "nuclei_val"]:
        if name in DatasetCatalog.list():
            DatasetCatalog.remove(name)
        if name in MetadataCatalog.list():
            MetadataCatalog.remove(name)

    DatasetCatalog.register("nuclei_train", lambda: load_coco_json_with_bitmasks(
        os.path.join(BASE_DIR, "datasets", "annotations", "instances_train.json"),
        image_dir,
        "nuclei_train"
    ))
    MetadataCatalog.get("nuclei_train").set(thing_classes=["tumor", "tils", "other"])

    DatasetCatalog.register("nuclei_val", lambda: load_coco_json_with_bitmasks(
        os.path.join(BASE_DIR, "datasets", "annotations", "instances_val.json"),
        image_dir,
        "nuclei_val"
    ))
    MetadataCatalog.get("nuclei_val").set(thing_classes=["tumor", "tils", "other"])
    
    # Setup ../detectron2 configuration
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.DATASETS.TRAIN = ("nuclei_train",)
    cfg.DATASETS.TEST = ("nuclei_val",)
    cfg.INPUT.MASK_FORMAT = "bitmask"

    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.SOLVER.IMS_PER_BATCH = 8 # Changed
    cfg.SOLVER.BASE_LR = 0.0005 # Changed
    # cfg.SOLVER.MAX_ITER = 100  # Set low for testing; increase for real training.
    cfg.SOLVER.STEPS = []     # No learning rate decay

    # Adjust image sizes for training
    cfg.INPUT.MIN_SIZE_TRAIN = (256,)
    cfg.INPUT.MAX_SIZE_TRAIN = 512

    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3  # tumor, tils, other

    cfg.OUTPUT_DIR = os.path.join(BASE_DIR, "output_maskrcnn")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    # Use pretrained weights from ../detectron2 model zoo
    cfg.MODEL.WEIGHTS = get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    cfg.MODEL.DEVICE = "cuda"  # Use GPU if available
    
    import math
    num_images      = len(DatasetCatalog.get("nuclei_train"))
    batch_size      = cfg.SOLVER.IMS_PER_BATCH
    iters_per_epoch = math.ceil(num_images / batch_size)

    num_epochs = 100
    cfg.SOLVER.MAX_ITER          = num_epochs * iters_per_epoch
    cfg.TEST.EVAL_PERIOD         = iters_per_epoch
    cfg.SOLVER.CHECKPOINT_PERIOD = iters_per_epoch
    cfg.SOLVER.STEPS             = [
        7 * iters_per_epoch,
        13 * iters_per_epoch,
    ]

    # Create the Trainer with custom hooks
    trainer = TrainerWithBitmasks(cfg)

    # Define checkpoint path to load best model if available
    checkpoint_path = os.path.join(cfg.OUTPUT_DIR, "nuclei_model_best.pth")
    checkpointer = DetectionCheckpointer(trainer.model, cfg.OUTPUT_DIR)

    if os.path.exists(checkpoint_path):
        print(f"Found checkpoint at {checkpoint_path}, loading for evaluation...")
        checkpointer.load(checkpoint_path)
    else:
        print("No checkpoint found, starting training...")
        trainer.resume_or_load(resume=False)
        trainer.train()

    # -----------------------------------------------------
    # Evaluation: run on validation dataset and save metrics.
    # -----------------------------------------------------
    evaluator = COCOEvaluator("nuclei_val", cfg, False, output_dir=cfg.OUTPUT_DIR)
    val_loader = build_detection_test_loader(cfg, "nuclei_val")
    eval_metrics = inference_on_dataset(trainer.model, val_loader, evaluator)
    print("Evaluation metrics:", eval_metrics)

    metrics_file = os.path.join(cfg.OUTPUT_DIR, "nuclei_performance_metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(eval_metrics, f, indent=4)
    print(f"Saved performance metrics to {metrics_file}")

    # -----------------------------------------------------
    # Inference on a sample image for visualization.
    # -----------------------------------------------------
    cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.2  # Confidence threshold for predictions.
    cfg.DATASETS.TEST = ("nuclei_val",)
    predictor = DefaultPredictor(cfg)

    dataset_dicts = DatasetCatalog.get("nuclei_val")
    metadata = MetadataCatalog.get("nuclei_val")

    sample = random.choice(dataset_dicts)
    img = cv2.imread(sample["file_name"])

    outputs = predictor(img)
    img_rgb = img[:, :, ::-1]  # Convert BGR to RGB for display.
    v = Visualizer(img_rgb, metadata=metadata, scale=0.8)
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))

    plt.figure(figsize=(10, 10))
    plt.imshow(out.get_image())
    plt.axis("off")
    plt.title("Predicted Nuclei Masks")
    plt.show()

if __name__ == "__main__":
    main()
