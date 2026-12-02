"""Records the web-image counterpart of a K-shot collection (experiment_readme.md, Web shots; e.g. config/procthor_web.yaml) under
<raw_root>/<run_name>/<class>/, one class of vocab_name after another: up to images_per_class Bing Images results for the
class's query, its entry in queries or else its name, underscores read as spaces (common/utils/scrape_images.py, kept in
<raw_root>/<run_name>/downloads/<query>/ across calls), each downscaled to at most input_image_size a side. The query is the oracle a simulator shot's ground
truth is: Grounding DINO prompted with the class's query alone boxes its instances (at or above
labelling.shot_threshold, the shot the highest-scoring), since a class shares its scores with every other class of a
joint prompt (a television's box went to tv stand, a plunger scored 0.34 instead of 0.88). Prompted with every class of vocab_name, each by its query, it adds the other classes'
boxes at or above labelling.box_threshold that overlap no instance of the queried class by more than _NMS_IOU, and gives
present_classes, the classes of every box at or above labelling.presence_threshold. Within each prompt, a kept box
overlaps no higher-scoring kept one by more than _NMS_IOU. Grounding DINO boxes a query on unrelated images as surely as
on the right ones (an apple on Apple's laptops, a cupboard on calligraphy), so the shot is kept only if SigLIP
classifies its crop as its query, among every class's query and _JUNK_PROMPTS (CropClassifier). Each labelled image is a frame of collect_shots.py's record:
its rgb as frames/<frame_id>.png, and every one of those boxes, the shot's as object 0, in ground_truth_views.json, which
holds these pseudo-labels in place of a ground truth (each mask its filled box, visibility 1 and occlusion 0 unmeasured).
scene.json, written last, lists the class's images as collect_shots.py's lists shots, with one view each, its boxes'
scores by object id instead of a camera and a proposal, or the reason it failed; a class with it is skipped unless
--overwrite. Mosaics as collect_shots.py's. The run's first call saves the config, its classes added, as
<raw_root>/<run_name>/config.yaml, and a call with another config fails.

Usage:
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python habitat_fewshot_od/scrape_shots.py habitat_fewshot_od/config/procthor_web.yaml
"""
import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from detectron2.structures import Instances, pairwise_iou  # type: ignore
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torchvision.ops import nms

from common.env_utils.vocab_constants import VOCABULARIES
from common.utils.coco_utils import write_json
from common.utils.dataset_writers import box_instances
from common.utils.raw_scene import RECORD_JSON, is_recorded, raw_scene_dir, save_annotated_frames, save_run_config, save_views
from common.utils.scrape_images import download_google_images
from common.vision.grounding_dino import GroundingDino
from common.vision.siglip import SiglipEncoder
from habitat_fewshot_od.collect_shots import save_class_mosaics, save_run_mosaic

DOWNLOADS_DIR = "downloads"
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
_NMS_IOU = 0.5
_JUNK_PROMPTS = ("text", "a map", "a screenshot of software", "a logo", "a diagram")  # what image searches return besides objects
_CROP_PADDING = 0.1


@dataclass(frozen=True)
class CropClassifier:
    """SigLIP's zero-shot classification of an image's box among names: a vocabulary's queries and _JUNK_PROMPTS."""

    encoder: SiglipEncoder
    names: List[str]
    prompts: torch.Tensor

    @classmethod
    def of(cls, queries: List[str]) -> "CropClassifier":
        encoder = SiglipEncoder()
        prompts = encoder.text_embeddings([*(f"a photo of a {query}" for query in queries), *(f"a photo of {junk}" for junk in _JUNK_PROMPTS)])
        return cls(encoder, [*queries, *_JUNK_PROMPTS], prompts)

    def label(self, rgb: np.ndarray, box: List[float]) -> str:
        """The name whose prompt best matches rgb's xyxy box, padded by _CROP_PADDING of its size."""
        x0, y0, x1, y1 = box
        pad_x, pad_y = _CROP_PADDING * (x1 - x0), _CROP_PADDING * (y1 - y0)
        crop = rgb[int(max(y0 - pad_y, 0)):int(y1 + pad_y), int(max(x0 - pad_x, 0)):int(x1 + pad_x)]
        return self.names[int((self.encoder.image_embeddings([crop]) @ self.prompts.T).argmax())]


def detect(model: GroundingDino, rgb: np.ndarray) -> Instances:
    return model([{"image": torch.from_numpy(rgb).permute(2, 0, 1), "height": rgb.shape[0], "width": rgb.shape[1]}])[0]["instances"]


def confident_boxes(detections: Instances, threshold: float) -> Instances:
    """detections at or above threshold, each overlapping no higher-scoring kept one by more than _NMS_IOU."""
    confident = detections[detections.scores >= threshold]
    return confident[nms(confident.pred_boxes.tensor, confident.scores, _NMS_IOU)]


def labelled_instances(shot_detections: Instances, vocabulary_detections: Instances, shot_class: int, cfg: DictConfig) -> Optional[Instances]:
    """The shot class's confident_boxes among shot_detections (it prompted alone), the shot first, then the other
    classes' among vocabulary_detections overlapping none of them by more than _NMS_IOU; None without a shot."""
    of_shot_class = confident_boxes(shot_detections, cfg.shot_threshold)
    if not len(of_shot_class):
        return None
    of_shot_class.pred_classes = torch.full_like(of_shot_class.pred_classes, shot_class)
    others = confident_boxes(vocabulary_detections[vocabulary_detections.pred_classes != shot_class], cfg.box_threshold)
    return Instances.cat([of_shot_class, others[pairwise_iou(others.pred_boxes, of_shot_class.pred_boxes).max(dim=1).values <= _NMS_IOU]])


def pseudo_ground_truth(labels: Instances) -> Instances:
    """labels, the shot first, as a frame's ground truth, each one's object id its index."""
    boxes = labels.pred_boxes.tensor.cpu().numpy().copy()
    boxes[:, 2:] -= boxes[:, :2]
    infos = [{"object_id": index, "visibility_fraction": 1.0, "occlusion": 0.0} for index in range(len(labels))]
    return box_instances(boxes, labels.pred_classes.tolist(), infos, labels.image_size)


def view_json(frame_id: int, labels: Instances, vocabulary_detections: Instances, classes: List[str], cfg: DictConfig) -> dict:
    """The view of an image's labels (labelled_instances): its frame id, the shot's xyxy box, every label's score and the present classes."""
    present = vocabulary_detections.pred_classes[vocabulary_detections.scores >= cfg.presence_threshold].tolist()
    return {
        "frame_id": frame_id, "bbox": labels.pred_boxes.tensor[0].tolist(), "scores": labels.scores.tolist(),
        "present_classes": sorted({classes[class_id] for class_id in (*present, int(labels.pred_classes[0]))}),
    }


def class_query(cfg: DictConfig, class_name: str) -> str:
    """class_name's Bing and Grounding DINO query: an ambiguous name (apple, pot, Ottoman) has its own in cfg.queries."""
    return cfg.queries.get(class_name, class_name.replace("_", " "))


def failure_reason(crops: CropClassifier, rgb: np.ndarray, labels: Optional[Instances], query: str, cfg: DictConfig) -> Optional[str]:
    """Why rgb's labels (labelled_instances) of query give no shot: no box of it, or a shot crops classifies otherwise; None if they do."""
    if labels is None:
        return f"no {query} box scored {cfg.labelling.shot_threshold} or more"
    crop_label = crops.label(rgb, labels.pred_boxes.tensor[0].tolist())
    return None if crop_label == query else f"its crop looks like {crop_label}"


def scrape_class(vocabulary_model: GroundingDino, crops: CropClassifier, class_name: str, cfg: DictConfig, class_dir: Path) -> List[dict]:
    """Downloads, labels and saves class_name's web shots under class_dir, its scene.json last, returning their records."""
    classes = list(cfg.classes)
    downloads_dir = class_dir.parent / DOWNLOADS_DIR
    query = class_query(cfg, class_name)
    download_google_images(query, cfg.images_per_class, str(downloads_dir))
    shot_model = GroundingDino([query], cfg.labelling.model).to("cuda")
    records, ground_truth_views = [], []
    for frame_id, path in enumerate(sorted(path for path in (downloads_dir / query).iterdir() if path.suffix.lower() in _IMAGE_SUFFIXES)):
        image = Image.open(path).convert("RGB")
        image.thumbnail((cfg.input_image_size, cfg.input_image_size))
        rgb = np.array(image)
        record, vocabulary_detections = {"query": query, "handle": path.stem, "class": class_name, "object_id": 0, "views": []}, detect(vocabulary_model, rgb)
        labels = labelled_instances(detect(shot_model, rgb), vocabulary_detections, classes.index(class_name), cfg.labelling)
        reason = failure_reason(crops, rgb, labels, query, cfg)
        if reason:
            records.append({**record, "status": "failed", "reason": reason})
            continue
        ground_truth_views += save_annotated_frames(class_dir, [(frame_id, rgb, pseudo_ground_truth(labels))])
        records.append({**record, "status": "ok", "views": [view_json(frame_id, labels, vocabulary_detections, classes, cfg.labelling)]})
    save_views(class_dir, ground_truth_views)
    write_json(class_dir / RECORD_JSON, {"scene": class_name, "shots": records})
    return records


def main(args: argparse.Namespace) -> None:
    cfg = OmegaConf.load(args.config)
    run_dir = Path(cfg.raw_root) / cfg.run_name
    classes = [name for name in VOCABULARIES[cfg.vocab_name][0] if name != "unknown"]
    cfg.classes = classes
    save_run_config(run_dir, cfg)
    queries = [class_query(cfg, class_name) for class_name in classes]
    vocabulary_model, crops = GroundingDino(queries, cfg.labelling.model).to("cuda"), CropClassifier.of(queries)
    for class_name in classes:
        class_dir = raw_scene_dir(cfg, class_name)
        if is_recorded(class_dir) and not args.overwrite:
            print(f"{class_name} already recorded in {class_dir}, skipped (--overwrite relabels it)")
            continue
        shutil.rmtree(class_dir, ignore_errors=True)
        records = scrape_class(vocabulary_model, crops, class_name, cfg, class_dir)
        save_class_mosaics(run_dir, [class_name])
        print(f"{class_name}: {sum(record['status'] == 'ok' for record in records)} of {len(records)} images labelled")
    save_run_mosaic(run_dir, classes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="Web-shot config: run_name, raw_root, input_image_size, vocab_name, images_per_class, labelling.")
    parser.add_argument("--overwrite", action="store_true", help="Relabel a class even if its record is complete (its downloads are kept).")
    main(parser.parse_args())
