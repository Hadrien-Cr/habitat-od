import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from detectron2.checkpoint import DetectionCheckpointer  # type: ignore
from detectron2.config import CfgNode, get_cfg  # type: ignore
from detectron2.data import DatasetCatalog, MetadataCatalog  # type: ignore
from detectron2.data.datasets.builtin import _PREDEFINED_SPLITS_LVIS  # type: ignore
from detectron2.data.datasets.lvis import get_lvis_instances_meta, register_lvis_instances  # type: ignore
from detectron2.data.datasets.lvis_v1_categories import LVIS_CATEGORIES  # type: ignore
from detectron2.modeling import build_model  # type: ignore
from torch import nn
from torchvision.ops import boxes as torchvision_boxes

from common.utils.similarity_utils import visual_similarity_matrix

DETIC_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "Detic"
METADATA_DIR = Path(__file__).resolve().parents[2] / "datasets" / "metadata"
sys.path[:0] = [str(DETIC_ROOT), str(DETIC_ROOT / "third_party" / "CenterNet2")]

from centernet.config import add_centernet_config  # type: ignore  # noqa: E402
from detic.config import add_detic_config  # type: ignore  # noqa: E402
from detic.modeling.utils import reset_cls_test  # type: ignore  # noqa: E402
from detic.modeling.text.text_encoder import build_text_encoder  # type: ignore  # noqa: E402
from detic.modeling.backbone import timm as detic_timm  # type: ignore  # noqa: E402


def _create_timm_resnet(variant: str, out_indices: List[int], pretrained: bool) -> nn.Module:
    """Detic's create_timm_resnet without its edit of timm's default_cfgs (immutable since timm 0.9), which only sets
    pretrained download urls: Detic's TIMM backbone always builds it with pretrained=False."""
    return detic_timm.CustomResNet(out_indices=out_indices, **detic_timm.model_params[variant])


detic_timm.create_timm_resnet = _create_timm_resnet
_torchvision_batched_nms = torchvision_boxes.batched_nms


def _batched_nms(boxes: torch.Tensor, scores: torch.Tensor, idxs: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """torchvision's batched_nms, in one NMS kernel for GPU boxes: past 5,000 boxes it loops over the classes instead, one GPU
    sync each, about 10 s a frame with NYU's 890 classes. CPU boxes keep torchvision's choice."""
    if boxes.is_cuda:
        return torchvision_boxes._batched_nms_coordinate_trick(boxes, scores, idxs, iou_threshold)
    return _torchvision_batched_nms(boxes, scores, idxs, iou_threshold)


torchvision_boxes.batched_nms = _batched_nms

def get_clip_embeddings(vocabulary, prompt='a ', text_encoder=None) -> torch.Tensor:
    if text_encoder is None:
        text_encoder = build_text_encoder(pretrain=True)
        text_encoder.eval()
    texts = [prompt + x for x in vocabulary]
    emb = text_encoder(texts).detach().permute(1, 0).contiguous().cpu()
    return emb

def cosine_similarity(vec1, vec2):
    return torch.dot(vec1, vec2) / (torch.norm(vec1) * torch.norm(vec2))


def _detic_path(path: str) -> str:
    """path resolved against DETIC_ROOT when it names a file there, else as-is (URLs, 'rand', absolute paths)."""
    return str(DETIC_ROOT / path) if path and (DETIC_ROOT / path).exists() else path


def detic_cfg(config_file: str, opts: Sequence[str] = ()) -> CfgNode:
    """Detic config_file merged with opts, its weights and metadata paths resolved from DETIC_ROOT. DATASETS.SHOTS, VIEWS
    and SHOT_SEED are the train split's ShotDraw (common/utils/object_views_dataset.py), BASE_SCHEDULE and
    BASE_EVAL_PERIOD a K-shot run's iterations and evaluation period per shot (main.py; 0 for SOLVER.MAX_ITER's and
    TEST.EVAL_PERIOD's), SOLVER.FINETUNE_MODEL_KEYWORDS
    the parameter name keywords CustomFT_Detic trains, all of them when empty, MODEL.GPU_IDLE_RATIO its sleep after every
    training step and evaluation batch, as a multiple of its duration (detectron_trainer.gpu_idled; 0 for none)."""
    cfg = get_cfg()
    add_centernet_config(cfg)
    add_detic_config(cfg)
    cfg.DATASETS.SHOTS, cfg.DATASETS.VIEWS, cfg.DATASETS.SHOT_SEED = 0, 0, 0
    cfg.DATASETS.BASE_SCHEDULE, cfg.DATASETS.BASE_EVAL_PERIOD = 0, 0
    cfg.SOLVER.FINETUNE_MODEL_KEYWORDS = []
    cfg.MODEL.GPU_IDLE_RATIO = 0.0
    cfg.merge_from_file(config_file)
    cfg.merge_from_list(list(opts))
    cfg.MODEL.WEIGHTS = _detic_path(cfg.MODEL.WEIGHTS)
    cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH = _detic_path(cfg.MODEL.ROI_BOX_HEAD.CAT_FREQ_PATH)
    cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = _detic_path(cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH)
    return cfg


def register_lvis_v1(names: Sequence[str]) -> None:
    """Re-registers detectron2's builtin LVIS v1 splits against DETIC_ROOT/datasets (see setup_detic_data.sh)."""
    datasets_root = str(DETIC_ROOT / "datasets")
    for name in names:
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)
        image_root, json_file = _PREDEFINED_SPLITS_LVIS["lvis_v1"][name]
        register_lvis_instances(name, get_lvis_instances_meta(name), os.path.join(datasets_root, json_file), os.path.join(datasets_root, image_root))


@dataclass(frozen=True)
class Vocabulary:
    """Named class names, whose CLIP text embeddings are cached as METADATA_DIR/<name>.npy next to <name>.txt, the prompts they embed."""

    name: str
    classes: Tuple[str, ...]

    def prompts(self) -> List[str]:
        return [f"a {name.replace('_', ' ')}" for name in self.classes]

    def clip_embeddings(self) -> torch.Tensor:
        """(D, len(classes)) CLIP embeddings of prompts, loaded when <name>.txt holds the same prompts, else computed and saved."""
        prompts, embeddings_path, prompts_path = self.prompts(), METADATA_DIR / f"{self.name}.npy", METADATA_DIR / f"{self.name}.txt"
        if embeddings_path.exists() and prompts_path.exists() and prompts_path.read_text().splitlines() == prompts:
            return torch.from_numpy(np.load(embeddings_path))
        embeddings = get_clip_embeddings(prompts, prompt="")
        METADATA_DIR.mkdir(parents=True, exist_ok=True)
        np.save(embeddings_path, embeddings.numpy())
        prompts_path.write_text("\n".join(prompts) + "\n")
        return embeddings


def build_vocabulary_model(cfg: CfgNode, vocabulary: Vocabulary) -> nn.Module:
    """cfg's model loaded from its MODEL.WEIGHTS, its zero-shot classifier reset to vocabulary's CLIP text embeddings."""
    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    reset_vocabulary(model, vocabulary)
    return model


def dataset_vocabulary(dataset_name: str) -> Vocabulary:
    """The registered dataset's thing classes, as a Vocabulary of its name."""
    return Vocabulary(dataset_name, tuple(MetadataCatalog.get(dataset_name).thing_classes))


def reset_vocabulary(model: nn.Module, vocabulary: Vocabulary) -> None:
    """model's zero-shot classifier, at every cascade stage, reset to vocabulary's CLIP text embeddings."""
    reset_cls_test(model, vocabulary.clip_embeddings(), len(vocabulary.classes))


def matched_classes(vocabulary: Vocabulary, words: List[str], threshold: float) -> List[Tuple[int, str, float]]:
    """(class index, its most similar word, their similarity) of each of vocabulary's classes at least threshold CLIP text
    cosine-similar to some word (both prompted as `a <name>`), most similar first."""
    similarity = visual_similarity_matrix(vocabulary.clip_embeddings().T, get_clip_embeddings(words).T)
    best, word_index = similarity.max(dim=1)
    kept = torch.argsort(best, descending=True)[: int((best >= threshold).sum())]
    return [(int(class_id), words[int(word_index[class_id])], float(best[class_id])) for class_id in kept]


LVIS = Vocabulary("lvis", tuple(category["name"] for category in sorted(LVIS_CATEGORIES, key=lambda category: category["id"])))
