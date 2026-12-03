"""Detic's box-supervised GeneralizedRCNN (CustomRCNN's box path) for fine-tuning on the single-box object views
habitat_embodied_sl/build_dataset.py writes, registered as MODEL.META_ARCHITECTURE "CustomFT_Detic" (example config:
config/r50_detic.yaml). Proposals, in training and inference, come from a frozen teacher copy of the initial
backbone and proposal generator, so localization stays the loaded checkpoint's, the generator following the model's mode
as Foundational FSOD's frozen CenterNet2 does (its training top-k while training); training returns the student ROI heads'
losses on them, box regression's weighted by MODEL.ROI_BOX_HEAD.BBOX_REG_LOSS_WEIGHT, and only the parameters named by a
SOLVER.FINETUNE_MODEL_KEYWORDS keyword trained when it has any (Foundational FSOD's: roi_heads). Each view labels one object of its frame, so the ROI heads (PositiveOnlyDeticCascadeROIHeads)
learn from proposals matched to a ground-truth box only, and unlabeled objects aren't pushed to background. The classifier
is reset to the CLIP text embeddings of the collection config's kept classes, as build_dataset.py's Detector classifies among.

Trained by habitat_embodied_sl/main.py (its ObjectViewsTrainer builds CustomFT_Detic and feeds it an
ObjectViewsDataset variant's balanced_loader).
"""
import copy
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from detectron2.config import configurable  # type: ignore
from detectron2.layers import cat  # type: ignore
from detectron2.modeling import META_ARCH_REGISTRY, ROI_HEADS_REGISTRY, GeneralizedRCNN  # type: ignore
from detectron2.modeling.roi_heads.roi_heads import select_foreground_proposals  # type: ignore
from detectron2.structures import ImageList, Instances  # type: ignore
from torch import nn
from torch.cuda.amp import autocast

from common.utils.detectron_trainer import gpu_idled
from detic.modeling.roi_heads.detic_fast_rcnn import DeticFastRCNNOutputLayers  # type: ignore
from detic.modeling.roi_heads.detic_roi_heads import DeticCascadeROIHeads  # type: ignore


@ROI_HEADS_REGISTRY.register()
class PositiveOnlyDeticCascadeROIHeads(DeticCascadeROIHeads):
    """DeticCascadeROIHeads keeping, at every cascade stage, only the proposals matched to a ground-truth box."""

    def label_and_sample_proposals(self, proposals, targets):
        return select_foreground_proposals(super().label_and_sample_proposals(proposals, targets), self.num_classes)[0]

    def _match_and_label_boxes(self, proposals, stage, targets):
        return select_foreground_proposals(super()._match_and_label_boxes(proposals, stage, targets), self.num_classes)[0]


@META_ARCH_REGISTRY.register()
class CustomFT_Detic(GeneralizedRCNN):
    @configurable
    def __init__(self, *, fp16: bool, box_reg_loss_weight: float, trained_keywords: Sequence[str], gpu_idle_ratio: float, **kwargs):
        super().__init__(**kwargs)
        self.fp16, self.box_reg_loss_weight, self.gpu_idle_ratio = fp16, box_reg_loss_weight, gpu_idle_ratio
        self.proposal_generator.requires_grad_(False)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(parameter.requires_grad and (not trained_keywords or any(keyword in name for keyword in trained_keywords)))
        self.teacher = nn.ModuleDict({
            "backbone": copy.deepcopy(self.backbone), "proposal_generator": copy.deepcopy(self.proposal_generator),
        }).requires_grad_(False)

    @classmethod
    def from_config(cls, cfg):
        ret = super().from_config(cfg)
        ret.update({
            "fp16": cfg.FP16, "box_reg_loss_weight": cfg.MODEL.ROI_BOX_HEAD.BBOX_REG_LOSS_WEIGHT,
            "trained_keywords": list(cfg.SOLVER.FINETUNE_MODEL_KEYWORDS), "gpu_idle_ratio": cfg.MODEL.GPU_IDLE_RATIO,
        })
        return ret

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Loads a checkpoint without a teacher (e.g. Detic's own) with the teacher taking its backbone and proposal
        generator: a FrozenBatchNorm2d with no statistics in the checkpoint would otherwise reset them to identity."""
        student_names = [name for name in state_dict if name.startswith((f"{prefix}backbone.", f"{prefix}proposal_generator."))]
        for name in student_names:
            state_dict.setdefault(f"{prefix}teacher.{name[len(prefix):]}", state_dict[name])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _backbone_features(self, images: ImageList) -> Dict[str, torch.Tensor]:
        """The student backbone's features of images, run in half precision when FP16 as in Detic's CustomRCNN.forward."""
        if not self.fp16:
            return self.backbone(images.tensor)
        with autocast():
            features = self.backbone(images.tensor.half())
        return {name: feature.float() for name, feature in features.items()}

    @torch.no_grad()
    def _teacher_proposals(self, images: ImageList, gt_instances: Optional[List[Instances]]) -> list:
        """The frozen teacher's proposals for images, its backbone's full-precision features fed to its own proposal
        generator, as GeneralizedRCNN.inference does, so they match the loaded checkpoint's own; in training mode the
        generator also computes its losses from gt_instances, which are discarded."""
        return self.teacher["proposal_generator"](images, self.teacher["backbone"](images.tensor), gt_instances)[0]

    def forward(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        """_losses when training (main.py's GpuIdleHook idles each step), else inference's detections, gpu_idled by
        MODEL.GPU_IDLE_RATIO."""
        if self.training:
            return self._losses(batched_inputs)
        with gpu_idled(self.gpu_idle_ratio):
            return self.inference(batched_inputs)

    def _losses(self, batched_inputs: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Weighted ROI-head losses of batched_inputs' boxes on the teacher's proposals."""
        images = self.preprocess_image(batched_inputs)
        gt_instances = [_with_class_weights(x, self.roi_heads.num_classes).to(self.device) for x in batched_inputs]
        features = self._backbone_features(images)
        _, detector_losses = self.roi_heads(images, features, self._teacher_proposals(images, gt_instances), gt_instances)
        return {name: loss * (self.box_reg_loss_weight if name.startswith("loss_box_reg") else 1.0) for name, loss in detector_losses.items()}

    def inference(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        """GeneralizedRCNN.inference's detections, the student's ROI heads run on the teacher's proposals."""
        images = self.preprocess_image(batched_inputs)
        results, _ = self.roi_heads(images, self.backbone(images.tensor), self._teacher_proposals(images, None), None)
        return GeneralizedRCNN._postprocess(results, batched_inputs, images.image_sizes)


def federated_class_weights(record: dict, num_classes: int) -> torch.Tensor:
    """A K-shot frame's weight of each class in the loss of a proposal matched to no box (Foundational FSOD's
    deterministic federated loss, from the record's shot_frame_fields): 1 for the classes absent from it and its labelled
    ones, unless some instance of theirs is left unlabelled there (not_exhaustive_category_ids), 0 for the others."""
    weights = torch.zeros(num_classes)
    weights[record["neg_category_ids"]] = 1
    weights[record["instances"].gt_classes] = 1
    weights[record["not_exhaustive_category_ids"]] = 0
    return weights


def _with_class_weights(record: dict, num_classes: int) -> Instances:
    """record's ground truth, each instance given its frame's federated_class_weights (gt_class_weights) when it has them."""
    instances = record["instances"]
    if "neg_category_ids" in record:
        instances.gt_class_weights = federated_class_weights(record, num_classes).expand(len(instances), -1)
    return instances


def _proposals_with_class_weights(proposals: List[Instances], targets: List[Instances]) -> List[Instances]:
    for proposals_per_image, targets_per_image in zip(proposals, targets):
        proposals_per_image.gt_class_weights = targets_per_image.gt_class_weights[:1].expand(len(proposals_per_image), -1)
    return proposals


class FederatedDeticFastRCNNOutputLayers(DeticFastRCNNOutputLayers):
    """DeticFastRCNNOutputLayers whose sigmoid loss weights each proposal's classes by its gt_class_weights, its own
    class always trained."""

    def losses(self, predictions, proposals, **kwargs):
        self._class_weights = cat([proposal.gt_class_weights for proposal in proposals])  # read by sigmoid_cross_entropy_loss
        return super().losses(predictions, proposals, **kwargs)

    def sigmoid_cross_entropy_loss(self, pred_class_logits, gt_classes):
        if pred_class_logits.numel() == 0:
            return pred_class_logits.new_zeros([1])[0]
        targets = F.one_hot(gt_classes, pred_class_logits.shape[1])[:, :-1].float()
        weights = torch.where(targets.bool(), torch.ones_like(targets), self._class_weights.float())
        losses = F.binary_cross_entropy_with_logits(pred_class_logits[:, :-1], targets, reduction="none")
        return (losses * weights).sum() / len(gt_classes)


@ROI_HEADS_REGISTRY.register()
class FederatedDeticCascadeROIHeads(DeticCascadeROIHeads):
    """DeticCascadeROIHeads whose every stage's proposals carry their frame's federated_class_weights, so a proposal
    matched to no box is a negative only for the classes its frame shows none of, or labels every instance of."""

    @classmethod
    def _init_box_head(cls, cfg, input_shape):
        ret = super()._init_box_head(cfg, input_shape)
        ret["box_predictors"] = [
            FederatedDeticFastRCNNOutputLayers(cfg, box_head.output_shape, box2box_transform=predictor.box2box_transform)
            for box_head, predictor in zip(ret["box_heads"], ret["box_predictors"])
        ]
        return ret

    def label_and_sample_proposals(self, proposals, targets):
        return _proposals_with_class_weights(super().label_and_sample_proposals(proposals, targets), targets)

    def _match_and_label_boxes(self, proposals, stage, targets):
        return _proposals_with_class_weights(super()._match_and_label_boxes(proposals, stage, targets), targets)
