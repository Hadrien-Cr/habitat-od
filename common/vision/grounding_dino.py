"""Grounding DINO (Hugging Face transformers) as a detectron2 inference model over a fixed class list: the classes are
prompted as `<class> . <class> . ...`, split into as few prompts as fit its text-token limit, each class scored by the mean
probability of its tokens (the official COCO/LVIS protocol), and the top-scored (query, class) pairs kept."""
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch
from detectron2.structures import Boxes, Instances  # type: ignore
from torch import nn
from torchvision.ops import box_convert
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-base"
PROMPT_SEPARATOR = " . "


@dataclass(frozen=True)
class PromptChunk:
    """A prompt of consecutive classes from first_class on, and its (classes, max_text_len) token-averaging map."""

    text: str
    positive_map: torch.Tensor
    first_class: int


def _class_spans(names: Sequence[str]) -> List[Tuple[int, int]]:
    """(start, end) character span of each of names in PROMPT_SEPARATOR.join(names)."""
    starts = np.cumsum([0] + [len(name) + len(PROMPT_SEPARATOR) for name in names[:-1]])
    return [(int(start), int(start) + len(name)) for start, name in zip(starts, names)]


def _prompt_chunk(tokenizer, names: Sequence[str], first_class: int, max_text_len: int) -> PromptChunk:
    """names' prompt, each class's row of the positive map uniform over the tokens inside its span."""
    text = PROMPT_SEPARATOR.join(names) + PROMPT_SEPARATOR.rstrip()
    offsets = tokenizer(text, return_offsets_mapping=True).offset_mapping
    positive_map = torch.zeros(len(names), max_text_len)
    for class_index, (start, end) in enumerate(_class_spans(names)):
        tokens = [index for index, (token_start, token_end) in enumerate(offsets) if start <= token_start < token_end <= end]
        positive_map[class_index, tokens] = 1 / len(tokens)
    return PromptChunk(text, positive_map, first_class)


def _chunk_bounds(token_counts: Sequence[int], budget: int) -> List[Tuple[int, int]]:
    """(start, end) of consecutive runs of token_counts, greedily packed to at most budget tokens each."""
    bounds, start, used = [], 0, 0
    for index, count in enumerate(token_counts):
        if used + count > budget:
            bounds.append((start, index))
            start, used = index, 0
        used += count
    return bounds + [(start, len(token_counts))]


def prompt_chunks(tokenizer, classes: Sequence[str], max_text_len: int) -> List[PromptChunk]:
    """classes, lowercased with underscores as spaces, in as few prompts as fit max_text_len tokens with [CLS] and [SEP]."""
    names = [name.replace("_", " ").lower() for name in classes]
    token_counts = [len(tokenizer(name + PROMPT_SEPARATOR, add_special_tokens=False).input_ids) for name in names]
    return [_prompt_chunk(tokenizer, names[start:end], start, max_text_len) for start, end in _chunk_bounds(token_counts, max_text_len - 2)]


class GroundingDino(nn.Module):
    """detectron2 model over RGB batched inputs: up to max_detections "instances" each, pred_classes indexing classes."""

    def __init__(self, classes: Sequence[str], model_name: str = GROUNDING_DINO_MODEL, max_detections: int = 100):
        super().__init__()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).eval()
        self.chunks = prompt_chunks(self.processor.tokenizer, classes, self.model.config.max_text_len)
        self.max_detections = max_detections

    @torch.no_grad()
    def forward(self, batched_inputs: List[dict]) -> List[dict]:
        return [{"instances": self._detect(sample["image"].permute(1, 2, 0).numpy(), (sample["height"], sample["width"]))} for sample in batched_inputs]

    def _detect(self, rgb: np.ndarray, image_size: Tuple[int, int]) -> Instances:
        """rgb's top max_detections (box, class) pairs over every chunk, boxes scaled to image_size."""
        detections = Instances.cat([self._chunk_detections(rgb, chunk, image_size) for chunk in self.chunks])
        return detections[detections.scores.argsort(descending=True)[: self.max_detections]]

    def _chunk_detections(self, rgb: np.ndarray, chunk: PromptChunk, image_size: Tuple[int, int]) -> Instances:
        """The top max_detections (query, class) pairs of rgb prompted with chunk, each its query's box and class score."""
        outputs = self.model(**self.processor(images=rgb, text=chunk.text, return_tensors="pt").to(self.model.device))
        class_probs = outputs.logits[0].sigmoid() @ chunk.positive_map.T.to(self.model.device)
        scores, pairs = class_probs.flatten().topk(min(self.max_detections, class_probs.numel()))
        height, width = image_size
        boxes = box_convert(outputs.pred_boxes[0], "cxcywh", "xyxy") * torch.tensor([width, height, width, height], device=self.model.device)
        queries, classes = pairs // class_probs.shape[1], pairs % class_probs.shape[1]
        return Instances(image_size, pred_boxes=Boxes(boxes[queries].cpu()), scores=scores.cpu(), pred_classes=(classes + chunk.first_class).cpu())
