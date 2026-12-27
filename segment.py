"""Step 1: find the objects in the image.

Photos and drawings need different models, so CLIP first decides which kind of image it is:
    photo   -> EoMT, a panoptic segmentation model trained on COCO
    drawing -> Grounding DINO (boxes from text) + SAM 2.1 (mask for each box)
Both return a list of (mask, label, score), and the masks never overlap.
"""
import numpy as np
import torch
import torchvision
from PIL import Image
from transformers import (AutoImageProcessor, AutoModelForZeroShotObjectDetection, AutoProcessor, CLIPModel,
                          CLIPProcessor, EomtForUniversalSegmentation, Sam2Model, Sam2Processor)

DEVICE = "cuda"

PHOTO_PROMPTS = ["a photograph", "a photo of a real scene", "a real-world photo taken with a camera"]
DRAWING_PROMPTS = ["an anime illustration", "a cartoon drawing", "a flat vector graphic design",
                   "a digital illustration", "a poster with flat colours and text"]

COCO_OBJECTS = """person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant,
stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella,
handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard,
surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli,
carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote,
keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear,
hair drier, toothbrush""".replace("\n", " ").split(", ")
# extra words that are common in drawings but are not COCO classes
EXTRA_OBJECTS = ["character", "girl", "boy", "man", "woman", "tree", "house", "lamp", "flower"]


class PhotoOrDrawing:
    """Zero-shot CLIP classifier: compares the image with a few text prompts."""

    def __init__(self, name="openai/clip-vit-large-patch14"):
        self.processor = CLIPProcessor.from_pretrained(name)
        self.model = CLIPModel.from_pretrained(name, torch_dtype=torch.float16).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, image):
        inputs = self.processor(text=PHOTO_PROMPTS + DRAWING_PROMPTS, images=image, return_tensors="pt", padding=True)
        inputs = inputs.to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].half()
        probs = self.model(**inputs).logits_per_image.float().softmax(-1)[0]
        return "photo" if probs[:len(PHOTO_PROMPTS)].sum() >= 0.5 else "drawing"


class PhotoSegmenter:
    """EoMT panoptic segmentation. Only countable objects are kept, the rest (sky, road...) is background."""

    def __init__(self, name="tue-mps/coco_panoptic_eomt_large_640", threshold=0.8):
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = EomtForUniversalSegmentation.from_pretrained(name, torch_dtype=torch.float16).to(DEVICE).eval()
        self.threshold = threshold

    @torch.no_grad()
    def __call__(self, image):
        inputs = self.processor(images=image, return_tensors="pt").to(DEVICE)
        inputs = {k: v.half() if v.is_floating_point() else v for k, v in inputs.items()}
        result = self.processor.post_process_panoptic_segmentation(
            self.model(**inputs), target_sizes=[image.shape[:2]], threshold=self.threshold, stuff_classes=[])[0]
        segmentation = result["segmentation"].cpu().numpy()
        objects = []
        for s in result["segments_info"]:
            mask = segmentation == s["id"]
            if s["label_id"] < 80 and mask.any():           # COCO panoptic ids 0-79 are objects, 80+ are "stuff"
                objects.append((mask, self.model.config.id2label[s["label_id"]], float(s["score"])))
        return objects


class DrawingSegmenter:
    """Grounding DINO + SAM 2.1.

    first version: keep detections with score >= 0.30. This misses many flat objects.
    final version: start from weak detections (>= 0.12), remove duplicate masks, then run the detector again on a
                   smaller copy of the image. An object is kept if it is found again in the same place (>= 0.18).
    """

    def __init__(self, second_look=True, detector="IDEA-Research/grounding-dino-base",
                 sam="facebook/sam2.1-hiera-large"):
        self.det_processor = AutoProcessor.from_pretrained(detector)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(detector).to(DEVICE).eval()
        self.sam_processor = Sam2Processor.from_pretrained(sam)
        self.sam = Sam2Model.from_pretrained(sam).to(DEVICE).eval()
        self.second_look = second_look
        words = sorted(COCO_OBJECTS + EXTRA_OBJECTS)
        self.word_groups = [words[i:i + 20] for i in range(0, len(words), 20)]    # the text input has a length limit

    @torch.no_grad()
    def detect(self, image, words, threshold, text_threshold, size=None):
        kwargs = dict(size=size) if size else {}
        inputs = self.det_processor(images=image, text=". ".join(words) + ".", return_tensors="pt", **kwargs).to(DEVICE)
        r = self.det_processor.post_process_grounded_object_detection(
            self.detector(**inputs), inputs.input_ids, threshold=threshold, text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)])[0]
        return r["boxes"].float().cpu(), r["scores"].float().cpu(), list(r["text_labels"])

    @torch.no_grad()
    def segment_boxes(self, image, boxes):
        masks = []
        for i in range(0, len(boxes), 12):                  # small batches to save GPU memory
            inputs = self.sam_processor(images=image, input_boxes=[boxes[i:i + 12].tolist()], return_tensors="pt").to(DEVICE)
            with torch.autocast("cuda", torch.float16):
                out = self.sam(**inputs, multimask_output=False)
            m = self.sam_processor.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"].cpu())[0]
            masks.append(m[:, 0].numpy() > 0)
        return np.concatenate(masks)

    def __call__(self, image):
        image = Image.fromarray(image)
        low = 0.10 if self.second_look else 0.30
        found = [self.detect(image, words, low, 0.10 if self.second_look else 0.25) for words in self.word_groups]
        boxes, scores = torch.cat([f[0] for f in found]), torch.cat([f[1] for f in found])
        labels = [label for f in found for label in f[2]]
        keep = torchvision.ops.nms(boxes, scores, 0.7)[:60]                  # sorted by score
        keep = keep[scores[keep] >= (0.12 if self.second_look else 0.30)]
        if len(keep) == 0:
            return []
        masks = self.segment_boxes(image, boxes[keep])
        objects = [(m, labels[i], float(scores[i])) for m, i in zip(masks, keep.tolist())]
        if self.second_look:
            objects = self.look_again(image, self.remove_duplicates(objects))
        return [(mask, self.clean_label(label), score) for mask, label, score in self.separate(objects)]

    @staticmethod
    def clean_label(label):
        """The detector may return merged words such as "tree umbrella". Keep the longest known one."""
        known = [w for w in COCO_OBJECTS + EXTRA_OBJECTS if w in label.lower()]
        return max(known, key=len) if known else label

    @staticmethod
    def remove_duplicates(objects, max_objects=16):
        """Drop masks that are almost the same as a better one, tiny masks, and weak masks that cover the whole scene."""
        kept = []
        for mask, label, score in objects:
            area = mask.mean()
            if area < 0.002 or (area > 0.6 and score < 0.30):
                continue
            if any((mask & m).sum() > 0.85 * (mask | m).sum() for m, _, _ in kept):
                continue
            kept.append((mask, label, score))
        return kept[:max_objects]

    def look_again(self, image, objects, threshold=0.18):
        """Second look: detect on a smaller image and use the score of the box that matches the mask."""
        cache, confirmed = {}, []
        for mask, label, _ in objects:
            group = next((g for g, words in enumerate(self.word_groups) if any(w in label.lower() for w in words)), 0)
            if group not in cache:
                cache[group] = self.detect(image, self.word_groups[group], 0.05, 0.05,
                                           size=dict(shortest_edge=480, longest_edge=800))
            ys, xs = np.where(mask)
            mask_box = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]]).float()
            boxes, scores, _ = cache[group]
            same_place = torchvision.ops.box_iou(mask_box, boxes)[0] >= 0.6
            score = float(scores[same_place].max()) if same_place.any() else 0.0
            if score >= threshold:
                confirmed.append((mask, label, score))
        return confirmed

    def separate(self, objects):
        """Make the masks disjoint. If two objects overlap, the one with the higher score gets the pixels."""
        objects = sorted(objects, key=lambda o: -o[2])
        taken, result = None, []
        for mask, label, score in objects:
            taken = np.zeros_like(mask) if taken is None else taken
            visible = mask & ~taken
            # mostly covered by a better object: a part, not a separate object
            if visible.sum() < (max(0.5 * mask.sum(), 0.002 * mask.size) if self.second_look else 16):
                continue
            taken |= visible
            result.append((visible, label, score))
        return result
