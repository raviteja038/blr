import random
from typing import List, Tuple

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


def build_model(num_classes: int) -> nn.Module:
    # Transfer Learning: MobileNetV2
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def get_transforms(img_size: int = 224):
    # Resize->CenterCrop is stable for smear images too
    train_tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tfm, val_tfm


@torch.no_grad()
def predict_topk_single(
    model: nn.Module,
    img_path: str,
    class_names: List[str],
    device: str = "cpu",
    topk: int = 3,
    img_size: int = 224
) -> Tuple[str, float, List[Tuple[str, float]]]:
    _, val_tfm = get_transforms(img_size)
    img = Image.open(img_path).convert("RGB")
    x = val_tfm(img).unsqueeze(0).to(device)

    logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0)

    conf, idx = torch.max(probs, dim=0)
    pred = class_names[int(idx)]

    k = min(topk, len(class_names))
    vals, inds = torch.topk(probs, k=k)
    top_list = [(class_names[int(i)], float(v)) for v, i in zip(vals, inds)]
    return pred, float(conf), top_list


@torch.no_grad()
def predict_topk_patches(
    model: nn.Module,
    img_path: str,
    class_names: List[str],
    device: str = "cpu",
    topk: int = 3,
    crop_size: int = 224,
    n_patches: int = 20
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """
    Best for smear images: sample random patches and take the patch with highest confidence.
    """
    _, val_tfm = get_transforms(crop_size)
    img = Image.open(img_path).convert("RGB")
    w, h = img.size

    # If image smaller than crop_size, resize up
    if w < crop_size or h < crop_size:
        new_w = max(w, crop_size)
        new_h = max(h, crop_size)
        img = img.resize((new_w, new_h))
        w, h = img.size

    best_conf = -1.0
    best_pred = class_names[0]
    best_top3: List[Tuple[str, float]] = []

    for _ in range(n_patches):
        x0 = random.randint(0, w - crop_size)
        y0 = random.randint(0, h - crop_size)
        patch = img.crop((x0, y0, x0 + crop_size, y0 + crop_size))

        x = val_tfm(patch).unsqueeze(0).to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

        conf, idx = torch.max(probs, dim=0)
        conf_val = float(conf)

        if conf_val > best_conf:
            best_conf = conf_val
            best_pred = class_names[int(idx)]

            k = min(topk, len(class_names))
            vals, inds = torch.topk(probs, k=k)
            best_top3 = [(class_names[int(i)], float(v)) for v, i in zip(vals, inds)]

    return best_pred, best_conf, best_top3
