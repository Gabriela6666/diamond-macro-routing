import os
import re

import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

from diamond_env import (
    ARTIFACT_THRESHOLD,
    DETECTOR_INPUT_SIZE,
    DETECTOR_MODEL_ID,
    IMAGENET_MEAN,
    IMAGENET_STD,
    resolve_diamond_dir,
)

MAX_PIXEL_VAL = 255.0
CLIP_MODEL_NAME = "ViT-L-14"
CLIP_PRETRAINED = "laion2b_s32b_b82k"
CLIP_SCORE_SCALE = 100.0
IMAGE_REWARD_ID = "ImageReward-v1.0"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _remap_segformer_key(key):
    # transformers 5.x renamed segformer layers compared to older checkpoints
    key = key.replace("decode_head.linear_c.", "decode_head.linear_projections.")
    key = re.sub(r"^segformer\.encoder\.patch_embeddings\.(\d+)\.", r"segformer.stages.\1.patch_embeddings.", key)
    key = re.sub(r"^segformer\.encoder\.layer_norm\.(\d+)\.", r"segformer.stages.\1.layer_norm.", key)
    key = re.sub(r"^segformer\.encoder\.block\.(\d+)\.(\d+)\.", r"segformer.stages.\1.blocks.\2.", key)
    replacements = [
        (".attention.self.query.", ".attention.q_proj."),
        (".attention.self.key.", ".attention.k_proj."),
        (".attention.self.value.", ".attention.v_proj."),
        (".attention.output.dense.", ".attention.o_proj."),
        (".attention.self.sr.", ".attention.sequence_reduction.sequence_reduction."),
        (".attention.self.layer_norm.", ".attention.sequence_reduction.layer_norm."),
        (".layer_norm_1.", ".layernorm_before."),
        (".layer_norm_2.", ".layernorm_after."),
        (".mlp.dense1.", ".mlp.fc1."),
        (".mlp.dense2.", ".mlp.fc2."),
    ]
    for old, new in replacements:
        key = key.replace(old, new)
    return key


def load_detector(device, diamond_dir=None):
    ckpt_path = os.path.join(resolve_diamond_dir(diamond_dir), "checkpoints", "ad_pytorch_model.bin")
    model = SegformerForSemanticSegmentation.from_pretrained(DETECTOR_MODEL_ID)
    model.decode_head.classifier = nn.Conv2d(model.decode_head.classifier.in_channels, out_channels=1, kernel_size=1)

    state = torch.load(ckpt_path, map_location=device)
    if (
        "segformer.stages.0.patch_embeddings.proj.weight" in model.state_dict()
        and "segformer.encoder.patch_embeddings.0.proj.weight" in state
    ):
        state = {_remap_segformer_key(k): v for k, v in state.items()}

    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def predict_mask(detector, img, device):
    # shape (1, 3, 1, 1) to broadcast across (batch, channels, height, width)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    # prepare image for segformer: channels-first and scaled to [0, 1]
    image_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float()
    batch_tensor = image_tensor.unsqueeze(dim=0).to(device) / MAX_PIXEL_VAL
    resized = F.interpolate(batch_tensor, size=tuple(DETECTOR_INPUT_SIZE), mode="bilinear", align_corners=False)
    normalized = (resized - mean) / std
    probs = torch.sigmoid(detector(normalized).logits)
    return probs[0, 0].cpu().numpy()


def compute_detector_and_mae(detector, base_imgs, route_imgs, device):
    base_flags, base_apr = [], []
    route_flags, route_apr = [], []
    mae_all, mae_a, mae_na = [], [], []

    for base_img, route_img in zip(base_imgs, route_imgs):
        base_mask = (predict_mask(detector, base_img, device) >= ARTIFACT_THRESHOLD).astype(np.float32)
        route_mask = (predict_mask(detector, route_img, device) >= ARTIFACT_THRESHOLD).astype(np.float32)

        base_flags.append(float(base_mask.max() > 0))
        base_apr.append(float(base_mask.mean() * 100.0))
        route_flags.append(float(route_mask.max() > 0))
        route_apr.append(float(route_mask.mean() * 100.0))

        base_np = np.array(base_img, dtype=np.float32)
        route_np = np.array(route_img, dtype=np.float32)
        diff = np.abs(route_np - base_np)
        mae_all.append(float(diff.mean()))

        # upsample baseline artifact mask to image resolution for mae(a) / mae(na)
        mask_tensor = torch.from_numpy(base_mask).unsqueeze(dim=0).unsqueeze(dim=0)
        upsampled = F.interpolate(mask_tensor, size=base_np.shape[:2], mode="nearest")
        mask = upsampled[0, 0].numpy()[..., None]

        num_channels = diff.shape[2]
        artifact_pixels = max(mask.sum() * num_channels, 1.0)
        clean_pixels = max((1.0 - mask).sum() * num_channels, 1.0)
        mae_a.append(float((diff * mask).sum() / artifact_pixels))
        mae_na.append(float((diff * (1.0 - mask)).sum() / clean_pixels))

    return {
        "base_maf": float(np.mean(base_flags) * 100.0),
        "base_apr": float(np.mean(base_apr)),
        "route_maf": float(np.mean(route_flags) * 100.0),
        "route_apr": float(np.mean(route_apr)),
        "mae": float(np.mean(mae_all)),
        "mae_a": float(np.mean(mae_a)),
        "mae_na": float(np.mean(mae_na)),
    }


@torch.no_grad()
def compute_clip_t(imgs, prompts, device):
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, device=device
    )
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    model.eval()

    scores = []
    for img, prompt in zip(imgs, prompts):
        image_tensor = preprocess(img).unsqueeze(dim=0).to(device)
        text_tokens = tokenizer([prompt]).to(device)
        image_features = model.encode_image(image_tensor)
        text_features = model.encode_text(text_tokens)
        # cosine similarity scaled to 0-100
        sim = F.cosine_similarity(image_features, text_features).item()
        scores.append(float(sim * CLIP_SCORE_SCALE))
    return float(np.mean(scores))


@torch.no_grad()
def compute_image_reward(imgs, prompts, device):
    try:
        import ImageReward as RM
    except ImportError:
        return None

    model = RM.load(IMAGE_REWARD_ID, device=device)
    scores = [model.score(p, img) for img, p in zip(imgs, prompts)]
    return float(np.mean(scores))


def fmt_optional(val):
    return "-" if val is None else f"{val:.3f}"


def mean_std(vals):
    clean = [v for v in vals if v is not None]
    if not clean:
        return "-"
    ddof = 1 if len(clean) > 1 else 0
    return f"{np.mean(clean):.3f} +- {np.std(clean, ddof=ddof):.3f}"
