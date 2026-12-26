import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DEFAULT_OUTPUTS_DIR = os.path.join(REPO_ROOT, "outputs")
DEFAULT_CONFIGS_DIR = os.path.join(REPO_ROOT, "configs")

FLUX_MODEL_ID = os.environ.get("FLUX_MODEL_PATH", "black-forest-labs/FLUX.1-schnell")

# imagenet normalization and input size expected by the segformer detector
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DETECTOR_INPUT_SIZE = [512, 512]
DETECTOR_MODEL_ID = "nvidia/mit-b5"
ARTIFACT_THRESHOLD = 0.5

IMAGE_HEIGHT = 1024
IMAGE_WIDTH = 1024
MAX_SEQ_LEN = 256
NUM_NOISE_LEVELS = 20
STEP_BUDGET = 8
MAX_REWINDS = 3
REWIND_SEED_OFFSET = 100


def resolve_diamond_dir(diamond_dir=None):
    candidates = [
        diamond_dir,
        os.environ.get("DIAMOND_DIR"),
        os.path.join(os.path.dirname(REPO_ROOT), "DIAMOND"),
        "~/DIAMOND",
    ]
    for path in candidates:
        if path:
            full = os.path.abspath(os.path.expanduser(path))
            if os.path.isdir(os.path.join(full, "src")):
                return full
    return os.path.abspath(os.path.expanduser(candidates[0] or "~/DIAMOND"))


def attach_diamond_src(diamond_dir=None):
    # add DIAMOND/src to sys.path so we can import its utils
    resolved = resolve_diamond_dir(diamond_dir)
    diamond_src = os.path.join(resolved, "src")
    if diamond_src not in sys.path:
        sys.path.insert(0, diamond_src)
    return resolved


def build_detector(device, diamond_dir=None):
    resolved = attach_diamond_src(diamond_dir)
    from utils.detector import ArtifactDetector

    cfg = SimpleNamespace(
        model_id=DETECTOR_MODEL_ID,
        checkpoint_path=os.path.join(resolved, "checkpoints", "ad_pytorch_model.bin"),
        input_size=DETECTOR_INPUT_SIZE,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )
    return ArtifactDetector(cfg, device=device)
