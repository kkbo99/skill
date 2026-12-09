"""Check the installed SAM entry points and CUDA build without accessing weights or GPUs."""
import inspect
import json
import platform

import torch
import torchvision
from sam3.model_builder import build_sam3_image_model, build_sam3_multiplex_video_predictor


def main():
    image = inspect.signature(build_sam3_image_model).parameters
    tracker = inspect.signature(build_sam3_multiplex_video_predictor).parameters
    if "checkpoint_path" not in image or not {"checkpoint_path", "use_fa3"} <= tracker.keys():
        raise RuntimeError("SAM builders do not expose the package's expected inference entry points")
    if torch.version.cuda is None:
        raise RuntimeError("expected a CUDA-enabled PyTorch build")
    print(json.dumps({"python": platform.python_version(), "torch": torch.__version__,
                      "torchvision": torchvision.__version__, "cuda_build": torch.version.cuda,
                      "image_builder": str(inspect.signature(build_sam3_image_model)),
                      "tracking_builder": str(inspect.signature(build_sam3_multiplex_video_predictor)),
                      "gpu_initialization": False, "weights_accessed": False}, indent=2))


if __name__ == "__main__":
    main()
