"""Where the model's files come from: a download the first time, then the cache."""

import platform
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "cross-encoder/nli-deberta-v3-xsmall"
# A fixed version of that repo, so everyone gets the same files and answers.
REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"


@dataclass
class ModelFiles:
    network: Path    # the weights and the sums to do with them (ONNX)
    tokenizer: Path  # how to turn words into numbers
    config: Path     # among other things, which score is which answer


def network_name(machine):
    """The small (8-bit) version of the network that suits this processor."""
    if machine.lower() in ("arm64", "aarch64"):
        return "onnx/model_qint8_arm64.onnx"
    return "onnx/model_quint8_avx2.onnx"


def download():
    """Fetch the files, or find them in the cache (~/.cache/huggingface)."""
    def get(name):
        return Path(hf_hub_download(REPO, name, revision=REVISION))

    return ModelFiles(
        network=get(network_name(platform.machine())),
        tokenizer=get("tokenizer.json"),
        config=get("config.json"),
    )


def in_folder(folder):
    """Use model.onnx, tokenizer.json and config.json from a folder instead."""
    folder = Path(folder)
    return ModelFiles(folder / "model.onnx", folder / "tokenizer.json", folder / "config.json")
