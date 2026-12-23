"""The model: pairs of sentences in, verdicts out."""

import json
from dataclasses import dataclass

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from tenbin import files

# The model's own words for its three answers, and ours.
WORDING = {
    "entailment": "supports",
    "contradiction": "contradicts",
    "neutral": "neutral",
}

MAX_TOKENS = 512  # the longest pair the model can read; anything after is cut


@dataclass
class Verdict:
    answer: str    # "supports", "contradicts" or "neutral"
    scores: dict   # a score for each answer; they add up to 1


class Stance:
    """Load once (slow), then call judge as often as you like (fast)."""

    def __init__(self, model=None):
        model = model or files.download()

        self.tokenizer = Tokenizer.from_file(str(model.tokenizer))
        self.tokenizer.enable_truncation(MAX_TOKENS)

        # Read the order of the answers from the model: other models differ.
        config = json.loads(model.config.read_text(encoding="utf-8"))
        names = config["id2label"]
        self.answers = [WORDING[names[str(i)].lower()] for i in range(len(names))]
        self.tokenizer.enable_padding(
            pad_id=config.get("pad_token_id") or 0, pad_token="[PAD]"
        )

        self.network = onnxruntime.InferenceSession(
            str(model.network), providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.network.get_inputs()}

    def judge(self, pairs):
        """Judge (paper's sentence, your sentence) pairs, in that order."""
        if not pairs:
            return []

        # 1. Words to numbers. Each pair becomes one row; short rows are padded.
        rows = self.tokenizer.encode_batch([tuple(p) for p in pairs])
        numbers = {
            "input_ids": [r.ids for r in rows],
            "attention_mask": [r.attention_mask for r in rows],  # 0 marks padding
            "token_type_ids": [r.type_ids for r in rows],
        }
        feed = {k: np.array(v, dtype=np.int64) for k, v in numbers.items() if k in self.inputs}

        # 2. Run the network: three raw scores per pair.
        raw = self.network.run(None, feed)[0]

        # 3. Raw scores to scores that add up to 1, then pick the biggest.
        return [self._verdict(row) for row in softmax(raw)]

    def _verdict(self, row):
        scores = {a: float(s) for a, s in zip(self.answers, row)}
        return Verdict(max(scores, key=scores.get), scores)


def softmax(raw):
    raw = raw - raw.max(axis=1, keepdims=True)  # keeps exp() from overflowing
    e = np.exp(raw)
    return e / e.sum(axis=1, keepdims=True)
