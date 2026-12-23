"""A toy model, so the tests need no download.

It counts words: "yes" means entailment, "no" means contradiction, and with
neither it says neutral. It reads the same inputs as the real one.
"""

import json

import onnx
import pytest
from onnx import TensorProto, helper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from tenbin import Stance, files

VOCAB = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "yes": 4, "no": 5}


@pytest.fixture(scope="session")
def model_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")

    tok = Tokenizer(WordLevel(VOCAB, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tok.save(str(folder / "tokenizer.json"))

    # Score = five times how often its word appears; neutral always scores 1.
    ints, floats = TensorProto.INT64, TensorProto.FLOAT
    nodes = []
    for name in ("no", "yes"):
        nodes += [
            helper.make_node("Equal", ["input_ids", name], [name + "_is"]),
            helper.make_node("Cast", [name + "_is"], [name + "_f"], to=floats),
            helper.make_node("ReduceSum", [name + "_f", "axis"], [name + "_n"], keepdims=1),
            helper.make_node("Mul", [name + "_n", "five"], [name + "_s"]),
        ]
    nodes += [
        helper.make_node("Cast", ["attention_mask"], ["mask_f"], to=floats),
        helper.make_node("ReduceMax", ["mask_f", "axis"], ["neutral_s"], keepdims=1),
        helper.make_node("Concat", ["no_s", "yes_s", "neutral_s"], ["logits"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "toy",
        [helper.make_tensor_value_info(n, ints, ["batch", "length"]) for n in ("input_ids", "attention_mask")],
        [helper.make_tensor_value_info("logits", floats, ["batch", 3])],
        [
            helper.make_tensor("no", ints, [], [VOCAB["no"]]),
            helper.make_tensor("yes", ints, [], [VOCAB["yes"]]),
            helper.make_tensor("axis", ints, [1], [1]),
            helper.make_tensor("five", floats, [], [5.0]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, folder / "model.onnx")

    labels = {"0": "contradiction", "1": "entailment", "2": "neutral"}
    (folder / "config.json").write_text(json.dumps({"id2label": labels, "pad_token_id": 0}))
    return folder


@pytest.fixture(scope="session")
def stance(model_folder):
    return Stance(files.in_folder(model_folder))
