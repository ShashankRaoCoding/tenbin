# tenbin 天秤

Give it two sentences, one from a paper and one you wrote. It says whether the paper **supports** yours, **contradicts** it, or is **neutral**, with a score for each.

It is an optional companion to [kenrei](https://github.com/ShashankRaoCoding/kenrei), and runs on your own machine.

## Install

From this folder (Python 3.11 or later):

```sh
pip install .
```

There is no PyTorch: the libraries are about 50 MB to download. The first run also fetches the model, about 96 MB, into `~/.cache/huggingface`. After that it uses the saved copy.

## Use

```sh
tenbin "sentence from the paper" "sentence you wrote"
tenbin             # type pairs in; loads the model once
tenbin --serve     # answer other programs on http://127.0.0.1:8651
```

**The paper's sentence goes first.** The question is "if the paper's sentence is true, is yours true as well?", and that changes if you swap them.

From Python:

```python
from tenbin import Stance

stance = Stance()                                  # slow: do this once
[verdict] = stance.judge([("paper's sentence", "your sentence")])
print(verdict.answer, verdict.scores)
```

## From another program

```
GET  /api/info   {"name": "tenbin", "version": "0.1.0", "protocol": 1}

POST /api/judge  {"pairs": [["paper's sentence", "your sentence"]]}
                 {"verdicts": [{"answer": "supports", "scores": {"contradicts": 0.02, "supports": 0.95, "neutral": 0.03}}]}
```

Send up to 64 pairs at once, as `application/json`. Mistakes come back as `{"error": "..."}` with a 4xx status.

A program that starts tenbin itself should run `tenbin --serve --child`, wait for the line `tenbin: ready http://127.0.0.1:8651/`, and close tenbin's standard input to stop it. kenrei starts kenryu the same way.

## How it works

1. `files.py` downloads the model, or finds it in the cache.
2. `stance.py` turns each pair into numbers (the tokenizer), runs the network with ONNX Runtime, and turns its three raw scores into ones that add up to 1.
3. `cli.py` and `server.py` are two ways to call it.

The model is [cross-encoder/nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) (Apache 2.0), in its 8-bit form. It learned from everyday English, not papers, so **check it on real pairs before trusting it**. To try another model, put its `model.onnx`, `tokenizer.json` and `config.json` in a folder and use `--model DIR`.

## Test

```sh
pip install -e ".[dev]"
pytest
```

The tests use a toy model, so they need no download.

## Licence

[Apache 2.0](LICENSE). The model is a separate download with its own licence, also Apache 2.0; it is built on Microsoft's [DeBERTa](https://huggingface.co/microsoft/deberta-v3-xsmall), which is MIT.

## Licence

[Apache 2.0](LICENSE), the same as kenrei. The model is downloaded separately and has its own licence, also Apache 2.0.
