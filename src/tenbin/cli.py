"""The tenbin command."""

import argparse
import sys
import threading
import time

from tenbin import files
from tenbin.server import PORT, make_server
from tenbin.stance import Stance


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="tenbin",
        description="Does one sentence support, contradict, or say nothing about another?",
    )
    parser.add_argument("sentences", nargs="*", help="the paper's sentence, then yours; none to type them in")
    parser.add_argument("--serve", action="store_true", help="answer other programs on a local port")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--child", action="store_true", help="with --serve: stop when standard input closes")
    parser.add_argument("--model", metavar="DIR", help="folder with model.onnx, tokenizer.json and config.json")
    args = parser.parse_args(argv)
    if args.serve and args.sentences:
        parser.error("--serve takes no sentences")
    if len(args.sentences) not in (0, 2):
        parser.error("give two sentences, each in quotes, or none to type them in")

    stance = Stance(files.in_folder(args.model) if args.model else None)
    if args.serve:
        serve(stance, args.port, args.child)
    elif args.sentences:
        show(stance, *args.sentences)
    else:
        ask(stance)


def show(stance, paper, yours):
    start = time.perf_counter()
    verdict = stance.judge([(paper, yours)])[0]
    ms = (time.perf_counter() - start) * 1000
    detail = ", ".join(f"{a} {s:.2f}" for a, s in verdict.scores.items())
    print(f"{verdict.answer}   ({detail}; {ms:.0f} ms)")


def ask(stance):
    print("Type two sentences. Leave one blank to stop.")
    try:
        while (paper := input("\nPaper: ").strip()) and (yours := input("Yours: ").strip()):
            show(stance, paper, yours)
    except (EOFError, KeyboardInterrupt):
        print()


def serve(stance, port, child):
    with make_server(stance, port) as server:
        if child:
            threading.Thread(target=stop_with_parent, args=(server,), daemon=True).start()
        # A program that started tenbin waits for this line.
        print(f"tenbin: ready http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def stop_with_parent(server):
    sys.stdin.buffer.read()  # returns when the parent closes it or exits
    server.shutdown()
