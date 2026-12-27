from __future__ import annotations

import argparse
import json
import sys

from .errors import SwiftBloodError
from .model import Model


def _finetune_main(argv: list[str]) -> int:
    """swiftblood finetune model.sfw --dataset data.jsonl [controls]

    Asks for the owner key with a hidden prompt (or --key-file key.txt).
    Correct key unlocks finetuning this .sfw; wrong key blocks. The key
    is never echoed or logged. Keys are generated only closed-side.
    """
    ap = argparse.ArgumentParser(
        prog="swiftblood finetune",
        description="Finetune a signed .sfw model via owner key")
    ap.add_argument("model", help="path to .sfw file")
    ap.add_argument("--dataset", required=True, help=".jsonl or .txt dataset")
    ap.add_argument("--eval-dataset", help=".jsonl or .txt eval dataset")
    ap.add_argument("--key-file", help="key .txt path (else hidden prompt)")
    ap.add_argument("--expected-key-id", help="pin signer key_id")
    ap.add_argument("--output-dir", default="swiftblood-finetune")
    ap.add_argument("--method", default="lora", choices=["lora", "full"])
    ap.add_argument("--lr", type=float, default=1e-4, dest="learning_rate")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--optimizer", default="adamw",
                    choices=["adamw", "adam", "sgd", "adafactor"])
    ap.add_argument("--scheduler", default="cosine",
                    choices=["linear", "cosine", "constant",
                             "constant_with_warmup", "cosine_with_restarts",
                             "polynomial"])
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0,
                    help="gradient clipping (0 disables)")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--no-streaming", action="store_true",
                    help="load dataset into memory instead of streaming")
    ap.add_argument("--no-shuffle", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--eval-steps", type=int, default=0)
    ap.add_argument("--save-steps", type=int, default=0)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--resume-from", help="checkpoint dir to resume")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--lora-target-modules",
                    help="comma-separated modules (default all-linear)")
    ap.add_argument("--precision", default="bf16",
                    choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--device", help="cuda or cpu (default auto)")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    a = ap.parse_args(argv)
    from .training import FinetuneConfig

    config = FinetuneConfig(
        output_dir=a.output_dir, method=a.method,
        learning_rate=a.learning_rate, epochs=a.epochs,
        max_steps=a.max_steps, batch_size=a.batch_size,
        grad_accum_steps=a.grad_accum_steps, optimizer=a.optimizer,
        scheduler=a.scheduler, warmup_ratio=a.warmup_ratio,
        warmup_steps=a.warmup_steps, weight_decay=a.weight_decay,
        max_grad_norm=a.max_grad_norm, seq_len=a.seq_len,
        streaming=not a.no_streaming, shuffle=not a.no_shuffle,
        seed=a.seed, logging_steps=a.logging_steps,
        eval_steps=a.eval_steps, save_steps=a.save_steps,
        save_total_limit=a.save_total_limit, resume_from=a.resume_from,
        lora_r=a.lora_r, lora_alpha=a.lora_alpha,
        lora_dropout=a.lora_dropout,
        lora_target_modules=(a.lora_target_modules.split(",")
                             if a.lora_target_modules else "all-linear"),
        precision=a.precision, device=a.device,
        gradient_checkpointing=a.gradient_checkpointing,
    )
    model = Model(a.model, expected_key_id=a.expected_key_id,
                  require_signature=True)
    result = model.finetune(a.dataset, config,
                            eval_dataset=a.eval_dataset,
                            key_file=a.key_file, prompt_key=True)
    print(json.dumps({"output_dir": result.output_dir,
                      "steps": result.steps,
                      "final_loss": result.final_loss,
                      "eval_loss": result.eval_loss,
                      "checkpoints": result.checkpoints}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv and argv[0] == "finetune":
            return _finetune_main(argv[1:])
        ap = argparse.ArgumentParser(prog="swiftblood",
                                     description="Launch a .sfw model")
        ap.add_argument("model", help="path to .sfw file")
        ap.add_argument("prompt", nargs="*",
                        help="prompt (omit for interactive chat)")
        ap.add_argument("--inspect", action="store_true",
                        help="validate, show name/size/signature info")
        ap.add_argument("--max-tokens", type=int, default=256)
        ap.add_argument("--backend", default="auto",
                        choices=["auto", "hf", "hf-legacy", "native",
                                 "fast-native", "mock"])
        ap.add_argument("--expected-key-id",
                        help="pin launch-signature signer key_id")
        ap.add_argument("--require-signature", action="store_true",
                        help="reject unsigned model files")
        ap.add_argument("--check-action",
                        choices=["launch", "infer", "inspect", "finetune",
                                 "train", "export", "modify", "merge",
                                 "distill"],
                        help="check whether an action is allowed, then "
                             "exit; finetune-class actions need --proof")
        ap.add_argument("--proof", help="JSON file with owner key proof "
                        "{action, key_id, nonce_hex, challenge_sig_hex}")
        a = ap.parse_intermixed_args(argv)
        model = Model(a.model, backend=a.backend,
                      expected_key_id=a.expected_key_id,
                      require_signature=a.require_signature)
        if a.check_action:
            proof = None
            if a.proof:
                with open(a.proof) as f:
                    proof = json.load(f)
            print(json.dumps(model.authorize_action(a.check_action, proof),
                             indent=2))
            return 0
        if a.inspect:
            info = model.inspect()
            print(json.dumps({"name": info.name, "size_bytes": info.size_bytes,
                              "status": info.status, "signed": info.signed,
                              "key_id": info.key_id,
                              "owner_blob_present": info.owner_blob_present,
                              "owner_blob_purpose": info.owner_blob_purpose},
                             indent=2))
            return 0
        prompt = " ".join(a.prompt)
        if prompt:
            print(model.generate(prompt, max_tokens=a.max_tokens).text)
            return 0
        print("Swift Mini - /exit to quit")
        history: list[dict[str, str]] = []
        while True:
            try:
                line = input("you> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if line.strip() in ("/exit", "/quit"):
                return 0
            if line.strip():
                history.append({"role": "user", "content": line})
                reply = model.chat(history, max_tokens=a.max_tokens).text
                history.append({"role": "assistant", "content": reply})
                print("swift-mini>", reply)
    except SwiftBloodError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
