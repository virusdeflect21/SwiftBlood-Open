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
    ap.add_argument("--key-file", help="owner or demo key .txt path "
                    "(else hidden prompt); demo keys only unlock their "
                    "signed permission list")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate config+dataset+key permissions, "
                    "print plan, do not train")
    ap.add_argument("--expected-key-id", help="pin signer key_id")
    ap.add_argument("--output-dir", default="swiftblood-finetune")
    ap.add_argument("--method", default="lora",
                    choices=["sft", "full", "continued-pretrain",
                             "instruction", "curriculum", "lora", "adapter",
                             "prefix-tuning", "prompt-tuning", "ia3",
                             "dora", "vera", "moe-expert", "dpo", "orpo",
                             "kto", "ipo", "ppo", "grpo", "rlhf", "rlaif",
                             "distillation", "neftune", "qlora"],
                    help="qlora/sub-Q8 rejected per Q8 floor")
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
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--teacher-model")
    ap.add_argument("--reward-model")
    ap.add_argument("--neftune-alpha", type=float, default=0.0)
    ap.add_argument("--packing", action="store_true")
    ap.add_argument("--mask-prompt", action="store_true")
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
        beta=a.beta, teacher_model=a.teacher_model,
        reward_model=a.reward_model, neftune_alpha=a.neftune_alpha,
        packing=a.packing, mask_prompt=a.mask_prompt,
    )
    model = Model(a.model, expected_key_id=a.expected_key_id,
                  require_signature=True)
    result = model.finetune(a.dataset, config,
                            eval_dataset=a.eval_dataset,
                            key_file=a.key_file, prompt_key=True,
                            dry_run=a.dry_run)
    if a.dry_run:
        print(json.dumps(result, indent=2, default=str))
        return 0
    print(json.dumps({"output_dir": result.output_dir,
                      "steps": result.steps,
                      "final_loss": result.final_loss,
                      "eval_loss": result.eval_loss,
                      "checkpoints": result.checkpoints}, indent=2))
    return 0


def _quantize_main(argv: list[str]) -> int:
    """swiftblood quantize in.sfw out.sfw --bits 8 (non-gated).

    Default Q8; Q4/Q5/Q6 by user choice with intelligence-loss
    warning. Same key_id/public key/owner blob/permissions carried;
    finetune remains gated by the same key. --size-options reports
    size/intelligence tradeoffs without modifying anything.
    """
    ap = argparse.ArgumentParser(prog="swiftblood quantize")
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--bits", type=int, default=8,
                    choices=[4, 5, 6, 8, 16])
    ap.add_argument("--key-file", help="optional owner key to re-sign "
                    "quantized manifest under same key_id")
    ap.add_argument("--size-options", action="store_true")
    ap.add_argument("--compress", choices=["zstd", "lzma", "gzip"],
                    help="lossless container compression instead")
    a = ap.parse_args(argv)
    from .quantize import compress_container, quantize_file, quantize_sfw, size_options
    if a.size_options:
        print(json.dumps(size_options(a.input), indent=2))
        return 0
    if not a.output:
        ap.error("output required unless --size-options")
    if a.compress:
        result = compress_container(a.input, a.output, a.compress)
    elif a.input.endswith(".sfw"):
        result = quantize_sfw(a.input, a.output, bits=a.bits,
                              key_file=a.key_file)
    else:
        result = quantize_file(a.input, a.output, bits=a.bits)
    if result.get("warning"):
        print(f"warning: {result['warning']}", file=sys.stderr)
    print(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv == ["--gpu-info"]:
            from .gpu import gpu_info
            print(json.dumps(gpu_info(), indent=2))
            return 0
        if argv and argv[0] == "finetune":
            return _finetune_main(argv[1:])
        if argv and argv[0] == "quantize":
            return _quantize_main(argv[1:])
        ap = argparse.ArgumentParser(prog="swiftblood",
                                     description="Launch a .sfw model")
        ap.add_argument("model", help="path to .sfw file")
        ap.add_argument("prompt", nargs="*",
                        help="prompt (omit for interactive chat)")
        ap.add_argument("--demo-keys", action="store_true",
                        help="list demo-key grants + permission lists "
                        "in the signed manifest, then exit")
        ap.add_argument("--inspect", action="store_true",
                        help="validate, show name/size/signature info")
        ap.add_argument("--max-tokens", type=int, default=256)
        ap.add_argument("--device", default="auto",
                        help="auto, cpu, cuda, or cuda:N")
        ap.add_argument("--static-cache", action="store_true",
                        help="HF static KV cache (warm up same shape)")
        ap.add_argument("--int8", action="store_true",
                        help="torchao int8 weight-only (CUDA, hf backend)")
        ap.add_argument("--allow-cpu-fallback", action="store_true",
                        help="explicitly allow CPU if CUDA unavailable")
        ap.add_argument("--gpu-info", action="store_true",
                        help="show CUDA devices/VRAM and exit")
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
                                 "distill", "extract", "abliterate"],
                        help="check whether an action is allowed, then "
                             "exit; finetune-class actions need --proof")
        ap.add_argument("--proof", help="JSON file with owner key proof "
                        "{action, key_id, nonce_hex, challenge_sig_hex}")
        a = ap.parse_intermixed_args(argv)
        model = Model(a.model, backend=a.backend, device=a.device,
                      static_cache=a.static_cache, int8=a.int8,
                      allow_cpu_fallback=a.allow_cpu_fallback,
                      expected_key_id=a.expected_key_id,
                      require_signature=a.require_signature)
        if a.gpu_info:
            print(json.dumps(model.gpu_info(), indent=2))
            return 0
        if a.check_action:
            proof = None
            if a.proof:
                with open(a.proof) as f:
                    proof = json.load(f)
            print(json.dumps(model.authorize_action(a.check_action, proof),
                             indent=2))
            return 0
        if a.demo_keys:
            print(json.dumps(model.demo_keys(), indent=2))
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
