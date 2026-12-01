"""Run deterministic, human-readable speech probes against an IVA Nano checkpoint."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Load the repository's generation module by absolute file path. This avoids
# runner-dependent import resolution when this script is launched from scripts/.
spec = importlib.util.spec_from_file_location("iva_generate", ROOT / "generate.py")
generation_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generation_module)
generate = generation_module.generate

import sentencepiece as spm
import torch

from iva_nano.model import IVANano
from iva_nano.hf_compat import audit_sentencepiece_tokenizer


PROMPTS = [
    "Привет! Представься и расскажи, что ты умеешь.",
    "Как тебя зовут?",
    "Как прошёл твой день?",
    "Почему небо голубое? Объясни простыми словами.",
    "Что такое компьютер?",
    "Назови три животных.",
    "Сколько будет два плюс два?",
    "Чем отличается лето от зимы?",
    "Придумай короткую загадку.",
    "Продолжи разговор: Мне сегодня грустно.",
    "Расскажи интересный факт о космосе.",
    "Поблагодари пользователя за разговор.",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", default="reports/speech-evaluation.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    saved = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = saved["model_config"]
    tokenizer_report = audit_sentencepiece_tokenizer(
        args.tokenizer, int(config["vocab_size"])
    )
    model = IVANano(config).to(device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)

    results = []
    for prompt in PROMPTS:
        formatted = f"### Пользователь:\\n{prompt}\\n### IVA:\\n"
        stats = {}
        answer = generate(
            model, tokenizer, formatted, device,
            max_new_tokens=args.max_new_tokens,
            temperature=0.8, top_k=40, top_p=0.9,
            repetition_penalty=1.12, stats=stats,
        )
        encoded_answer = tokenizer.encode(answer, out_type=int) if answer else []
        unknown_count = sum(token_id == tokenizer.unk_id() for token_id in encoded_answer)
        item = {
            "prompt": prompt,
            "answer": answer,
            "empty": not bool(answer.strip()),
            "unknown_token_count_after_roundtrip": unknown_count,
            "generated_tokens": stats.get("generated_tokens", 0),
            "stop_reason": stats.get("stop_reason"),
        }
        results.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    report = {
        "model_id": saved.get("model_id", "iva-nano"),
        "checkpoint_step": int(saved.get("step", 0)),
        "parameter_count": int(saved.get("parameter_count", 0)),
        "tokenizer": tokenizer_report,
        "prompt_count": len(results),
        "non_empty_answers": sum(not item["empty"] for item in results),
        "answers_with_unknown_tokens": sum(
            item["unknown_token_count_after_roundtrip"] > 0 for item in results
        ),
        "results": results,
        "note": "Human review is required; non-empty output is not proof of coherent language ability.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SPEECH_EVALUATION_SUMMARY " + json.dumps({
        key: report[key] for key in (
            "checkpoint_step", "parameter_count", "prompt_count",
            "non_empty_answers", "answers_with_unknown_tokens"
        )
    }), flush=True)


if __name__ == "__main__":
    main()
