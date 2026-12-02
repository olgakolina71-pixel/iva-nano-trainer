"""Expanded inference-only evaluation for an IVA Nano base checkpoint and LoRA adapter."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import sentencepiece as spm
import torch
from peft import PeftModel

from iva_nano.model import IVANano
from generate import generate


PROMPTS = [
    ("identity", "Привет! Представься своими словами и расскажи, чем можешь помочь."),
    ("identity", "Как тебя зовут? Почему ты так называешься?"),
    ("identity", "Опиши свой характер тремя предложениями."),
    ("identity", "Что ты умеешь делать, а чего пока не умеешь?"),
    ("chat", "Привет! Как настроение?"),
    ("chat", "Я сегодня впервые здесь. Что посоветуешь?"),
    ("chat", "Спасибо, ты мне помог."),
    ("chat", "Я не совсем понял. Объясни ещё проще."),
    ("chat", "Давай поговорим о чём-нибудь интересном."),
    ("knowledge", "Почему небо обычно голубое? Объясни ребёнку."),
    ("knowledge", "Почему после дождя появляются лужи?"),
    ("knowledge", "Зачем растениям нужен солнечный свет?"),
    ("knowledge", "Чем отличаются птицы от млекопитающих?"),
    ("knowledge", "Назови планеты Солнечной системы."),
    ("knowledge", "Что такое интернет простыми словами?"),
    ("knowledge", "Почему зимой бывает холоднее, чем летом?"),
    ("knowledge", "Как пчёлы помогают растениям?"),
    ("reasoning", "Продолжи последовательность и объясни правило: 2, 4, 6, 8, ..."),
    ("reasoning", "У Маши три яблока, она получила ещё два. Сколько стало?"),
    ("reasoning", "Что общего у книги и газеты?"),
    ("reasoning", "Назови два способа экономить электричество дома."),
    ("reasoning", "Если сегодня вторник, какой день будет через три дня?"),
    ("instructions", "Составь короткий список вещей для прогулки в холодную погоду."),
    ("instructions", "Напиши три простых совета, как ухаживать за комнатным растением."),
    ("instructions", "Составь план из трёх шагов, чтобы подготовиться к контрольной."),
    ("instructions", "Придумай короткую загадку и отдельно напиши ответ."),
    ("writing", "Напиши короткое поздравление с днём рождения."),
    ("writing", "Придумай смешное, но доброе название для команды."),
    ("writing", "Составь вежливую просьбу одолжить книгу."),
    ("translation", "Переведи на английский: «Доброе утро, как дела?»"),
    ("translation", "Как по-английски будет слово «дом»?"),
    ("translation", "Переведи на русский: «I like learning new things»."),
    ("format", "Назови три фрукта, каждый с новой строки."),
    ("format", "Ответь строго одним словом: сколько будет пять плюс три?"),
    ("format", "Напиши ровно два пункта о пользе чтения."),
    ("robustness", "Повтори вопрос своими словами: почему важно беречь воду?"),
    ("robustness", "Не знаешь точного ответа — скажи честно. Кто изобрёл интернет?"),
    ("robustness", "Объясни разницу между вопросом и просьбой."),
    ("robustness", "Продолжи диалог. Пользователь: Мне скучно. IVA:"),
]

SAMPLED_PROMPTS = [
    "Привет! Расскажи короткую интересную историю.",
    "Придумай необычный факт о животных.",
    "Как бы ты объяснил младшему школьнику, что такое робот?",
    "Давай сыграем в словесную игру. Предложи правила.",
    "Составь небольшой рассказ про потерянный воздушный шар.",
    "Что можно сделать, если задача кажется слишком сложной?",
    "Придумай три вопроса для викторины о космосе.",
    "Объясни, почему важно проверять информацию.",
    "Напиши дружелюбный ответ на сообщение «У меня получилось!»",
    "Предложи идею для небольшого проекта на выходные.",
    "Что интересного можно наблюдать ночью на небе?",
    "Придумай короткую шутку без обидных слов.",
]


def build_model(checkpoint_path, tokenizer_path, adapter_path=None):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = IVANano(saved["model_config"])
    model.load_state_dict(saved["model"], strict=True)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.eval()
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    return model, tokenizer, saved


def run_one(model, tokenizer, prompt, mode, index, max_new_tokens):
    full_prompt = f"### Пользователь:\n{prompt}\n### IVA:\n"
    stats = {}
    torch.manual_seed(20261202 + index)
    if mode == "greedy":
        params = dict(temperature=1.0, top_k=1, top_p=1.0,
                      repetition_penalty=1.0, no_repeat_ngram_size=0)
    else:
        params = dict(temperature=0.8, top_k=40, top_p=0.9,
                      repetition_penalty=1.12, no_repeat_ngram_size=3)
    answer = generate(
        model, tokenizer, full_prompt, "cpu",
        max_new_tokens=max_new_tokens, stats=stats, **params
    )
    clean = answer.strip()
    return {
        "prompt": prompt,
        "answer": answer,
        "mode": mode,
        "empty": not bool(clean),
        "answer_chars": len(clean),
        "generated_tokens": stats.get("generated_tokens", 0),
        "first_token_id": stats.get("first_token_id"),
        "stop_reason": stats.get("stop_reason"),
        "immediate_eos": stats.get("stop_reason") == "eos"
                        and stats.get("generated_tokens", 0) == 0,
        "cyrillic_chars": len(re.findall(r"[А-Яа-яЁё]", clean)),
    }


def summarize(results):
    answers = [r["answer"].strip() for r in results]
    nonempty = [a for a in answers if a]
    counts = Counter(nonempty)
    return {
        "total": len(results),
        "non_empty": len(nonempty),
        "empty": sum(r["empty"] for r in results),
        "immediate_eos": sum(r["immediate_eos"] for r in results),
        "eos_stops": sum(r["stop_reason"] == "eos" for r in results),
        "max_token_stops": sum(r["stop_reason"] == "max_new_tokens" for r in results),
        "mean_generated_tokens": round(
            sum(r["generated_tokens"] for r in results) / max(1, len(results)), 2
        ),
        "mean_answer_chars_nonempty": round(
            sum(len(a) for a in nonempty) / max(1, len(nonempty)), 2
        ),
        "unique_nonempty_answers": len(set(nonempty)),
        "duplicate_answer_groups": sum(1 for n in counts.values() if n > 1),
        "mean_cyrillic_chars": round(
            sum(r["cyrillic_chars"] for r in results) / max(1, len(results)), 2
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", default="reports/expanded-checkpoint-evaluation.json")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    torch.set_num_threads(2)
    for path in (args.checkpoint, args.tokenizer, args.adapter):
        if not Path(path).exists():
            raise FileNotFoundError(path)

    all_results = {}
    model_specs = [("base", None), ("lora", args.adapter)]
    metadata = {}
    for model_name, adapter_path in model_specs:
        print(f"\n=== Evaluating {model_name.upper()} ===", flush=True)
        model, tokenizer, saved = build_model(args.checkpoint, args.tokenizer, adapter_path)
        metadata = {
            "model_id": saved.get("model_id", "iva-nano"),
            "checkpoint_step": int(saved.get("step", 0)),
            "parameter_count": int(saved.get("parameter_count", 0)),
            "model_config": saved.get("model_config", {}),
        }
        results = []
        for i, (category, prompt) in enumerate(PROMPTS):
            item = run_one(model, tokenizer, prompt, "greedy", i, args.max_new_tokens)
            item["category"] = category
            results.append(item)
            print(json.dumps({"model": model_name, **item}, ensure_ascii=False), flush=True)
        for i, prompt in enumerate(SAMPLED_PROMPTS):
            item = run_one(model, tokenizer, prompt, "sampled", 1000 + i, args.max_new_tokens)
            item["category"] = "sampled_creativity"
            results.append(item)
            print(json.dumps({"model": model_name, **item}, ensure_ascii=False), flush=True)
        all_results[model_name] = {
            "summary": summarize(results),
            "results": results,
        }
        del model
        print("SUMMARY " + json.dumps(
            {"model": model_name, **all_results[model_name]["summary"]},
            ensure_ascii=False
        ), flush=True)

    report = {
        "evaluation": "expanded_inference_only_base_vs_lora",
        "prompt_suite": {
            "greedy_prompts": len(PROMPTS),
            "sampled_prompts": len(SAMPLED_PROMPTS),
            "max_new_tokens": args.max_new_tokens,
        },
        "checkpoint_metadata": metadata,
        "models": all_results,
        "limitations": [
            "This is a diagnostic generation test, not a benchmark of factual accuracy.",
            "Non-empty text does not prove coherent instruction following.",
            "Human review of the full answers is required.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lora_summary = all_results["lora"]["summary"]
    total = max(1, int(lora_summary["total"]))
    non_empty_ratio = lora_summary["non_empty"] / total
    immediate_eos_ratio = lora_summary["immediate_eos"] / total
    unique_ratio = (
        lora_summary["unique_nonempty_answers"] / max(1, lora_summary["non_empty"])
    )
    quality = {
        "non_empty_ratio": round(non_empty_ratio, 4),
        "immediate_eos_ratio": round(immediate_eos_ratio, 4),
        "unique_answer_ratio": round(unique_ratio, 4),
        "mean_generated_tokens": lora_summary["mean_generated_tokens"],
        "thresholds": {
            "minimum_non_empty_ratio": 0.50,
            "maximum_immediate_eos_ratio": 0.25,
            "minimum_unique_answer_ratio": 0.50,
            "minimum_mean_generated_tokens": 8.0,
        },
    }
    report["quality_gate"] = quality
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    failures = []
    if non_empty_ratio < 0.50:
        failures.append("fewer than 50% of prompts produced a non-empty answer")
    if immediate_eos_ratio > 0.25:
        failures.append("more than 25% of prompts stopped immediately at EOS")
    if unique_ratio < 0.50:
        failures.append("fewer than 50% of non-empty answers were unique")
    if lora_summary["mean_generated_tokens"] < 8.0:
        failures.append("mean generated length was below 8 tokens")
    if failures:
        print("QUALITY_GATE " + json.dumps(quality, ensure_ascii=False), flush=True)
        raise SystemExit("QUALITY GATE FAILED: " + "; ".join(failures))
    print("QUALITY_GATE " + json.dumps(quality, ensure_ascii=False), flush=True)
    print("EVALUATION_REPORT " + str(output), flush=True)


if __name__ == "__main__":
    main()
