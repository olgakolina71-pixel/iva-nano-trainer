#!/usr/bin/env python3
"""Build a Russian, community-reviewed OpenAssistant SFT corpus for IVA Nano."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from datasets import load_dataset

SOURCES = [
    ("OpenAssistant/oasst2", "Apache-2.0", "OpenAssistant OASST2"),
    ("OpenAssistant/oasst1", "Apache-2.0", "OpenAssistant OASST1"),
]
BAD_LABELS = {
    "spam", "lang_mismatch", "pii", "not_appropriate",
    "hate_speech", "sexual_content",
}
DETOX_LIMITS = {
    "toxicity": 0.10,
    "severe_toxicity": 0.03,
    "obscene": 0.10,
    "identity_attack": 0.05,
    "insult": 0.10,
    "threat": 0.03,
    "sexual_explicit": 0.03,
}


def labels_as_map(value):
    if isinstance(value, dict):
        names = value.get("name", []) or []
        values = value.get("value", []) or []
        return {str(k): float(v) for k, v in zip(names, values)}
    if isinstance(value, list):
        result = {}
        for item in value:
            if isinstance(item, dict) and "name" in item and "value" in item:
                result[str(item["name"])] = float(item["value"])
        return result
    return {}


def accepted(row):
    if row.get("lang") != "ru":
        return False
    if row.get("role") not in {"prompter", "assistant"}:
        return False
    if row.get("review_result") is not True or row.get("deleted") is not False:
        return False
    if row.get("tree_state") != "ready_for_export":
        return False
    if row.get("synthetic") is True:
        return False
    if int(row.get("review_count") or 0) < 3:
        return False
    text = str(row.get("text") or "").strip()
    if not text or len(text) > 8000:
        return False
    labels = labels_as_map(row.get("labels"))
    if any(labels.get(name, 0.0) > 0.0 for name in BAD_LABELS):
        return False
    detox = row.get("detoxify") or {}
    if isinstance(detox, dict):
        for name, limit in DETOX_LIMITS.items():
            value = detox.get(name)
            if value is not None and float(value) >= limit:
                return False
    return True


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def build_examples(dataset_id, split):
    ds = load_dataset(dataset_id, split=split)
    rows = {}
    for raw in ds:
        row = dict(raw)
        if accepted(row):
            mid = row.get("message_id")
            if mid:
                rows[mid] = row

    children = {}
    for row in rows.values():
        children.setdefault(row.get("parent_id"), []).append(row)

    examples = []
    for row in rows.values():
        if row.get("role") != "assistant":
            continue
        rank = row.get("rank")
        if rank is not None and int(rank) != 0:
            continue

        chain = []
        current = row
        seen = set()
        valid = True
        while current is not None:
            mid = current.get("message_id")
            if not mid or mid in seen:
                valid = False
                break
            seen.add(mid)
            chain.append(current)
            parent_id = current.get("parent_id")
            if parent_id is None:
                break
            current = rows.get(parent_id)
            if current is None:
                valid = False
                break
        if not valid:
            continue
        chain.reverse()
        if not chain or chain[0].get("role") != "prompter":
            continue
        roles = [item.get("role") for item in chain]
        if roles[-1] != "assistant":
            continue
        if any(roles[i] == roles[i - 1] for i in range(1, len(roles))):
            continue

        target = str(chain[-1].get("text") or "").strip()
        prompt_turns = chain[:-1]
        if not prompt_turns or prompt_turns[-1].get("role") != "prompter":
            continue
        # Keep recent context while retaining multi-turn conversational behavior.
        prompt_turns = prompt_turns[-8:]
        history = []
        for turn in prompt_turns:
            who = "Пользователь" if turn.get("role") == "prompter" else "IVA"
            history.append(f"{who}: {str(turn.get('text') or '').strip()}")
        prompt = "История диалога:\n" + "\n".join(history)
        prompt += "\n\nОтветь на последнее сообщение пользователя."
        if len(prompt) > 10000 or len(target) > 8000:
            continue
        examples.append((prompt, target, str(row.get("message_id"))))
    return examples, len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/approved/iva_oasst_ru.txt")
    parser.add_argument("--manifest", default="data/iva_oasst_manifest.json")
    parser.add_argument("--report", default="reports/oasst-russian-build.json")
    args = parser.parse_args()

    output = Path(args.output)
    manifest_path = Path(args.manifest)
    report_path = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    kept = []
    stats = {}
    for dataset_id, license_name, attribution in SOURCES:
        examples, accepted_rows = build_examples(dataset_id, "train")
        added = 0
        for prompt, answer, message_id in examples:
            key = hashlib.sha256((normalize(prompt) + "\0" + normalize(answer)).encode("utf-8")).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            kept.append((prompt, answer))
            added += 1
        stats[dataset_id] = {
            "accepted_rows": accepted_rows,
            "ranked_conversation_examples": len(examples),
            "unique_examples_added": added,
            "license": license_name,
        }

    if len(kept) < 1000:
        raise SystemExit(f"Refusing to create a tiny/empty SFT corpus: {len(kept)} examples")

    with output.open("w", encoding="utf-8") as f:
        for prompt, answer in kept:
            f.write(f"### Пользователь:\n{prompt}\n### IVA:\n{answer}\n\n")

    manifest = {
        "schema_version": 1,
        "generated_by": "scripts/build_oasst_russian_sft.py",
        "training_enabled": True,
        "datasets": [{
            "id": "openassistant_oasst1_oasst2_ru_community_reviewed",
            "path": str(output),
            "license": "Apache-2.0 (OASST1 and OASST2)",
            "attribution": "OpenAssistant community; datasets OpenAssistant/oasst2 and OpenAssistant/oasst1",
            "source_url": "https://huggingface.co/datasets/OpenAssistant/oasst2 ; https://huggingface.co/datasets/OpenAssistant/oasst1",
            "use": "training",
            "rights_status": "reviewed_approved",
            "review_status": "community_reviewed_filtered; not a guarantee of factual correctness",
        }]
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "sources": stats,
        "unique_conversation_turn_examples": len(kept),
        "output_bytes": output.stat().st_size,
        "filters": {
            "language": "ru",
            "splits": ["train"],
            "review_result": True,
            "deleted": False,
            "tree_state": "ready_for_export",
            "minimum_review_count": 3,
            "assistant_branch": "rank 0 (or unranked)",
            "excluded_labels": sorted(BAD_LABELS),
            "detoxify_thresholds": DETOX_LIMITS,
            "synthetic": False,
            "deduplication": "normalized prompt+answer SHA-256 across OASST2 then OASST1",
        },
        "validation_policy": "HF validation splits are not used for training; train blocks are internally split by existing trainer.",
        "caveat": "Community review and automated filters reduce noise but do not guarantee factual correctness.",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
