#!/usr/bin/env python3
"""Build a Russian, community-reviewed OpenAssistant SFT corpus for IVA Nano."""
import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

SOURCES = ("OpenAssistant/oasst2", "OpenAssistant/oasst1")
BAD_LABELS = ("spam", "lang_mismatch", "pii", "not_appropriate",
              "hate_speech", "sexual_content")


def labels_as_map(value):
    if isinstance(value, list):
        return {str(x.get("name")): float(x.get("value", 0) or 0)
                for x in value if isinstance(x, dict)}
    if isinstance(value, dict):
        names, values = value.get("name", []), value.get("value", [])
        if isinstance(names, list) and isinstance(values, list):
            return {str(k): float(v or 0) for k, v in zip(names, values)}
    return {}


def clean_text(value):
    text = unicodedata.normalize("NFC", str(value or "")).strip()
    text = text.replace("\x00", "")
    return text


def acceptable(row, assistant=False):
    if row.get("lang") != "ru" or row.get("review_result") is not True:
        return False
    if row.get("deleted") is not False or row.get("synthetic") is True:
        return False
    if row.get("tree_state") != "ready_for_export":
        return False
    if int(row.get("review_count") or 0) < 3:
        return False
    text = clean_text(row.get("text"))
    if len(text) < 2 or len(text) > 8000:
        return False
    labels = labels_as_map(row.get("labels"))
    if any(labels.get(name, 0.0) > 0.20 for name in BAD_LABELS):
        return False
    role = row.get("role")
    if role not in ("prompter", "assistant"):
        return False
    if assistant and (role != "assistant" or row.get("rank") != 0):
        return False
    return True


def build_conversations(rows):
    by_id = {}
    children = defaultdict(list)
    for row in rows:
        if not acceptable(row):
            continue
        mid = row.get("message_id")
        if not mid:
            continue
        item = dict(row)
        item["text"] = clean_text(row.get("text"))
        by_id[mid] = item
        parent = row.get("parent_id")
        if parent:
            children[parent].append(mid)

    samples = []
    for mid, leaf in by_id.items():
        if leaf.get("role") != "assistant" or leaf.get("rank") != 0:
            continue
        if any(child in by_id for child in children.get(mid, [])):
            continue
        chain = []
        current = leaf
        seen = set()
        valid = True
        while current:
            cid = current.get("message_id")
            if cid in seen:
                valid = False
                break
            seen.add(cid)
            chain.append(current)
            parent_id = current.get("parent_id")
            if not parent_id:
                break
            current = by_id.get(parent_id)
            if current is None:
                valid = False
                break
        if not valid:
            continue
        chain.reverse()
        if not chain or chain[0].get("role") != "prompter":
            continue
        if any(a.get("role") == b.get("role") for a, b in zip(chain, chain[1:])):
            continue
        if chain[-1].get("role") != "assistant":
            continue
        blocks = []
        for user_msg, assistant_msg in zip(chain[0::2], chain[1::2]):
            if user_msg.get("role") != "prompter" or assistant_msg.get("role") != "assistant":
                valid = False
                break
            blocks.append(
                "### Пользователь:\n" + user_msg["text"] +
                "\n### IVA:\n" + assistant_msg["text"]
            )
        if valid and blocks:
            samples.append("\n\n".join(blocks) + "\n\n")

    unique = {}
    for sample in samples:
        key = re.sub(r"\s+", " ", sample).strip().casefold()
        unique.setdefault(key, sample)
    return list(unique.values()), {
        "accepted_messages": len(by_id),
        "assistant_rank0_leaves": len(samples),
        "unique_conversations": len(unique),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/approved/openassistant_ru_train.txt")
    parser.add_argument("--report", default="reports/openassistant_import_report.json")
    args = parser.parse_args()
    output = Path(args.output)
    report_path = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    all_samples = []
    stats = {}
    for source in SOURCES:
        ds = load_dataset(source, split="train")
        rows = [dict(row) for row in ds]
        samples, source_stats = build_conversations(rows)
        stats[source] = {
            "split": "train",
            "source_rows": len(rows),
            **source_stats,
        }
        all_samples.extend(samples)

    unique = {}
    for sample in all_samples:
        key = re.sub(r"\s+", " ", sample).strip().casefold()
        unique.setdefault(key, sample)
    samples = list(unique.values())
    if not samples:
        raise SystemExit("No Russian reviewed conversations survived the filters.")
    output.write_text("".join(samples), encoding="utf-8")

    report = {
        "sources": list(SOURCES),
        "license": "Apache-2.0 (per dataset cards)",
        "filters": {
            "lang": "ru",
            "review_result": True,
            "deleted": False,
            "synthetic": False,
            "tree_state": "ready_for_export",
            "review_count_min": 3,
            "assistant_rank": 0,
            "excluded_label_fraction_gt": {
                name: 0.20 for name in BAD_LABELS
            },
            "conversation": "complete accepted parent chain, alternating prompter/assistant, leaf assistant response",
            "split": "train only; source validation splits are never imported for training",
        },
        "per_source": stats,
        "combined_unique_conversations": len(samples),
        "output_bytes": output.stat().st_size,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
