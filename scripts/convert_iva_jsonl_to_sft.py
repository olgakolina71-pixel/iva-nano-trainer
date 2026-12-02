#!/usr/bin/env python3
"""Convert only manifest-listed IVA synthetic JSONL dialogues into SFT text."""
import argparse
import json
from pathlib import Path


def load_manifest_parts(input_dir):
    manifest_path = input_dir / "MANIFEST.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Required source manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read source manifest {manifest_path}: {exc}")

    parts = manifest.get("parts")
    if not isinstance(parts, list) or not parts:
        raise SystemExit("MANIFEST.json must contain a non-empty parts list")

    repo_root = Path.cwd().resolve()
    resolved = []
    seen = set()
    for item in parts:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise SystemExit("Each manifest part must contain a path")
        relative = Path(item["path"])
        path = (repo_root / relative).resolve()
        if not path.is_relative_to(input_dir.resolve()):
            raise SystemExit(f"Manifest part escapes input directory: {relative}")
        if path in seen:
            raise SystemExit(f"Duplicate manifest part: {relative}")
        if not path.is_file():
            raise SystemExit(f"Manifest-listed part is missing: {relative}")
        expected_records = item.get("records")
        if not isinstance(expected_records, int) or expected_records < 0:
            raise SystemExit(f"Invalid records count for {relative}")
        seen.add(path)
        resolved.append((path, expected_records))
    return resolved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/sft/batch02")
    parser.add_argument("--output", default="data/raw/approved/iva_synthetic_batch02.txt")
    parser.add_argument("--expected-dialogues", type=int, default=20000)
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {input_dir}")
    parts = load_manifest_parts(input_dir)
    manifest_total = sum(expected for _, expected in parts)
    if manifest_total != args.expected_dialogues:
        raise SystemExit(
            f"Manifest declares {manifest_total} dialogues; "
            f"--expected-dialogues is {args.expected_dialogues}"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    pairs = 0
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    try:
        with temporary_output.open("w", encoding="utf-8") as dst:
            for path, expected_records in parts:
                part_count = 0
                with path.open(encoding="utf-8") as src:
                    for line_no, line in enumerate(src, 1):
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}")
                        messages = record.get("messages")
                        if not isinstance(messages, list) or not messages:
                            raise SystemExit(f"{path}:{line_no}: missing messages")
                        count += 1
                        part_count += 1
                        pending_user = None
                        blocks = []
                        for message in messages:
                            role = message.get("role")
                            content = str(message.get("content", "")).strip()
                            if not content:
                                continue
                            if role == "user":
                                if pending_user is not None:
                                    raise SystemExit(f"{path}:{line_no}: user message without assistant reply")
                                pending_user = content
                            elif role == "tool":
                                if pending_user is not None:
                                    raise SystemExit(f"{path}:{line_no}: tool result before assistant tool call")
                                tool_name = str(message.get("name", "tool"))
                                pending_user = f"[Результат инструмента {tool_name}]\\n{content}"
                            elif role == "assistant":
                                if pending_user is None:
                                    raise SystemExit(f"{path}:{line_no}: assistant message without user/tool context")
                                blocks.append(f"### Пользователь:\\n{pending_user}\\n### IVA:\\n{content}")
                                pending_user = None
                            else:
                                raise SystemExit(f"{path}:{line_no}: unsupported role {role!r}")
                        if pending_user is not None:
                            raise SystemExit(f"{path}:{line_no}: final user/tool message has no assistant response")
                        if not blocks:
                            raise SystemExit(f"{path}:{line_no}: no usable user-assistant pairs")
                        pairs += len(blocks)
                        dst.write("\\n\\n".join(blocks) + "\\n\\n")
                if part_count != expected_records:
                    raise SystemExit(
                        f"{path}: manifest declares {expected_records} records, found {part_count}"
                    )

        if count != args.expected_dialogues:
            raise SystemExit(f"Expected {args.expected_dialogues} dialogues, converted {count}")
        if pairs < count:
            raise SystemExit("Unexpectedly low assistant-pair count")
        temporary_output.replace(output)
    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise

    print(json.dumps({
        "dialogues": count,
        "assistant_pairs": pairs,
        "manifest_parts": len(parts),
        "unlisted_parts_ignored": True,
        "output": str(output),
        "bytes": output.stat().st_size
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
