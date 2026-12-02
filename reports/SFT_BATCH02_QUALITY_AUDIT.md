# IVA Nano SFT batch02 — quality audit

**Scope:** current `data/sft/batch02/part01.jsonl` … `part21.jsonl`; detailed duplicate metrics below are from the original parts 01–20.  
**Branch:** `main` at audit time  
**Result:** structurally valid JSONL, but **not suitable for training as-is**.

## 1. Structural checks

| Check | Result |
|---|---:|
| Parts in current source | 21 |
| Dialogues in current source | 20,004 |
| JSON parse errors | 0 |
| Empty/missing message content | 0 |
| Unsupported message roles | 0 |
| Assistant turns (user/tool → assistant pairs) | 28,004 |
| Role sequences | 12,000 `user → assistant`; 5,000 `user → assistant → user → assistant`; 3,000 `user → assistant → tool → assistant` |

Parts 01–20 contain 1,000 records each. Part21 adds four parseable records (three basic identity examples and one arithmetic example). The exact-duplicate and category metrics in sections 2–3 were calculated on parts 01–20; part21 has not been folded into those aggregate counts. Structural validity does not imply conversational quality.

## 2. Dataset composition

| Category | Dialogues |
|---|---:|
| Общение и предметные задачи | 15,000 |
| Использование инструментов | 2,000 |
| Ошибки инструментов | 1,000 |
| Программирование и математика | 1,000 |
| Планирование и решение задач | 1,000 |

## 3. Quality findings

### A. Severe answer-template repetition

Across 28,000 assistant turns there are only **1,606 distinct exact response texts**. That means 26,394 turns repeat a response text already seen elsewhere.

The largest exact repeats are four generic follow-up answers, each used 1,250 times:
- “Сократи одновременно используемые данные и измеряй расход памяти.”
- “Оставь одну обязательную функцию и один понятный сценарий.”
- “Подготовь обычный, граничный и ошибочный тесты с ожидаемыми ответами.”
- “Отдели правила от интерфейса и зафиксируй новые условия.”

The 15,000-dialogue “общение и предметные задачи” category has only **244 distinct assistant response texts**. The 1,000 “планирование и решение задач” dialogues have only **one** distinct assistant response text.

### B. Repeated prompts

There are 10,153 distinct exact user prompt texts. 626 prompt texts occur more than once; repeated occurrences account for 14,847 of the 20,000 prompt instances.

Examples:
- “А если памяти мало?” — 1,250 occurrences.
- “Можно проще?” — 1,250.
- “Как проверить результат?” — 1,250.
- “Что если требования изменятся?” — 1,250.
- “Узнай текущее локальное время, не угадывай.” — 667.

### C. Broken Russian phrasing

A scan found **1,000** prompts matching malformed constructions such as:
- “Нужно продумать математика. С чего начать?”
- “Нужно продумать презентация. С чего начать?”
- “Нужно продумать документация. С чего начать?”
- “Нужно продумать физика. С чего начать?”

These are not natural Russian prompts and should be rewritten or excluded.

### D. Tool examples contain a placeholder instead of a real result

The current-time tool examples contain the literal tool output `[время возвращено инструментом]`. In 667 assistant turns, the target answer tells IVA to use the actual tool result rather than demonstrating a natural answer based on a concrete timestamp.

These examples should not be used as positive demonstrations of a completed tool interaction. Replace them with fixed, internally consistent synthetic timestamps, or exclude them from the training set. The tool allowlist and parser format also need a separate compatibility check.

### E. Context mismatch in answers

Manual spot-checking shows some answers append unrelated advice from another task domain (for example, a game-level question followed by advice about table sorting or catalog identifiers). This is consistent with the low response diversity and template-mixing findings. The exact number of affected examples was **not** measured by an automated semantic classifier; do not treat this as a counted total.

## 4. SFT workflow and legacy dataset findings

The current `.github/workflows/iva-nano-conversational-sft.yml` points its converter at **batch02 only**. The old `data/sft/iva_original_dialogues_v1.txt` file is not included in that workflow's training input.

The legacy v1 file contains **191** user/IVA pairs. A simple exact-text scan found 191 distinct prompts and 191 distinct answers, with no exact repeated prompt or answer texts. This does not prove every pair is excellent, but it is a much smaller, more varied seed set than batch02. Its README explicitly describes it as a human-review draft, not automatically approved data.

The current batch02 directory contains **20,004 records** across 21 files: parts 01–20 contain 20,000 records, and part21 adds four. The converter now expects exactly 20,004 records on a cache miss. The downstream SFT validator checks assistant-response pairs rather than source dialogues; because many dialogues are multi-turn, the pair count is larger than the record count.

The repository's SFT curriculum document describes a different target protocol for tool observations (`<tool_result ...>`), while batch02 records use role=`tool` and the converter rewrites tool results into a synthetic user prompt. This difference needs to be reconciled with the actual inference parser before any tool-use SFT is approved.

The merged SFT workflow includes an explicit `approve_dataset` boolean gate (default `false`). The correction branch in this follow-up updates the converter's expected dialogue count to the current 20,004-record source. The approval gate prevents accidental dispatch, but it does not certify dataset quality.

### Additional SFT source review — current repository snapshot

**Original IVA v1 (191 pairs):** a fresh parser pass confirms 191 non-empty user/IVA pairs, 191 distinct prompts and 191 distinct answer texts. Eighty prompts are math-related by a broad keyword scan. The file is a useful small seed for curation, but the README correctly marks it as a human-review draft. It is not large enough to train a conversational model by itself, and arithmetic explanations still need a dedicated correctness review before approval.

**Kukunechka Russian everyday dialogues (20 pairs):** all 20 records parse, with 20 distinct prompts and 20 distinct answers. The sample is readable and contains cautious responses for questions that depend on local shop, menu, route or product information. However, several answers speak as if IVA were physically acting in the scene (for example, handing over fare, bringing a menu, or checking with a kitchen). Keep this source quarantined unless those records are explicitly reframed as role-play or rewritten so IVA does not claim actions it cannot perform. The source is declared CC BY 4.0 in the prior provenance review; attribution must be retained if any derivatives are used.

Neither source is approved for training by this audit. Preserve both originals unchanged; create a separately reviewed derivative only after relevance, correctness, safety, provenance and split checks.

## 5. Recommendation

**Do not run SFT on batch02 as-is.** The dataset is syntactically clean but heavily templated and contains malformed prompts and placeholder tool results.

Recommended remediation order:

1. Keep batch02 quarantined from SFT; preserve original files unchanged for traceability.
2. Use the 191-pair v1 file as a small seed/reference set for human curation, not as a claim that the SFT corpus is complete.
3. Rebuild or curate examples by task family. Each user request must have a relevant answer; remove unrelated appended sentences.
4. Rewrite malformed Russian prompts.
5. Replace placeholder tool outputs with consistent, concrete examples, or exclude tool-call records until IVA's parser format is verified.
6. Deduplicate near-identical prompt/answer pairs and balance categories.
7. Fix the workflow's expected-dialogue count and reconcile tool protocol/serialization.
8. Run a deterministic validator plus a human spot-check before enabling SFT.

## 6. Important limitation

The original full structural and exact-duplicate scan covered parts 01–20 (20,000 records), plus targeted pattern checks and manual spot-checks. The four additional records in part21 were structurally inspected, but the exact-duplicate aggregates have not yet been recomputed across part21. It is **not** a full human semantic review of every dialogue. No training data was changed, no examples were deleted, and no training run was started.
