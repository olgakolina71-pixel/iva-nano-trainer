# IVA Nano SFT batch02 — quality audit

**Scope:** `data/sft/batch02/part01.jsonl` … `part20.jsonl`  
**Branch:** `main` at audit time  
**Result:** structurally valid JSONL, but **not suitable for training as-is**.

## 1. Structural checks

| Check | Result |
|---|---:|
| Parts inspected | 20 / 20 |
| Dialogues | 20,000 |
| JSON parse errors | 0 |
| Empty/missing message content | 0 |
| Unsupported message roles | 0 |
| Assistant turns (user/tool → assistant pairs) | 28,000 |
| Role sequences | 12,000 `user → assistant`; 5,000 `user → assistant → user → assistant`; 3,000 `user → assistant → tool → assistant` |

All 20 parts contain 1,000 parseable records. Structural validity does not imply conversational quality.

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

## 4. Recommendation

**Do not run SFT on batch02 as-is.** The dataset is syntactically clean but heavily templated and contains malformed prompts and placeholder tool results.

Recommended remediation order:

1. Quarantine the current batch02 from the SFT input; preserve the original files unchanged for traceability.
2. Audit batch01 and the exact combined SFT input as well, so the next training run cannot silently include the same defects from another source.
3. Rebuild or curate examples by task family. Each user request must have a relevant answer; remove unrelated appended sentences.
4. Rewrite malformed Russian prompts.
5. Replace placeholder tool outputs with consistent, concrete examples, or exclude tool-call records until IVA's parser format is verified.
6. Deduplicate near-identical prompt/answer pairs and balance categories.
7. Run a deterministic validator plus a human spot-check before enabling SFT.

## 5. Important limitation

This audit is a full structural and exact-duplicate scan of all 20,000 batch02 records, plus targeted pattern checks and manual spot-checks. It is **not** a full human semantic review of every dialogue. No training data was changed, no examples were deleted, and no training run was started.
