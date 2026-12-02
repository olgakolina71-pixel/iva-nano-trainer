# IVA Nano — legacy SFT dataset audit

Date: 2026-12-03
Branch: main at time of review

## Scope
Reviewed `data/sft/iva_original_dialogues_v1.txt` and its README. This is a structural and exact-duplicate audit, not a complete human semantic review of every answer.

## Findings
- The text file contains 191 dialogue blocks; all 191 parse into a non-empty user prompt and a non-empty IVA response.
- 191 unique normalized user prompts; no exact duplicate prompts found.
- 191 unique normalized assistant responses; no exact duplicate responses found.
- Two assistant responses contain code fences.
- No answer exceeds 700 characters.
- 73 prompts are arithmetic/math-related, including basic operations, order of operations, word problems, and checking answers.
- The README describes 121 added elementary-math dialogues and explicitly marks the dataset as a human-review draft, not automatically approved for training.
- The repository's current SFT workflow trains from `data/sft/batch02`; this 191-pair legacy file is not included in that workflow.

## Assessment
The legacy set is structurally clean and has no exact repeated prompts or answers. Its small size (191 pairs) is useful for targeted review or a small held-out smoke-test set, but it is not sufficient as the main conversational SFT corpus. Exact uniqueness does not establish semantic diversity or answer correctness.

## Recommendation
Keep the source unchanged. Before approving it for training, manually review the 73 math examples for arithmetic correctness and inspect the remaining examples for relevance, clarity, and safe handling. If approved, convert it through a separately tested import path and keep it separate from validation/test examples to prevent leakage.

## Training status
No dataset was modified. No training was started. This report does not grant training approval.
