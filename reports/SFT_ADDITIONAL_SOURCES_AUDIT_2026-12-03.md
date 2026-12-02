# IVA Nano — additional SFT source audit (2026-12-03)

## Scope
Read-only audit of the repository's remaining visible SFT sources and the current SFT input-selection path. No dataset content was edited or deleted, and no training was run.

## Findings

### 1. batch02 has an unlisted extra file
- `data/sft/batch02/MANIFEST.json` declares exactly 20 parts (`part01.jsonl`–`part20.jsonl`), each with 1,000 records: 20,000 declared dialogues.
- `part21.jsonl` also exists in the repository but is absent from the manifest. It contains 4 parseable JSONL records, all with the `user → assistant` role pattern.
- The current converter used `glob("part*.jsonl")`, so it would include all 21 files (20,004 records), while the workflow expects exactly 20,000. A fresh conversion therefore fails on the unlisted file.
- The cache key also includes every `part*.jsonl`, so the extra file invalidates the previous converted-data cache.
- Correct source of truth: the explicit manifest. The converter should process only manifest-listed files and verify each declared per-file record count. The orphaned part21 remains untouched and excluded pending review.

### 2. Legacy original dialogue set
- `data/sft/iva_original_dialogues_v1.txt`: 191 parsed user/IVA pairs.
- 0 empty prompts or answers.
- 191 unique prompts and 191 unique answers; no exact duplicate prompt or answer texts.
- Its README labels it a human-review draft, not approved for training.
- The README describes a math addition of 121 dialogues; the 191 total already includes the current file content. No independent answer-by-answer math verification was performed in this audit.

### 3. Everyday-dialogue candidate
- `data/sft_candidates/kukunechka_russian_everyday_dialogues_clean_v1.txt`: 20 parsed pairs.
- 0 empty prompts or answers; 20 unique prompts and 20 unique answers.
- This is too small to represent a broad conversational SFT corpus, and the repository does not provide a source/license/provenance note for this file.
- Several answers speak as if IVA were a shop employee, cashier, driver, or waiter (for example, claiming to pass fare or bring a bill). Those are unsafe positive demonstrations for a general AI assistant unless explicitly framed as roleplay. Other answers rely on unavailable local context such as prices, schedules, or current menus.
- Keep as a review candidate only; do not merge into training automatically.

### 4. batch01 and the 120k target
- No `data/sft/batch01` directory or batch01 files appear in the current repository tree.
- The batch02 manifest's `total_target_with_batch01: 22000` is a target note, not evidence that batch01 is present.
- The separate 120,000-dialogue builder expects reviewed files in `data/sft/incoming/*.jsonl`; the current tree contains no incoming JSONL source set. The 120k goal is not met.

### 5. Existing SFT workflow safeguards
- The workflow's explicit `approve_dataset` input defaults to false and blocks execution unless true.
- batch02 remains unsuitable for training as-is according to the existing full structural/exact-duplicate audit: severe response-template repetition, malformed prompts, placeholder tool outputs, and context mismatch examples.
- This audit does not grant dataset approval. No manifest was changed to `reviewed_approved`.

## Proposed action
Update the converter to read only manifest-listed parts, validate per-part counts, and ignore unlisted files without deleting them. Keep all SFT sources in draft/review status until a curated, semantically checked dataset exists.

## Limitations
This was a structural, exact-duplicate, and targeted manual content review of the remaining small sources plus a code-path inspection. It is not a full human review of every legacy dialogue and does not establish legal rights for any file with missing provenance.
