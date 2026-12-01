import json
import tempfile
import unittest
from pathlib import Path

from prepare_sft import prepare


class PrepareSFTTests(unittest.TestCase):
    def test_refuses_unreviewed_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_root = root / "data" / "raw" / "hf"
            source_root.mkdir(parents=True)
            source = source_root / "dialogues.txt"
            source.write_text("### Пользователь:\\nПривет\\n### IVA:\\nЗдравствуйте\\n", encoding="utf-8")
            manifest = root / "hf_manifest.json"
            manifest.write_text(json.dumps({"datasets": [{
                "id": "dialogues",
                "path": str(source),
                "license": "CC0-1.0",
                "attribution": "Test source",
                "use": "pending_rights_review",
                "rights_status": "dataset_card_claim_unverified",
            }]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare(manifest, "dialogues", source_root, root / "sft")

    def test_copies_only_explicitly_reviewed_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_root = root / "data" / "raw" / "hf"
            source_root.mkdir(parents=True)
            source = source_root / "dialogues.txt"
            source.write_text("### Пользователь:\\nПривет\\n### IVA:\\nЗдравствуйте\\n", encoding="utf-8")
            manifest = root / "hf_manifest.json"
            manifest.write_text(json.dumps({"datasets": [{
                "id": "dialogues",
                "path": str(source),
                "license": "CC0-1.0",
                "attribution": "Test source",
                "use": "training",
                "rights_status": "reviewed_approved",
            }]}), encoding="utf-8")
            result = prepare(manifest, "dialogues", source_root, root / "sft")
            self.assertTrue(Path(result["text"]).is_file())
            saved = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["datasets"][0]["use"], "training")
            self.assertEqual(saved["datasets"][0]["rights_status"], "reviewed_approved")



class FakeTokenizer:
    def unk_id(self):
        return 1

    def eos_id(self):
        return 2

    def encode(self, text, out_type=int):
        if text.startswith("### Пользователь:"):
            return [20, 1, 21]
        return [30, 1, 31]


class SFTUnknownTokenTests(unittest.TestCase):
    def test_unknown_tokens_are_masked_not_entire_dialogue_dropped(self):
        from iva_nano.data import encode_training_texts

        source = "### Пользователь:\\nПривет🙂\\n### IVA:\\nОтвет🙂\\n"
        token_ids, labels = encode_training_texts(
            [source], FakeTokenizer(), assistant_only=True
        )

        self.assertEqual(token_ids, [20, 1, 21, 30, 1, 31, 2])
        self.assertEqual(labels, [-100, -100, -100, 30, -100, 31, 2])
        self.assertGreater(sum(label != -100 for label in labels), 0)

    def test_dialogue_without_unknown_tokens_keeps_all_answer_targets(self):
        from iva_nano.data import encode_training_texts

        class KnownTokenizer(FakeTokenizer):
            def encode(self, text, out_type=int):
                return [20, 21] if text.startswith("### Пользователь:") else [30, 31]

        source = "### Пользователь:\\nПривет\\n### IVA:\\nОтвет\\n"
        token_ids, labels = encode_training_texts(
            [source], KnownTokenizer(), assistant_only=True
        )
        self.assertEqual(token_ids, [20, 21, 30, 31, 2])
        self.assertEqual(labels, [-100, -100, 30, 31, 2])


if __name__ == "__main__":
    unittest.main()
