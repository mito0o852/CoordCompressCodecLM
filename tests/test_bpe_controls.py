"""Check that the document-level comparison uses the same saved vocabulary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_bpe import reparse, whole_document_index
from coordcompresscodeclm import TextTokenizer


class DocumentBPETests(unittest.TestCase):
    def test_existing_ids_and_boundaries(self):
        texts = ["alpha beta\nalpha beta\n", "β β α <|document|>\n", ""]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bpe.json"
            for split in (True, False):
                tok = TextTokenizer.train(texts * 3, vocab_size=320, use_regex=split)
                tok.save(path)
                if split:
                    with self.assertRaises(ValueError):
                        whole_document_index(path)
                    continue
                index = whole_document_index(path)
                for text in texts:
                    ids = tok.encode(text)
                    output = reparse(ids, index)
                    self.assertEqual((output[0], output[-1]), (tok.bos_id, tok.eos_id))
                    self.assertLessEqual(len(output), len(ids))
                    self.assertEqual(tok.decode(output), text)
