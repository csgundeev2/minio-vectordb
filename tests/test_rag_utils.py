import unittest
from rag_utils import split_text, safe_filename, chunk_id, build_prompt


class TestHelpers(unittest.TestCase):
    def test_chunking_and_overlap(self):
        chunks = list(split_text("abcdefghij", 5, 2))
        self.assertEqual(chunks, ["abcde", "defgh", "ghij"])

    def test_no_duplicate_tail(self):
        self.assertEqual(list(split_text("abcde", 5, 2)), ["abcde"])

    def test_empty(self):
        self.assertEqual(list(split_text("  ")), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            list(split_text("abc", 3, 3))

    def test_filename(self):
        self.assertEqual(safe_filename(r"C:\Path\workplan.PDF"), "workplan.PDF")
        with self.assertRaises(ValueError):
            safe_filename("test.exe")

    def test_ids(self):
        self.assertEqual(chunk_id("a", 1, 0), chunk_id("a", 1, 0))
        self.assertNotEqual(chunk_id("a", 1, 0), chunk_id("b", 1, 0))

    def test_prompt(self):
        prompt = build_prompt("What is the plan?", [{"filename":"workplan.pdf","page":2,"text":"Build a service."}])
        self.assertIn("[1] workplan.pdf | Page 2", prompt)
        self.assertIn("Build a service.", prompt)
        self.assertIn("What is the plan?", prompt)


if __name__ == "__main__":
    unittest.main()
