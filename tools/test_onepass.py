"""Exercise the host comparison parser without an installed model."""
import unittest

from check_onepass import parse_response

SAMPLE = """profile logits=a123456789abcdef
TOKEN 13 top 13:7.0000 5:3.0000 4:1.2000 8:0.9000 2:-0.1000
profile logits=b123456789abcdef
TOKEN 1634 top 1634:7.0000 5:3.0000 4:1.2000 8:0.9000 2:-0.1000
"""


class ResponseTest(unittest.TestCase):
    def test_complete(self):
        tokens, checks = parse_response(SAMPLE)
        self.assertEqual(len(tokens), 2)
        self.assertEqual(checks, ["a123456789abcdef", "b123456789abcdef"])

    def test_reject_incomplete_or_inconsistent_rows(self):
        for before, after in [
            ("a123456789abcdef", "1234"),
            (" 2:-0.1000", ""),
            ("8:0.9000", "5:0.9000"),
            ("13:7.0000", "12:7.0000"),
            ("TOKEN 1634 top 1634:", "TOKEN 14 top 14:"),
            ("7.0000", "nan"),
        ]:
            with self.subTest(before=before, after=after), self.assertRaises(ValueError):
                parse_response(SAMPLE.replace(before, after, 1))


if __name__ == "__main__":
    unittest.main()
