"""Offline checks for the Kinetics filter (no API calls). Run: python -m unittest discover tests"""

import csv
import io
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/data"))

import filter_kinetics as fk  # noqa: E402
import finalize_kinetics as fin  # noqa: E402

GOOD = {
    "label": "reading book",
    "decision": "yes",
    "reason": "Reading fits a seated passenger.",
    "normalized_phrase": "reading a book",
}


def fake_response(tool_input, stop_reason="tool_use"):
    return {
        "stop_reason": stop_reason,
        "content": [{"type": "tool_use", "name": fk.TOOL_NAME, "input": tool_input}],
        "usage": {"input_tokens": 700, "output_tokens": 60},
    }


class Labels(unittest.TestCase):
    def test_real_file_has_700_unique(self):
        labels = fk.load_labels()
        self.assertEqual(len(labels), 700)
        self.assertEqual(len(set(labels)), 700)

    def test_wrong_count_or_duplicates_fail(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "labels.txt"
            p.write_text("a\nb\n")
            with self.assertRaises(SystemExit):
                fk.load_labels(p)
            p.write_text("\n".join(["x"] + [f"l{i}" for i in range(699)]).replace("l0", "x"))
            with self.assertRaises(SystemExit):
                fk.load_labels(p)


class Validation(unittest.TestCase):
    def test_good_record(self):
        rec = fk.validate(dict(GOOD), "reading book")
        self.assertEqual(rec["decision"], "yes")

    def test_no_with_empty_phrase(self):
        bad = {**GOOD, "label": "surfing water", "decision": "no", "normalized_phrase": ""}
        self.assertEqual(fk.validate(bad, "surfing water")["decision"], "no")

    def test_rejections(self):
        cases = [
            {**GOOD, "decision": "maybe"},
            {**GOOD, "label": "reading books"},
            {**GOOD, "reason": " ".join(["word"] * 21)},
            {**GOOD, "normalized_phrase": "Reading A Book"},
            {**GOOD, "normalized_phrase": "one two three four five six"},
            {**GOOD, "normalized_phrase": ""},
            {**GOOD, "decision": "no"},  # phrase must be empty for no
            {**GOOD, "protected_state": False},  # no longer part of the schema
            {k: v for k, v in GOOD.items() if k != "reason"},
            {**GOOD, "extra": 1},
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(fk.ValidationError):
                fk.validate(case, "reading book")

    def test_stop_reason_and_tool_checks(self):
        with self.assertRaises(fk.ValidationError):
            fk.extract_tool_input(fake_response(GOOD, stop_reason="refusal"))
        with self.assertRaises(fk.ValidationError):
            fk.extract_tool_input({"stop_reason": "tool_use", "content": []})


class Judge(unittest.TestCase):
    def call(self, responses):
        calls = []

        def post(url, headers, body):
            calls.append(body)
            r = responses[len(calls) - 1]
            if isinstance(r, Exception):
                raise r
            return 200, {}, r

        rec = fk.judge("reading book", "model-x", "sys", "hash", "key", post=post,
                       sleep=lambda s: None, log=lambda *a: None)
        return rec, calls

    def test_success(self):
        rec, calls = self.call([fake_response(GOOD)])
        self.assertEqual((rec["decision"], rec["retries"], rec["input_tokens"]), ("yes", 0, 700))
        self.assertEqual(calls[0]["tool_choice"], {"type": "tool", "name": fk.TOOL_NAME})
        self.assertNotIn("temperature", calls[0])

    def test_retry_then_success(self):
        err = urllib.error.HTTPError(fk.API_URL, 429, "rate", {"retry-after": "0"}, io.BytesIO(b"{}"))
        rec, calls = self.call([err, fake_response({**GOOD, "decision": "maybe"}), fake_response(GOOD)])
        self.assertEqual((rec["decision"], rec["retries"], len(calls)), ("yes", 2, 3))

    def test_error_after_retries(self):
        rec, calls = self.call([fake_response({**GOOD, "decision": "maybe"})] * 4)
        self.assertEqual((rec["decision"], rec["retries"], len(calls)), ("error", 3, 4))

    def test_400_not_retried(self):
        err = urllib.error.HTTPError(fk.API_URL, 400, "bad", {}, io.BytesIO(b"bad request"))
        rec, calls = self.call([err])
        self.assertEqual((rec["decision"], len(calls)), ("error", 1))


class Review(unittest.TestCase):
    def judgments(self):
        recs = [
            ("zz yes", "yes"), ("aa no", "no"), ("bb uncertain", "uncertain"),
            ("aa yes", "yes"), ("cc error", "error"), ("ab no", "no"),
        ]
        return {lbl: {"label": lbl, "decision": d, "reason": "r", "normalized_phrase": "" if d == "no" else "p"}
                for lbl, d in recs}

    def test_ordering(self):
        order = [r["label"] for r in fk.review_rows(self.judgments())]
        self.assertEqual(order, ["aa yes", "zz yes", "bb uncertain", "cc error", "aa no", "ab no"])

    def test_latest_record_wins(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "j.jsonl"
            p.write_text('{"label": "a", "decision": "error"}\n{"label": "a", "decision": "yes"}\n')
            self.assertEqual(fk.read_judgments(p)["a"]["decision"], "yes")

    def test_does_not_clobber_human_edits(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "review.csv"
            self.assertEqual(fk.write_review(self.judgments(), p), p)
            rows = list(csv.DictReader(io.StringIO(p.read_text())))
            self.assertEqual(list(rows[0]), fk.REVIEW_COLUMNS)
            rows[0]["human_decision"] = "keep"
            with p.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fk.REVIEW_COLUMNS)
                w.writeheader()
                w.writerows(rows)
            out = fk.write_review(self.judgments(), p)
            self.assertEqual(out.name, "review.new.csv")
            self.assertEqual(list(csv.DictReader(io.StringIO(p.read_text())))[0]["human_decision"], "keep")


class Finalize(unittest.TestCase):
    def row(self, label, decision, human="", phrase="p", human_phrase="", protected=""):
        return {"label": label, "decision": decision, "reason": "r", "normalized_phrase": phrase,
                "human_decision": human, "human_phrase": human_phrase, "human_protected": protected,
                "human_note": ""}

    def test_keep_logic(self):
        rows = [
            self.row("sleeping", "yes", "keep", "sleeping", protected="True"),
            self.row("texting", "yes", "Keep", "texting", "texting on the phone"),
            self.row("drumming", "uncertain", "drop"),
            self.row("knitting", "no", "keep", "", "knitting"),  # override of a judge "no"
            self.row("surfing", "no", "", ""),
        ]
        kept = fin.finalize(rows)
        self.assertEqual([k["label"] for k in kept], ["sleeping", "texting", "knitting"])
        self.assertEqual(kept[1]["phrase"], "texting on the phone")
        self.assertTrue(kept[0]["protected_state"])
        self.assertFalse(kept[1]["protected_state"])  # empty means false
        self.assertNotIn("resource_tags", kept[0])

    def test_missing_review_fails(self):
        with self.assertRaisesRegex(ValueError, "human_decision is empty"):
            fin.finalize([self.row("texting", "yes"), self.row("x", "error")])
        with self.assertRaisesRegex(ValueError, "not keep or drop"):
            fin.finalize([self.row("texting", "yes", "maybe")])
        with self.assertRaisesRegex(ValueError, "no phrase"):
            fin.finalize([self.row("knitting", "no", "keep", "")])
        with self.assertRaisesRegex(ValueError, "not true or false"):
            fin.finalize([self.row("sleeping", "yes", "keep", protected="yes")])


class EnvParser(unittest.TestCase):
    def test_parse(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text("# c\n\nA=1\nB = 'two'\nNOEQ\nC=x=y\n")
            self.assertEqual(fk.load_env(p), {"A": "1", "B": "two", "C": "x=y"})


if __name__ == "__main__":
    unittest.main()
