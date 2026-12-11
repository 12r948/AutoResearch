"""Chris data-integrity tests; no external services or configured LLM required."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from web import lit_chat as chris


class ChrisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.root_patch = patch.object(chris, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.out = self.root / "out_test"
        self.out.mkdir()
        chris.write(self.out / "task_spec.json", {"title": "Test", "candidate_methods": []})

    def job(self, digit="a"):
        return {"id": digit * 24, "events": [], "papers": []}

    def test_plain_text_and_offline_identifiers(self):
        p = chris.parse_line("Ada, Research title, with comma, 2024", online=False)
        self.assertEqual(p["title"], "Research title, with comma")
        self.assertEqual(p["year"], "2024")
        with patch.object(chris, "remote", side_effect=OSError):
            p = chris.parse_line("10.1000/example")
        self.assertIn("Crossref", p["metadata_warning"])
        self.assertEqual(p["title"], "")
        self.assertEqual(p["doi"], "10.1000/example")

    def test_arxiv_metadata_and_version_deduplication(self):
        atom = b'''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
        <id>https://arxiv.org/abs/2305.12345</id><title>Actual Title</title>
        <summary>Actual abstract</summary><published>2023-05-01</published>
        <author><name>Alice</name></author></entry></feed>'''
        with patch.object(chris, "remote", return_value=atom):
            p = chris.parse_line("arXiv:2305.12345")
        self.assertEqual(p["title"], "Actual Title")
        second = dict(p, id="https://arxiv.org/abs/2305.12345v2")
        self.assertEqual(len(chris.dedupe([p, second])), 1)

    def test_crossref_mapping(self):
        data = {"message": {"title": ["Actual DOI title"], "author": [{"given": "A", "family": "B"}],
                "container-title": ["Journal"], "issued": {"date-parts": [[2024]]},
                "abstract": "<jats:p>Real abstract</jats:p>"}}
        with patch.object(chris, "remote", return_value=json.dumps(data).encode()):
            p = chris.parse_line("https://doi.org/10.1000/example")
        self.assertEqual((p["title"], p["authors"], p["year"]), ("Actual DOI title", "A B", "2024"))
        self.assertEqual(p["abstract"], "Real abstract")
        self.assertEqual(chris.arxiv_id("10.1234/abcd1234567"), "")
        self.assertEqual(chris.arxiv_id("https://arxiv.org/pdf/2305.12345.pdf"), "2305.12345")

    def test_bib_nested_macros_quotes_and_supported_types(self):
        rows = chris.parse_bib('''% comment
        @string{venue="Journal" # " of Research"}
        @article{a, title={A {Nested} Study}, author={Doe, Jane and Smith, A.}, journal=venue, year=2024}
        @inproceedings{b, title="Another Study", booktitle={Conference}, year={2023}}
        @misc{c, title={Third}, url={https://example.org}}
        @book{ignored, title={Book}}
        ''')
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["venue"], "Journal of Research")
        self.assertEqual(rows[0]["title"], "A Nested Study")
        self.assertEqual(rows[1]["venue"], "Conference")
        with self.assertRaises(chris.UserError):
            chris.parse_bib("@article{x,title={Unclosed}")

    def test_directory_boundary(self):
        for value in [".", "web", "../outside", ".git", "fresh"]:
            with self.subTest(value=value), self.assertRaises(chris.UserError):
                chris.output_dir(value)
        self.assertEqual(chris.output_dir("out_new"), self.root / "out_new")

    def test_local_paragraph_and_ambiguous_heading(self):
        md = "## 引言\n\n第一段。\n\n第二段。\n\n## 讨论\n\n保留内容。"
        start, end = chris.locate(md, "引言", 2)
        self.assertEqual(md[start:end], "第二段。")
        self.assertEqual(md[:start] + "更简短。" + md[end:], md.replace("第二段。", "更简短。"))
        with self.assertRaises(chris.UserError):
            chris.locate(md + "\n## 引言\n再一次", "引言")

    def test_preview_apply_undo_and_no_stale_overwrite(self):
        chris.write(self.out / "06_paper/paper_full.md", "old paper")
        job = self.job()
        base, work = chris.workspace(job, self.out)
        chris.write(work / "06_paper/paper_full.md", "new paper")
        chris.write(work / "01_literature.json", {"papers": []})
        chris.preview(job, self.out, base, work, "preview")
        self.assertEqual((self.out / "06_paper/paper_full.md").read_text(), "old paper")
        chris.apply_proposal(self.out, job["id"])
        self.assertEqual((self.out / "06_paper/paper_full.md").read_text(), "new paper")
        chris.undo(self.out)
        self.assertEqual((self.out / "06_paper/paper_full.md").read_text(), "old paper")
        self.assertFalse((self.out / "01_literature.json").exists())
        job = self.job("b")
        base, work = chris.workspace(job, self.out)
        chris.write(work / "02_hypotheses.json", {})
        chris.preview(job, self.out, base, work, "preview")
        chris.write(self.out / "03_experiment.json", {"new": "external"})
        with self.assertRaises(chris.UserError):
            chris.apply_proposal(self.out, job["id"])

    def test_literature_invalidation_preserves_experiment_plots(self):
        chris.write(self.out / "plots/real.png", "bytes")
        chris.write(self.out / "03_experiment.json", {"metrics": [1]})
        chris.write(self.out / "06_paper/paper_full.md", "old")
        chris.write(self.out / "07_gate_report.json", {})
        chris.invalidate(self.out, "literature")
        self.assertTrue((self.out / "plots/real.png").exists())
        self.assertTrue((self.out / "03_experiment.json").exists())
        self.assertFalse((self.out / "06_paper").exists())
        self.assertFalse((self.out / "07_gate_report.json").exists())

    def test_paper_edit_preserves_other_bytes_and_invalidates_exports(self):
        md = "## 引言\r\n\r\n需要简化的第一段。\r\n\r\n第二段保留。\r\n\r\n## 结论\r\n\r\n其他保留。"
        p = self.out / "06_paper/paper_full.md"
        p.parent.mkdir()
        p.write_bytes(md.encode())
        chris.write(p.with_suffix(".docx"), "outdated docx")
        with patch.object(chris, "llm_json", return_value={"replacement": "简化后的段落。", "explanation": "精简第一段"}):
            result = chris.edit_job(self.job(), self.out, {"stage": "paper", "request": "简化第一段", "section": "引言", "paragraph": 1})
        work = self.out / ".chris/proposals" / result["proposal_id"] / "work"
        actual = (work / "06_paper/paper_full.md").read_bytes().decode()
        self.assertEqual(actual, md.replace("需要简化的第一段。", "简化后的段落。"))
        self.assertEqual(p.read_bytes().decode(), md)
        self.assertFalse((work / "06_paper/paper_full.docx").exists())

    def test_paper_edit_refuses_invented_numbers(self):
        chris.write(self.out / "06_paper/paper_full.md", "## 引言\n\n无数字的原文。")
        with patch.object(chris, "llm_json", return_value={"replacement": "准确率99.9%。"}):
            with self.assertRaises(chris.UserError):
                chris.edit_job(self.job(), self.out, {"stage": "paper", "request": "重写", "section": "引言"})

    def test_hypothesis_edit_syncs_spec_and_invalidates_experiment(self):
        hypotheses = {"sub_hypotheses": [{"id": "H2", "statement": "旧假设"}],
                      "hypothesis_statement": "main", "research_question": "why"}
        chris.write(self.out / "02_hypotheses.json", hypotheses)
        chris.write(self.out / "03_experiment.json", {"metrics": [0.9]})
        changed = dict(hypotheses, sub_hypotheses=[{"id": "H2", "statement": "新假设"}])
        with patch.object(chris, "llm_json", return_value={"updated": changed}):
            result = chris.edit_job(self.job(), self.out, {"stage": "hypotheses", "request": "替换 H2"})
        work = self.out / ".chris/proposals" / result["proposal_id"] / "work"
        self.assertEqual(chris.load(work / "task_spec.json")["sub_hypotheses"], changed["sub_hypotheses"])
        self.assertFalse((work / "03_experiment.json").exists())
        self.assertTrue((self.out / "03_experiment.json").exists())

    def test_confirm_without_llm_retains_selection_and_missing_gists(self):
        from engine import llm_client
        data = {"topic": "diabetes prediction", "papers": [{"title": "Real title", "authors": "A", "year": "2024"}]}
        with patch.object(llm_client, "available", return_value=False):
            result = chris.confirm_job(self.job(), self.out, data)
        work = self.out / ".chris/proposals" / result["proposal_id"] / "work"
        papers = chris.load(work / "01_literature.json")["papers"]
        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["gist_cn"], "")
        self.assertNotEqual(papers[0]["confidence"], "lm_read")
        self.assertFalse((self.out / "01_literature.json").exists())

    def test_search_publishes_first_query_before_next_query_finishes(self):
        import literature
        job = self.job()
        calls = []
        def fetch(query, path, max_results):
            if calls:
                self.assertEqual(job["papers"][0]["title"], "First result")
            calls.append(query)
            return [{"title": "First result" if len(calls) == 1 else "Second result"}]
        with patch.object(chris, "llm_json", return_value={"queries": ["first query", "second query"]}), patch.object(literature, "build_literature", side_effect=fetch):
            chris.search_job(job, self.out, {"query": "查找糖尿病研究"})
        self.assertEqual(len(job["papers"]), 2)

    def test_local_http_requires_token_and_replaces_page_token(self):
        server = chris.ThreadingHTTPServer(("127.0.0.1", 0), chris.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        page = urllib.request.urlopen(base).read().decode()
        self.assertIn("你好，我是 Chris", page)
        self.assertNotIn("__CHRIS_TOKEN__", page)
        req = urllib.request.Request(base + "/api/undo", data=b'{}', method="POST")
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(req)
        self.assertEqual(error.exception.code, 403)
        error.exception.close()

    def test_integrated_assets_and_allowed_origin_preflight(self):
        server = chris.ThreadingHTTPServer(("127.0.0.1", 0), chris.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        with urllib.request.urlopen(base + "/chris_mascot.js") as response:
            script = response.read().decode()
            self.assertEqual(response.headers.get_content_type(), "text/javascript")
            self.assertNotIn("__CHRIS_TOKEN__", script)
        with urllib.request.urlopen(base + "/chris_mascot.css") as response:
            self.assertEqual(response.headers.get_content_type(), "text/css")
        origin = "http://127.0.0.1:5000"
        request = urllib.request.Request(base + "/api/import", method="OPTIONS", headers={"Origin": origin})
        with urllib.request.urlopen(request) as response:
            self.assertEqual(response.status, 204)
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], origin)
            self.assertIn("X-Chris-Token", response.headers["Access-Control-Allow-Headers"])
        request = urllib.request.Request(base + "/api/status?out_dir=out_test", headers={"Origin": origin})
        with urllib.request.urlopen(request) as response:
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], origin)
            self.assertEqual(json.load(response)["out_dir"], "out_test")
        request = urllib.request.Request(base + "/api/status?out_dir=out_test", headers={"Origin": "https://untrusted.example"})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        self.assertEqual(error.exception.code, 403)
        self.assertIsNone(error.exception.headers.get("Access-Control-Allow-Origin"))
        error.exception.close()


if __name__ == "__main__":
    unittest.main()
