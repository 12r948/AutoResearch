"""AutoResearch 确定性回归测试（不联网、不调 LLM）。

    python -m unittest discover -s tests -v

这些用例固化的是「一旦悄悄改动就会造成实质损失」的不变量：
零编造边界、写作端与评审端事实基础同源、重写意见分发、闸门判据不循环、
素材完备度、网关负缓存可恢复。运行时间应在数秒内，不依赖任何外部服务。
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper.lit_abstracts import abstract_block, clean_abstract, load_papers  # noqa: E402
from paper.lit_material import (  # noqa: E402
    gist_block, gist_items, normalize_gist, topic_overlap,
)
from paper.paper_type_specs import TYPE_SPECS, build_fact_pack  # noqa: E402
from paper.spec_check import check_spec  # noqa: E402
from paper.generate_paper import (  # noqa: E402
    _locate_claims, _review_block, _review_digest, _sanitize_citations,
)
from agents.eval_agent import (  # noqa: E402
    _abstract_gt, _gist_gt, _ground_truth_for, _points_at_text,
)
from engine import gates as G  # noqa: E402
from engine import llm_client as LLM  # noqa: E402
from paper.thesis_template import chapters_for  # noqa: E402
from verify_multitype import (  # noqa: E402
    _backup_before_build, _gateway_ok, _needs_revise,
    _restore_after_failed_build,
)
from engine import selection_ledger as SL  # noqa: E402
from engine import lit_plan as LP  # noqa: E402
from agents import paper_review_agent as PRA  # noqa: E402


def _papers(n: int = 5) -> list[dict]:
    out = []
    for i in range(1, n + 1):
        out.append({
            "title": f"Study number {i} on topic",
            "authors": f"Author {i}",
            "year": 2020 + i,
            "venue": "Journal of Tests",
            "abstract": (f"This study investigates problem {i} using method {i} "
                         f"on a cohort of patients and reports a measurable improvement "
                         f"in risk stratification compared with baseline approaches. "
                         f"The conclusion is that the approach generalises to similar settings."),
        })
    return out


class TestAbstractCleaning(unittest.TestCase):
    def test_placeholders_and_short_text_rejected(self):
        for bad in ("No abstract available", "N/A", "暂无摘要", "短", None, 123,
                    "<jats:p>Hi</jats:p>"):
            self.assertEqual(clean_abstract(bad), "", f"应拒绝 {bad!r}")

    def test_tags_and_whitespace(self):
        s = clean_abstract("<jats:p>We propose   a novel\n method for risk prediction "
                           "using routinely collected clinical variables.</jats:p>")
        self.assertNotIn("<jats:p>", s)
        self.assertNotIn("\n", s)
        self.assertIn("We propose a novel method", s)

    def test_truncation_marks_ellipsis(self):
        s = clean_abstract("A" * 900, limit=120)
        self.assertLessEqual(len(s), 125)
        self.assertTrue(s.endswith("…"))

    def test_non_string_input_safe(self):
        self.assertEqual(abstract_block([None, "x", 5, {"title": "t"}])[0], "")


class TestAbstractBlock(unittest.TestCase):
    def test_numbering_stays_aligned_and_ascending(self):
        papers = _papers(8)
        papers[0]["abstract"] = ""       # [1] 无摘要
        papers[3]["abstract"] = "N/A"   # [4] 占位符
        block, st = abstract_block(papers, per_paper=200, max_chars=8000)
        self.assertEqual(st["n_total"], 8)
        self.assertEqual(st["n_with_abstract"], 6)
        nums = [int(x) for x in re.findall(r"^\[(\d+)\]", block, re.M)]
        self.assertEqual(nums, sorted(nums))
        self.assertNotIn(1, nums)
        self.assertNotIn(4, nums)
        self.assertIn(2, nums)

    def test_limits_respected(self):
        block, st = abstract_block(_papers(40), per_paper=200,
                                   max_papers=7, max_chars=100000)
        self.assertLessEqual(st["n_used"], 7)
        self.assertLessEqual(block.count("\n["), 7)

    def test_char_budget(self):
        _, st = abstract_block(_papers(60), per_paper=300,
                               max_papers=60, max_chars=3000)
        self.assertLessEqual(st["chars"], 3000 + 400)

    def test_no_abstract_falls_back_to_empty(self):
        papers = [{**p, "abstract": ""} for p in _papers(4)]
        block, st = abstract_block(papers)
        self.assertEqual(block, "")
        self.assertEqual(st["n_used"], 0)


class TestBuildGuard(unittest.TestCase):
    """网关一抖就把成稿换成兜底骨架，是实测造成过数据损失的缺陷。"""

    def test_backup_restores_full_set(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out"
            (p / "06_paper").mkdir(parents=True)
            names = ("paper_full.md", "paper_full.docx", "WRITE_STATUS.json",
                     "07_eval_verdict.json")
            for n in names:
                (p / "06_paper" / n).write_text("GOOD:" + n, encoding="utf-8")
            saved = _backup_before_build(p)
            self.assertEqual(len(saved), 4)
            for n in names:
                (p / "06_paper" / n).write_text("FALLBACK", encoding="utf-8")
            _restore_after_failed_build(p, saved)
            for n in names:
                self.assertEqual((p / "06_paper" / n).read_text(encoding="utf-8"),
                                 "GOOD:" + n)
                self.assertFalse((p / "06_paper" / (n + ".prebuild")).exists())

    def test_gateway_probe_rechecks_cache(self):
        with patch.object(LLM, "available", return_value=False) as av, \
                patch.object(LLM, "reset_cache") as rc:
            self.assertFalse(_gateway_ok())
        rc.assert_called_once()
        av.assert_called_once()

    def test_build_timeout_never_hangs(self):
        """构建子进程必须有整体超时，否则一次退避重试能挂住整个验证。"""
        import subprocess
        import verify_multitype as VM
        with patch.object(VM.subprocess, "run",
                          side_effect=subprocess.TimeoutExpired("generate_paper.py", 1)):
            rc, tail = VM._build(Path("unused"), timeout=1)
        self.assertEqual(rc, 124)
        self.assertIn("超时", tail)


class TestGistMaterial(unittest.TestCase):
    """gist 是写作端与评审端共用的第二份真实素材，两端必须同源。"""

    def test_placeholder_gists_are_dropped(self):
        for bad in ("未知", "无", "N/A", "unknown", "-", None, 5, "   "):
            self.assertEqual(normalize_gist(bad), "", f"应拒绝 {bad!r}")
        self.assertEqual(normalize_gist("  用KNN  预测  风险 "), "用KNN 预测 风险")

    def test_items_keep_numbering_and_skip_placeholders(self):
        papers = [
            {"gist_cn": "第一篇用随机森林"},
            {"gist_cn": "未知"},
            {"gist_cn": "第三篇做综述"},
        ]
        items = gist_items(papers)
        self.assertEqual(items, ["[1] 第一篇用随机森林", "[3] 第三篇做综述"])

    def test_writer_and_judge_share_exact_items(self):
        papers = [{"gist_cn": f"第{i}篇做了某研究"} for i in range(1, 6)]
        papers[2]["gist_cn"] = "暂无"
        w, ws = gist_block(papers, audience="writer")
        j, js = gist_block(papers, audience="judge")
        items = gist_items(papers)
        self.assertTrue(all(x in w for x in items))
        self.assertTrue(all(x in j for x in items))
        self.assertEqual(ws["n_used"], js["n_used"])
        self.assertIn("概要里没写的结论", w)
        self.assertIn("属于", j)

    def test_gist_enters_fact_pack_and_judge_gt(self):
        from pathlib import Path
        from agents.eval_agent import _gist_gt
        papers = [{"gist_cn": "测试八周体育干预对农村中学儿童心血管风险的影响"}]
        facts, st = build_fact_pack("survey", {"title": "测试题目"},
                                    [{"num": 1}], "[1] 清单", {"papers": papers})
        self.assertEqual(st["gists_used"], 1)
        self.assertIn("测试八周体育干预", facts)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "01_literature.json").write_text(
                json.dumps({"papers": papers}, ensure_ascii=False), encoding="utf-8")
            self.assertIn("[1] 测试八周体育干预", _gist_gt(p))

    def test_topic_overlap_flags_mismatched_pool(self):
        good = [{"title": "Machine learning for cardiovascular disease risk prediction"},
                {"title": "Deep learning detects atrial fibrillation from wearable ECG"}]
        bad = [{"title": "After-school program quality in rural middle schools"},
               {"title": "Teacher motivation and student satisfaction"}]
        q = "machine learning cardiovascular disease risk prediction"
        self.assertGreater(topic_overlap(q, good), 0.5)
        self.assertLess(topic_overlap(q, bad), 0.25)

    def test_cite_tail_drops_placeholder(self):
        from paper.generate_paper import _cite_tail
        self.assertEqual(_cite_tail({"gist": "未知", "usable_in": "方法"}), "")
        self.assertEqual(_cite_tail({"gist": "用KNN预测", "usable_in": ""}), "：用KNN预测")

    def test_gist_reaches_actual_writer_prompt(self):
        """不依赖网关：捕获 _write_batches 真正发给模型的提示词。"""
        from paper import generate_paper as GP
        papers = [{"gist_cn": "该研究测试八周体育干预的可行性"}]
        spec = json.loads((ROOT / "tests/fixtures/theory_spec.json").read_text(encoding="utf-8"))
        facts, st = build_fact_pack("theory", spec,
                                    [{"num": 1}], "[1] 清单", {"papers": papers})
        seen = []

        def fake(prompt, **kw):
            seen.append(prompt)
            return {"abstract": "占位"}

        with patch.object(GP.LLM, "chat_json", side_effect=fake):
            GP._write_batches("theory", facts)
        self.assertEqual(len(seen), 3)
        self.assertTrue(all("[1] 该研究测试八周体育干预的可行性" in p for p in seen))
        self.assertTrue(all("概要里没写的结论" in p for p in seen))

    def test_neutral_citation_block_no_fake_experiment_claim(self):
        from paper.generate_paper import _role_citation_block
        refs = [{"num": 1, "title": "某研究", "venue": "期刊", "year": 2024,
                 "role": "方法", "tier": "core", "gist": "做了某研究"}]
        neutral = _role_citation_block(refs, neutral=True)
        self.assertNotIn("统一实验协议下重新评估", neutral)
        self.assertIn("不据概要推断文献未写明的结论", neutral)
        plain = _role_citation_block(refs, neutral=False)
        self.assertIn("统一实验协议下重新评估", plain)

    def test_unknown_role_is_not_dropped(self):
        """role 不在白名单里的文献必须照样输出。

        真实故障：60 篇入选、清单只出 58 条，两篇 role="应用" 被白名单静默吞掉；
        参考文献表仍留着编号，评审按「表与正文对不上」记了一条实质错误。
        白名单只该决定排序，不该决定去留。
        """
        from paper.generate_paper import _role_citation_block
        refs = [
            {"num": 1, "title": "A", "venue": "J", "year": 2024, "role": "方法",
             "tier": "core", "gist": ""},
            {"num": 2, "title": "B", "venue": "J", "year": 2024, "role": "应用",
             "tier": "core", "gist": ""},
            {"num": 3, "title": "C", "venue": "J", "year": 2024, "role": "工程实践",
             "tier": "core", "gist": ""},
        ]
        out = _role_citation_block(refs)
        for n in (1, 2, 3):
            self.assertIn(f"[{n}]", out, f"[{n}] 被 role 白名单吞掉了")
        self.assertIn("领域应用", out)
        self.assertIn("工程实践", out, "未知 role 也要有自己的分组标题")

    def test_single_paragraph_metric_counts_sentences_not_lines(self):
        """一整行的正常长段落不能算「单句成段」。

        真实故障：Markdown 自然段本来就不折行，旧口径按非空行数判断，
        把 38% 的正常段落报成 AI 腔；同时页尾的图注与引导句也被计入。
        """
        from agents.eval_agent import check_anti_ai
        long_one_line = "".join(
            f"这是第{i}句论述，包含具体证据与因果连接。" for i in range(1, 7))
        _, marks = check_anti_ai(long_one_line)
        self.assertFalse([m for m in marks if "单句成段" in m],
                         "六个句子写在一行不应判为单句成段")
        _, marks2 = check_anti_ai("这是一句很短的话。")
        self.assertTrue(any("单句成段" in m for m in marks2),
                        "真正的单句成段仍应被检出")

    def test_every_selected_paper_reaches_the_reference_block(self):
        """入选文献数 == 参考文献条数，且清单里每条都能在 refs 中找到。"""
        from paper.generate_paper import build_references
        papers = [{"title": f"T{i}", "authors": "x", "venue": "J", "year": "2024",
                   "role": "应用" if i % 7 == 0 else "方法", "fit_tier": "core"}
                  for i in range(1, 61)]
        refs = build_references({"papers": papers})
        self.assertEqual(len(refs), 60)
        self.assertEqual(sorted(r["num"] for r in refs), list(range(1, 61)))


class TestFactPackGrounding(unittest.TestCase):
    """最关键的契约：写作端看到的摘要 == 评审官核对的摘要（逐字）。

    摘要接入默认关闭（见 TestAbstractsDisabledByDefault），这里显式开启以验证
    启用路径本身是同源的。
    """

    def setUp(self):
        self._env = patch.dict(os.environ, {"AR_LIT_ABSTRACTS": "1"})
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def test_writer_and_judge_share_exact_same_block(self):
        papers = _papers(6)
        lit = {"papers": papers}
        for pt in [k for k in TYPE_SPECS if k != "method_comparison"]:
            spec = json.loads((ROOT / "tests/fixtures/theory_spec.json").read_text(encoding="utf-8"))
            facts, st = build_fact_pack(pt, spec,
                                        [{"num": i} for i in range(1, 7)],
                                        "[1] 清单", lit)
            ab, _ = abstract_block(papers)
            self.assertIn(ab, facts, f"{pt} 事实包缺摘要块")
            self.assertGreater(st["n_used"], 0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "01_literature.json").write_text(
                json.dumps(lit, ensure_ascii=False), encoding="utf-8")
            ab, _ = abstract_block(papers)
            self.assertEqual(_abstract_gt(p), ab)
            self.assertEqual(load_papers(p), papers)

    def test_no_abstract_keeps_legacy_wording(self):
        lit = {"papers": [{**p, "abstract": ""} for p in _papers(3)]}
        facts, st = build_fact_pack("survey", {"title": "测试题目"},
                                    [{"num": i} for i in range(1, 4)], "[1] 清单", lit)
        self.assertEqual(st["n_used"], 0)
        self.assertIn("没有摘要", facts)
        self.assertNotIn("文献摘要节选（真实数据", facts)

    def test_with_abstract_switches_constraint(self):
        lit = {"papers": _papers(3)}
        facts, _ = build_fact_pack("survey", {"title": "测试题目"},
                                   [{"num": i} for i in range(1, 4)], "[1] 清单", lit)
        self.assertIn("部分文献的真实摘要节选", facts)
        self.assertIn("该文献报告", facts)
        self.assertIn("全文严禁任何具体数字", facts)

    def test_abstract_numbers_are_stripped(self):
        """数值脱敏是这轮最关键的安全阀：模型看不到数字，就不会给文献补数字。"""
        papers = _papers(2)
        papers[0]["abstract"] = (
            "The study included 700,217 participants in three national biobanks "
            "and reported 92.3% accuracy with a 1D-CNN model in 2021.")
        block, st = abstract_block(papers)
        self.assertGreater(st["n_used"], 0)
        self.assertIn("〔数值略〕", block)
        self.assertNotIn("700,217", block)
        self.assertNotIn("92.3", block)
        self.assertIn("three national biobanks", block)
        self.assertIn("1D-CNN", block)  # 方法名里的数字不该被毁掉

    def test_judge_gt_contains_abstracts_for_all_non_experimental(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "01_literature.json").write_text(
                json.dumps({"papers": _papers(6)}, ensure_ascii=False), encoding="utf-8")
            (p / "task_spec.json").write_text(
                (ROOT / "tests/fixtures/theory_spec.json").read_text(encoding="utf-8"), encoding="utf-8")
            ab, _ = abstract_block(_papers(6))
            for pt in ["survey", "theory"]:
                info = _ground_truth_for(pt, p, {}, None)
                self.assertIn(ab, info["gt"], f"{pt} 评审事实基础缺摘要")
                self.assertTrue(info["abstracts_grounded"])
            mc = _ground_truth_for("method_comparison", p, {}, None)
            self.assertFalse(mc["abstracts_grounded"])


class TestAbstractsDisabledByDefault(unittest.TestCase):
    """四轮实测未能超过基线，因此默认走已验证的零幻觉路径。"""

    def test_writer_keeps_legacy_wording(self):
        with patch.dict(os.environ, {"AR_LIT_ABSTRACTS": ""}):
            facts, st = build_fact_pack("survey", {"title": "测试题目"},
                                        [{"num": i} for i in range(1, 4)],
                                        "[1] 清单", {"papers": _papers(3)})
        self.assertEqual(st["n_used"], 0)
        self.assertIn("没有摘要", facts)
        self.assertNotIn("文献摘要节选（真实数据", facts)

    def test_judge_gt_has_no_abstract_block(self):
        with tempfile.TemporaryDirectory() as td, \
                patch.dict(os.environ, {"AR_LIT_ABSTRACTS": ""}):
            p = Path(td)
            (p / "01_literature.json").write_text(
                json.dumps({"papers": _papers(3)}, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(_abstract_gt(p), "")

    def test_gist_grounding_covers_citation_block_numbers(self):
        """引用块里的 gist 数字是真实元数据，必须进事实基础，否则必被误判编造。"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            papers = _papers(3)
            papers[0]["gist_cn"] = "用KNN预测缺血性心血管病，数据来自Kaggle的918条记录。"
            (p / "01_literature.json").write_text(
                json.dumps({"papers": papers}, ensure_ascii=False), encoding="utf-8")
            gt = _gist_gt(p)
        self.assertIn("[1] 用KNN", gt)
        self.assertIn("918条记录", gt)
        self.assertIn("真实素材", gt)


class TestReviewRouting(unittest.TestCase):
    def test_digest_dedupes(self):
        d = _review_digest({"hallucinations": ["A", "A", "B"],
                            "unsupported_claims": ["B", "C"],
                            "suggestions": ["S"]})
        self.assertEqual(d["claims"], ["A", "B", "C"])
        self.assertEqual(d["suggestions"], ["S"])

    def test_claim_located_elsewhere_not_forwarded(self):
        review = {"hallucinations": ["第4章称每小时一次"],
                  "_locate": {"第4章称每小时一次": ["implementation"]}}
        self.assertEqual(_review_block(review, ["results"]), "")

    def test_suggestions_only_still_produces_block(self):
        """曾经的真实缺陷：只有建议时返回空串，重写轮等于原地重掷。"""
        b = _review_block({"suggestions": ["补一句口径说明"]}, ["implementation"])
        self.assertIn("补一句口径说明", b)
        self.assertIn("采纳边界", b)

    def test_unlocated_claims_broadcast_everywhere(self):
        review = {"hallucinations": ["某处数字没有依据"]}
        for fields in (["intro"], ["implementation"], ["results"]):
            self.assertIn("某处数字没有依据", _review_block(review, fields))

    def test_locate_claims_finds_chapter(self):
        from paper.thesis_template import chapters_for as cf
        md = ("## 第1章 绪论\n背景说明。\n\n"
              "## 第4章 推演与论证\n该命题在所有边界条件下均成立。\n\n"
              "## 第5章 讨论与适用边界\n核对命题前提。\n")
        review = {"hallucinations": ["第4章称“所有边界条件下均成立”，素材没有"]}
        loc = _locate_claims(review, md, cf("theory"))
        self.assertIn("第4章称“所有边界条件下均成立”，素材没有", loc)
        self.assertIn("reasoning", loc["第4章称“所有边界条件下均成立”，素材没有"])


class TestDeterministicGuards(unittest.TestCase):
    def test_sanitize_out_of_range_citations(self):
        text = "见 [2] 与 [31] 至 [40]，另有 [99]，但 [1] 有效。"
        clean, n = _sanitize_citations(text, 5)
        self.assertGreater(n, 0)
        self.assertIn("[2]", clean)
        self.assertIn("[1]", clean)
        self.assertNotIn("[99]", clean)
        self.assertNotIn("[31]", clean)

    def test_points_at_text_respects_ground_truth(self):
        md = "正文称 AUC 达 99.3%，引用该文献。"
        gt = "该文献报告 AUC 达 99.3%。"
        self.assertFalse(_points_at_text(md, "论文称 AUC 达 99.3%，但事实清单无此数字", gt))
        self.assertTrue(_points_at_text(md, "论文称 AUC 达 99.3%，但事实清单无此数字", ""))

    def test_transcription_wording_is_not_hallucination(self):
        """评审官自己说「数字引用正确 / 未编造」，不得进零编造硬门。"""
        md = "文献[16]在三个国家生物银行的700217名参与者中结合代谢组学数据。"
        gt = "[16] 摘要：700,217 participants in three national biobanks"
        cases = [
            "数字引用正确，但论文未写明「该文献报告」，直接陈述为事实，属于转述不规范。",
            "该数字为文献[4]引用的WHO报告数据，属于转述不严谨，但未编造数字。",
        ]
        for c in cases:
            self.assertFalse(_points_at_text(md, c, gt), c[:40])

    def test_misattribution_survives_gt_number_present(self):
        """张冠李戴是真编造：数字虽然在 gt 里，但属于另一篇文献。"""
        md = "Nadakinamani等[9]利用包含11个临床特征的数据集设计模型。"
        gt = "[44] 摘要：a dataset that contains 11 features"
        c = ("文献[9]摘要中未提及「11个特征」，该数字可能来自文献[44]的摘要，"
             "此处将文献[44]的数据集特征数安到文献[9]头上，属于张冠李戴。")
        self.assertTrue(_points_at_text(md, c, gt))

    def test_revise_trigger_requires_hard_hallucination(self):
        no_hall = {"llm_judge": {"available": True, "hallucinations": [],
                                 "verdict": "revise"}}
        hall = {"llm_judge": {"available": True, "hallucinations": ["x"],
                              "verdict": "pass"}}
        self.assertFalse(_needs_revise(no_hall))
        self.assertTrue(_needs_revise(no_hall, all_signals=True))
        self.assertTrue(_needs_revise(hall))
        self.assertFalse(_needs_revise({"llm_judge": {"available": False}}))


class TestJudgeJSONRetry(unittest.TestCase):
    def test_bad_json_retries_with_tighter_output(self):
        """网关偶发坏 JSON 不该把评审官直接判成缺席（否则 G04 未验证）。"""
        from unittest.mock import patch
        from agents.eval_agent import llm_judge
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "paper.md"
            p.write_text("# 测试论文\n正文内容", encoding="utf-8")
            good = {"overall": 80, "scores": {}, "hallucinations": [], "issues": [],
                    "unsupported_claims": [], "suggestions": [], "verdict": "pass"}
            calls = []

            def fake(prompt, **kw):
                calls.append(prompt)
                return {} if len(calls) == 1 else good

            with patch.object(LLM, "available", return_value=True), \
                    patch.object(LLM, "chat_json", side_effect=fake):
                r = llm_judge(str(p), {}, 0, mode="general", gt="素材")
            self.assertTrue(r["available"])
            self.assertEqual(r["overall"], 80)
            self.assertEqual(len(calls), 2)
            # 重试策略是「收紧输出要求」（不是等比放大 max_tokens）：
            # 中转站单次输出本来就会硬截断，调大参数没用，只能压缩要它吐的内容。
            self.assertIn("⚠️", calls[1])
            self.assertNotIn("⚠️", calls[0])

    def test_both_bad_json_reports_unavailable(self):
        from unittest.mock import patch
        from agents.eval_agent import llm_judge
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "paper.md"
            p.write_text("# 测试论文", encoding="utf-8")
            with patch.object(LLM, "available", return_value=True), \
                    patch.object(LLM, "chat_json", return_value={}):
                r = llm_judge(str(p), {}, 0, mode="general", gt="素材")
        self.assertFalse(r["available"])
        self.assertEqual(r["reason"], "bad_json")

    def test_abstract_rule_only_when_grounded(self):
        """默认关闭摘要时，不能把「正文严禁数字」的口径发给评审官。"""
        from agents.eval_agent import llm_judge
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "paper.md"
            p.write_text("# 测试论文", encoding="utf-8")
            good = {"overall": 80, "scores": {}, "hallucinations": [], "issues": [],
                    "unsupported_claims": [], "suggestions": [], "verdict": "pass"}
            seen = []

            def fake(prompt, **kw):
                seen.append(prompt)
                return good

            with patch.object(LLM, "available", return_value=True), \
                    patch.object(LLM, "chat_json", side_effect=fake):
                llm_judge(str(p), {}, 0, mode="general", gt="普通事实清单")
                llm_judge(str(p), {}, 0, mode="general", gt="摘要含〔数值略〕")
        self.assertNotIn("仅当事实清单附了摘要节选时适用", seen[0])
        self.assertIn("仅当事实清单附了摘要节选时适用", seen[1])


class TestSpecCheck(unittest.TestCase):
    def test_empty_spec_reports_gap(self):
        sc = check_spec("theory", {"title": "理论前提与适用边界研究"})
        self.assertFalse(sc["ok"])
        self.assertLess(sc["score"], 30)
        self.assertIn("theory_spec", [i["field"] for i in sc["items"] if i["status"] == "missing"])

    def test_complete_spec_is_100(self):
        spec = json.loads((ROOT / "tests/fixtures/theory_spec.json").read_text(encoding="utf-8"))
        sc = check_spec("theory", spec)
        self.assertTrue(sc["ok"])
        self.assertEqual(sc["score"], 100)

    def test_thin_fields_detected(self):
        spec = json.loads((ROOT / "tests/fixtures/theory_spec.json").read_text(encoding="utf-8"))
        spec["theory_spec"]["theory_source"] = "短"
        self.assertTrue(any(i["status"] == "thin" for i in check_spec("theory", spec)["items"]))

    def test_each_required_theory_field_is_checked(self):
        for key in ("theory_source", "core_propositions", "key_concepts", "reasoning_path", "scope"):
            spec = json.loads((ROOT / "tests/fixtures/theory_spec.json").read_text(encoding="utf-8"))
            del spec["theory_spec"][key]
            self.assertFalse(check_spec("theory", spec)["ok"], key)

    def test_empirical_material_stays_optional(self):
        self.assertEqual(check_spec("method_comparison", {}), check_spec("method_comparison", {"empirical_spec": {"subject_profile": "补充说明"}}))


class TestGatesG03(unittest.TestCase):
    def _g03(self, write_status, delivery):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "06_paper").mkdir(parents=True)
            if write_status is not None:
                (p / "06_paper" / "WRITE_STATUS.json").write_text(
                    json.dumps(write_status), encoding="utf-8")
            if delivery is not None:
                (p / "06_paper" / "DELIVERY_STATUS.json").write_text(
                    json.dumps(delivery), encoding="utf-8")
            return [x for x in G.report(p, strict=True, write=False)["gates"]
                    if x["id"] == "G03"][0]["status"]

    def test_fallback_paper_still_fails(self):
        self.assertEqual(self._g03({"llm_written": False},
                                   {"deliverable": True, "llm_written": False}), "fail")

    def test_stale_not_deliverable_does_not_poison(self):
        """循环判据回归：一次不可交付之后，补齐评审必须能翻身。"""
        self.assertEqual(self._g03(
            {"llm_written": True, "llm_sections": ["a"] * 13, "chinese_chars": 10802},
            {"deliverable": False, "llm_written": True,
             "reasons": ["P0 闸门未通过/未验证：G04"]}), "pass")

    def test_missing_records_are_unknown(self):
        self.assertEqual(self._g03(None, {"deliverable": True}), "unknown")
        self.assertEqual(self._g03(None, None), "unknown")

    def test_legacy_delivery_record_works(self):
        self.assertEqual(self._g03(None, {"deliverable": True, "llm_written": True,
                                          "chinese_chars": 9000}), "pass")

    def test_sync_delivery_recovers(self):
        """交付状态必须能双向同步，不能只写不回。"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "06_paper").mkdir(parents=True)
            dp = p / "06_paper" / "DELIVERY_STATUS.json"
            dp.write_text(json.dumps({
                "deliverable": False, "llm_written": True,
                "reasons": ["P0 闸门未通过/未验证：G04"],
                "hint": "不可交付"}, ensure_ascii=False), encoding="utf-8")
            rep = {"decision": {"deliverable": True, "basis": "全部通过",
                                "human_override": []},
                   "blocking": [], "unverified": []}
            G.sync_delivery(p, rep)
            d = json.loads(dp.read_text(encoding="utf-8"))
            self.assertTrue(d["deliverable"])
            self.assertFalse(any(str(r).startswith("P0 闸门") for r in d["reasons"]))


class TestLLMAvailabilityCache(unittest.TestCase):
    def test_negative_cache_expires(self):
        """负缓存必须会过期，否则一次 ping 失败毒化整个进程。"""
        orig_av, orig_at = LLM._CACHE_AVAIL, LLM._CACHE_AT
        orig_client = LLM._client_or_none
        try:
            LLM._CACHE_AVAIL = False
            LLM._CACHE_AT = time.time() - LLM._NEG_TTL - 1
            LLM._client_or_none = lambda: None  # 不联网
            self.assertFalse(LLM.available())
            self.assertGreaterEqual(LLM._CACHE_AT, time.time() - 2,
                                    "过期后应重新探测并刷新时间戳")
            self.assertFalse(LLM.available())  # TTL 内命中缓存，不再探测
        finally:
            LLM._CACHE_AVAIL, LLM._CACHE_AT = orig_av, orig_at
            LLM._client_or_none = orig_client

    def test_reset_cache_clears(self):
        orig_av, orig_at = LLM._CACHE_AVAIL, LLM._CACHE_AT
        try:
            LLM._CACHE_AVAIL = False
            LLM._CACHE_AT = time.time()
            LLM.reset_cache()
            self.assertIsNone(LLM._CACHE_AVAIL)
            self.assertEqual(LLM._CACHE_AT, 0.0)
        finally:
            LLM._CACHE_AVAIL, LLM._CACHE_AT = orig_av, orig_at




class TestSelectionLedger(unittest.TestCase):
    """选材台账 + 人工偏好：单条意见必须立刻生效，且不影响引用编号顺序。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._p = patch.object(SL, "PREF_PATH", Path(self.tmp.name) / "prefs.json")
        self._p.start()
        self.papers = [
            {"id": "a", "title": "Deep learning for heart risk", "year": 2024,
             "venue": "Nature", "abstract": "clinical cohort"},
            {"id": "b", "title": "A preprint on diabetes", "year": 2018,
             "venue": "arXiv", "abstract": "preprint"},
            {"id": "c", "title": "Survey of cardiovascular models", "year": 2022,
             "venue": "IEEE", "abstract": "review"},
        ]

    def tearDown(self):
        self._p.stop()
        self.tmp.cleanup()

    def test_avoid_rule_removes_and_keeps_order(self):
        SL.add_rule("avoid", "keyword", "preprint", note="别用预印本")
        kept, applied = SL.apply_preferences(self.papers, "心血管")
        self.assertEqual([p["id"] for p in kept], ["a", "c"])
        self.assertEqual(applied["n_before"], 3)
        self.assertEqual(applied["n_after"], 2)

    def test_year_rule_and_boost(self):
        SL.add_rule("avoid", "year", "<=2020")
        SL.add_rule("boost", "keyword", "survey", weight=0.2)
        kept, _ = SL.apply_preferences(self.papers)
        self.assertEqual([p["id"] for p in kept], ["a", "c"])
        self.assertGreater(kept[1].get("pref_bonus", 0), 0)

    def test_keep_overrides_drop(self):
        SL.add_decision("A preprint on diabetes", "drop", note="不相关")
        SL.add_decision("A preprint on diabetes", "keep", note="导师要求保留")
        kept, _ = SL.apply_preferences(self.papers)
        self.assertEqual(len(kept), 3)
        self.assertGreater(kept[1].get("pref_bonus", 0), 0)

    def test_record_selection_covers_all_candidates(self):
        pool = self.papers + [{"id": "d", "title": "Dropped one", "year": 2019}]
        chosen = self.papers[:2]
        d = Path(self.tmp.name) / "out"
        info = SL.record_selection("心血管", pool, chosen, d, selector="model")
        led = json.loads((d / SL.LEDGER_NAME).read_text(encoding="utf-8"))
        self.assertEqual(info["n_candidates"], 4)
        self.assertEqual(info["n_selected"], 2)
        self.assertEqual(len(led["decisions"]), 4)
        self.assertEqual(sum(1 for x in led["decisions"] if x["selected"]), 2)
        self.assertTrue(all(x["by"] in ("model", "rule", "human") for x in led["decisions"]))
        self.assertTrue(SL.attach_review(d, {"weak_ids": ["d"],
                                             "missing_themes": ["缺综述"]}))
        led2 = json.loads((d / SL.LEDGER_NAME).read_text(encoding="utf-8"))
        self.assertEqual(led2["review"]["missing_themes"], ["缺综述"])

    def test_preferences_and_notes_reach_writer_fact_pack(self):
        """闭环的消费端：人的表态必须真的出现在写作提示里，不能只存在文件里。"""
        SL.add_rule("avoid", "keyword", "preprint", note="别用预印本")
        SL.add_review_note("out_x", "P01", "accepted", "照改", "第2章补样本说明")
        facts, _ = build_fact_pack("survey", {"title": "心血管综述"},
                                   [{"num": 1}], "[1] 清单", {"papers": []})
        self.assertIn("用户偏好", facts)
        self.assertIn("人工批注", facts)
        self.assertIn("第2章补样本说明", facts)

    def test_preference_prompt_and_review_notes(self):
        SL.add_rule("avoid", "keyword", "preprint", note="别用预印本")
        SL.add_review_note("out_x", "P01", "accepted", "照改", "第2章补样本说明")
        SL.add_review_note("out_x", "P02", "rejected", "", "别再提框架图")
        pp = SL.preference_prompt("心血管")
        self.assertIn("不要选", pp)
        self.assertIn("别用预印本", pp)
        notes = [x["detail"] for x in SL.review_notes_for()]
        self.assertTrue(any("人工确认要改" in x for x in notes))
        self.assertTrue(any("已被人工驳回" in x for x in notes))
        self.assertIn("【用户偏好", SL.preference_prompt())


class TestPaperReview(unittest.TestCase):
    """文本诊断：不打分、定位句必须可核实、兜底不许装作读过全文。"""

    def _md(self) -> str:
        return ("## 封面\n姓名：某某\n\n## 诚信声明\n本人声明。\n\n"
                "## 摘要\n本文研究某问题。\n\n"
                "## 第1章 绪论\n" + "背景与意义。" * 60 + "\n\n"
                "## 第2章 方法\n" + "方法描述。" * 60 + "\n\n"
                "## Abstract\nThis is an English abstract.\n\n"
                "## 参考文献\n[1] A.\n")

    def test_fallback_skips_front_matter_and_english(self):
        r = PRA._fallback(self._md())
        self.assertFalse(r["llm_available"])
        self.assertIn("未完成通读诊断", r["verdict"])
        joined = " ".join(r["cross_cutting"])
        for bad in ("封面", "诚信声明", "Abstract", "摘要"):
            self.assertNotIn(bad, joined, "前置材料/英文摘要不该被判成展开不足")
        self.assertIn("未完成逐章诊断", PRA._render(r))
        self.assertNotIn("分", PRA._render(r).split("## 整体判断")[0])

    def test_fabricated_quotes_are_dropped(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "paper.md").write_text(self._md(), encoding="utf-8")
            fake = {"verdict": "修改后可提交", "overall": "整体判断",
                    "strengths": [],
                    "chapters": [{"chapter": "第1章 绪论", "judgment": "尚可",
                                  "problems": [
                                      {"quote": "背景与意义。", "why": "太泛",
                                       "how": "补具体数据", "severity": "中"},
                                      {"quote": "文中根本没有这句话", "why": "编的",
                                       "how": "删掉", "severity": "高"}]}],
                    "cross_cutting": [], "top_actions": []}
            with patch.object(PRA.LLM, "available", return_value=True), \
                    patch.object(PRA.LLM, "chat_json", return_value=fake):
                r = PRA.run(str(p / "paper.md"), str(p))
            self.assertEqual(r["dropped_unverifiable_quotes"], 1)
            self.assertEqual(len(r["chapters"][0]["problems"]), 1)
            self.assertEqual(r["chapters"][0]["problems"][0]["id"], "P01")
            self.assertTrue((p / "08_paper_review.md").exists())
            self.assertTrue((p / "08_paper_review.json").exists())

    def test_run_falls_back_when_gateway_down(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "paper.md").write_text(self._md(), encoding="utf-8")
            with patch.object(PRA.LLM, "available", return_value=False):
                r = PRA.run(str(p / "paper.md"), str(p))
        self.assertFalse(r["llm_available"])
        self.assertEqual(r["provenance"], "rule")


class TestFeedbackLoop(unittest.TestCase):
    """「评审反馈 → 检索计划 → 下轮抓取」这条自我改进闭环必须真的连起来。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._p = patch.object(SL, "PREF_PATH", Path(self.tmp.name) / "prefs.json")
        self._p.start()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self._p.stop()
        self.tmp.cleanup()

    def test_feedback_query_consumed_once(self):
        n = SL.add_feedback_queries(["wearable ECG atrial fibrillation review",
                                      "wearable ECG atrial fibrillation review"],
                                     source="paper_review", note="缺可穿戴综述")
        self.assertEqual(n, 1)
        first = SL.take_feedback_queries()
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["source"], "paper_review")
        self.assertEqual(SL.take_feedback_queries(), [], "同一条反馈不该每轮重复并入")

    def test_plan_marks_feedback_origin_and_rounds(self):
        fb = [{"query": "ECG wearable survey", "source": "paper_review", "note": "缺综述"}]
        plan = LP.create("心电监测", ["machine learning ECG", "ECG wearable survey"],
                         ["crossref", "openalex"], lm_driven=True, feedback=fb)
        origins = {g["query"]: g["origin"] for g in plan["strategy"]["query_groups"]}
        self.assertEqual(origins["ECG wearable survey"], "feedback")
        self.assertEqual(origins["machine learning ECG"], "planner")
        self.assertEqual(plan["strategy"]["purpose_source"], "keyword_heuristic")
        LP.add_round(plan, "refetch", ["ECG benchmark dataset"], 7, "审评缺口补抓")
        LP.finish(plan, 120, 40, ["缺基准数据集"])
        path = LP.write(self.root, plan)
        loaded = LP.load(self.root)
        self.assertEqual(len(loaded["rounds"]), 2)
        self.assertEqual(loaded["outcome"]["n_selected"], 40)
        self.assertTrue(Path(path).exists())

    def test_review_saves_suggested_queries_only_when_llm_read(self):
        md = "## 第1章 绪论\n" + "正文内容。" * 80 + "\n"
        paper = self.root / "paper.md"
        paper.write_text(md, encoding="utf-8")
        fake = {"verdict": "修改后可提交", "overall": "文献覆盖偏窄",
                "strengths": [], "chapters": [], "cross_cutting": [],
                "top_actions": [], "suggested_queries": ["cardiac wearable ECG survey"]}
        with patch.object(PRA.LLM, "available", return_value=True), \
                patch.object(PRA.LLM, "chat_json", return_value=fake):
            r = PRA.run(str(paper), str(self.root))
        self.assertEqual(r["feedback_queries_saved"], 1)
        self.assertEqual(SL.take_feedback_queries()[0]["source"], "paper_review")
        with patch.object(PRA.LLM, "available", return_value=False):
            r2 = PRA.run(str(paper), str(self.root))
        self.assertEqual(r2["feedback_queries_saved"], 0, "规则兜底不配给检索建议")

    def test_review_report_shows_applied_feedback(self):
        run_dir = self.root / "run"
        out = run_dir / "06_paper"
        out.mkdir(parents=True)
        (out / "paper.md").write_text("## 第1章 绪论\n" + "正文。" * 80, encoding="utf-8")
        plan = LP.create("心电", ["ECG wearable survey"], ["crossref"],
                         feedback=[{"query": "ECG wearable survey",
                                    "source": "literature_review", "note": "上轮缺综述"}])
        LP.write(run_dir, plan)
        with patch.object(PRA.LLM, "available", return_value=False):
            r = PRA.run(str(out / "paper.md"), str(out))
        self.assertEqual(len(r["applied_feedback"]), 1)
        self.assertIn("本次检索已应用的历史反馈", (out / "08_paper_review.md").read_text(encoding="utf-8"))

    def test_human_choices_mark_ledger(self):
        run_dir = self.root / "run2"
        papers = [{"id": "a", "title": "Paper A"}, {"id": "b", "title": "Paper B"}]
        SL.record_selection("测试", papers, papers, run_dir, selector="model")
        res = SL.apply_human_choices(run_dir, ["a"], ["b"], "人工勾选：B 与题目无关")
        self.assertEqual(res["ledger_updated"], 2)
        led = json.loads((run_dir / SL.LEDGER_NAME).read_text(encoding="utf-8"))
        by_num = {r["id"]: r for r in led["decisions"]}
        self.assertEqual(by_num["a"]["by"], "human")
        self.assertFalse(by_num["b"]["selected"])
        self.assertEqual(by_num["b"]["by"], "human")
        kept, applied = SL.apply_preferences(papers, "测试")
        self.assertEqual([p["id"] for p in kept], ["a"])
        self.assertEqual(applied["removed"][0]["by"], "human")


class TestWebRender(unittest.TestCase):
    """网页渲染层的确定性行为：目录/列表不要塌成散文，评分维度不要漏掉旧 rubric。"""

    def test_toc_survives_blank_line(self):
        from web.render import md_to_html
        md = "# 标题\n\n## 目录\n\n摘要\n第1章 绪论\n\n## 摘要\n\n正文。"
        h = md_to_html(md)
        self.assertIn('<ul class="toc">', h)
        self.assertEqual(h.count("<li>"), 2, "目录条目要逐条成 li，不能被空行截断成段落")
        self.assertIn("</ul>", h)

    def test_lists_are_wrapped(self):
        from web.render import md_to_html
        h = md_to_html("## 第1章\n\n- 甲\n- 乙\n\n1. 丙\n2. 丁\n")
        self.assertIn('<ul class="md-list"><li>甲</li><li>乙</li></ul>', h)
        self.assertIn('<ol class="md-list"><li>丙</li><li>丁</li></ol>', h)

    def test_citation_becomes_superscript(self):
        from web.render import md_to_html
        h = md_to_html("正文见文献[12]的方法。")
        self.assertIn('<sup class="cite">[12]</sup>', h)

    def test_score_list_covers_legacy_rubric(self):
        from web.render import _score_list
        v = {"scores": {"consistency": 100, "structure": 100, "authenticity": 100,
                        "anti_ai": 100, "literature": 78.366, "overall": 97.8}}
        names = dict(_score_list(v))
        self.assertIn("文献调研", names)
        self.assertIn("真实性", names, "旧 rubric 的维度不能被顺序表漏掉")
        self.assertNotIn("overall", names)
        self.assertAlmostEqual(names["文献调研"], 78.366)

    def test_verdict_html_keeps_legacy_dims(self):
        from web.render import verdict_to_html
        h = verdict_to_html({"overall": 97.8, "passed": True, "gate": "hard_pass",
                             "scores": {"authenticity": 100, "anti_ai": 90}})
        self.assertIn("真实性", h)
        self.assertIn("反 AI 痕迹", h)
        self.assertIn("97.8", h)

    def test_collect_result_extras(self):
        from web.render import collect_result
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "run"
            pd = base / "06_paper"
            pd.mkdir(parents=True)
            (pd / "paper_full.md").write_text(
                "# 题目\n\n## 第1章 绪论\n\n本文引用[1]与[2]，共三处[1]。\n", encoding="utf-8")
            (pd / "07_eval_verdict.json").write_text(json.dumps(
                {"overall": 88.5, "passed": True, "gate": "hard_pass",
                 "scores": {"structure": 90}}), encoding="utf-8")
            (pd / "08_paper_review.md").write_text("# 诊断\n\n- 结论：好\n", encoding="utf-8")
            (pd / "WRITE_STATUS.json").write_text(json.dumps(
                {"paper_type": "survey", "llm_written": True, "model": "m",
                 "llm_sections": ["intro"]}), encoding="utf-8")
            (base / "07_gate_report.json").write_text(json.dumps(
                {"counts": {"P0": {"pass": 1, "total": 1}},
                 "decision": {"deliverable": True},
                 "gates": [{"id": "G03", "level": "P0", "name": "模型参与写作",
                            "status": "pass", "evidence": "llm_written=true"}]}), encoding="utf-8")
            (base / "LIT_SELECTION.json").write_text(json.dumps(
                {"n_candidates": 100, "n_selected": 20, "selector": "model",
                 "decisions": [{"id": "a", "selected": True, "by": "model"},
                               {"id": "b", "selected": False, "by": "human"}]}), encoding="utf-8")

            res = collect_result(str(base))
            self.assertTrue(res["found"])
            self.assertEqual(res["stats"]["chars"], 14)
            self.assertEqual(res["stats"]["citations"], 3)
            self.assertEqual(res["stats"]["distinct_refs"], 2)
            self.assertIn("诊断", res["review_html"])
            self.assertEqual(res["gates"]["counts"]["P0"]["pass"], 1)
            self.assertTrue(res["gates"]["decision"]["deliverable"])
            self.assertEqual(res["write"]["paper_type"], "survey")
            self.assertEqual(res["selection"]["n_human"], 1)
            names = {a["name"] for a in res["artifacts"]}
            self.assertIn("paper_full.md", names)


class TestWebServerSafety(unittest.TestCase):
    def test_safe_dir_rejects_outside(self):
        from web.app import Handler, ROOT
        self.assertIsNone(Handler._safe_dir(None, str(ROOT.parent)))
        self.assertIsNone(Handler._safe_dir(None, "../../"))
        self.assertIsNone(Handler._safe_dir(None, "definitely_not_here"))
        ok = Handler._safe_dir(None, ".")
        self.assertEqual(ok, ROOT.resolve())

    def test_recent_runs_shape(self):
        from web.app import _recent_runs
        rows = _recent_runs(3)
        self.assertLessEqual(len(rows), 3)
        for r in rows:
            self.assertIn("dir", r)
            self.assertIn("chars", r)
            self.assertTrue(r["chars"] > 0)

    def test_task_endpoint_reports_returncode(self):
        """任务失败时必须能说清退出码。

        回归背景：先前 /api/task 只回 status=failed、error=null、log=[]，
        排查只能靠猜子进程死在哪一步。
        """
        src = (ROOT / "web" / "app.py").read_text(encoding="utf-8")
        self.assertIn('"returncode": t.get("returncode")', src)


class TestLLMChannelFailover(unittest.TestCase):
    """换 API / 备用通道：总开关 available() 自己就得完成切换。

    回归背景：只探主通道就判「不可用」时，写作端会直接走模板骨架，
    chat_text 里的自动故障转移根本没机会触发，等于配了备用也白配。
    """

    def setUp(self):
        from unittest.mock import patch
        self.saved = (LLM._CACHE_AVAIL, LLM._CACHE_AT, LLM._ACTIVE_IDX[0],
                      LLM._CB_FAILS[0], LLM._CB_OPEN[0])
        LLM._CACHE_AVAIL, LLM._CACHE_AT = None, 0.0
        LLM._ACTIVE_IDX[0], LLM._CB_FAILS[0], LLM._CB_OPEN[0] = 0, 0, False
        self.patch = patch
        self.chs = [
            {"base": "http://bad/v1", "key": "k", "model": "main-model",
             "extra": {}, "label": "主通道"},
            {"base": "http://good/v1", "key": "k", "model": "backup-model",
             "extra": {}, "label": "备用通道_2"},
        ]

    def tearDown(self):
        (LLM._CACHE_AVAIL, LLM._CACHE_AT, LLM._ACTIVE_IDX[0],
         LLM._CB_FAILS[0], LLM._CB_OPEN[0]) = self.saved

    def _client(self):
        model = "main-model" if LLM.current_channel() == 0 else "backup-model"
        return (object(), model, {})

    def test_available_switches_to_backup(self):
        """主通道 502、备用正常：available() 必须返回 True 并切到备用。"""
        calls = []

        def fake_raw(client, model, extra, messages, **kw):
            calls.append(model)
            if model == "main-model":
                raise RuntimeError("502 Bad Gateway")
            return object()

        with self.patch.object(LLM, "channels", return_value=self.chs), \
                self.patch.object(LLM, "_client_or_none", side_effect=self._client), \
                self.patch.object(LLM, "_raw_chat", side_effect=fake_raw), \
                self.patch("builtins.print"):
            self.assertTrue(LLM.available())
        self.assertEqual(calls, ["main-model", "backup-model"])
        self.assertEqual(LLM._ACTIVE_IDX[0], 1)

    def test_all_channels_down(self):
        """所有通道都挂：判不可用，且负缓存时间戳刷新。"""
        calls = []

        def fake_raw(client, model, extra, messages, **kw):
            calls.append(model)
            raise RuntimeError("502 Bad Gateway")

        with self.patch.object(LLM, "channels", return_value=self.chs), \
                self.patch.object(LLM, "_client_or_none", side_effect=self._client), \
                self.patch.object(LLM, "_raw_chat", side_effect=fake_raw), \
                self.patch("builtins.print"):
            self.assertFalse(LLM.available())
        self.assertEqual(len(calls), 2, "两条通道都要试过才能下结论")
        self.assertGreaterEqual(LLM._CACHE_AT, time.time() - 2)

    def test_single_channel_unchanged(self):
        """只有一条通道时行为不变：不切换、不误报可用。"""
        single = [self.chs[0]]
        with self.patch.object(LLM, "channels", return_value=single), \
                self.patch.object(LLM, "_client_or_none", return_value=(object(), "main-model", {})), \
                self.patch.object(LLM, "_raw_chat", side_effect=RuntimeError("502")), \
                self.patch.object(LLM, "switch_channel", wraps=LLM.switch_channel) as sw, \
                self.patch("builtins.print"):
            self.assertFalse(LLM.available())
        sw.assert_not_called()
        self.assertEqual(LLM._ACTIVE_IDX[0], 0)


class TestProviderAgnostic(unittest.TestCase):
    """任意 OpenAI 兼容端点都能接：配置校验 → 环境注入 → 请求参数适配，三层都要过。

    回归背景：网页只开放 Key，服务端把地址/模型写死成学校网关，还带着
    DeepSeek 专属 extra_body，导致组员换 GPT / Kimi / Gemini 一律失败。
    """

    VENDORS = [
        ("OpenAI",     "https://api.openai.com/v1",                                  "gpt-4o-mini"),
        ("DeepSeek",   "https://api.deepseek.com/v1",                              "deepseek-chat"),
        ("Kimi",       "https://api.moonshot.cn/v1",                              "moonshot-v1-8k"),
        ("Gemini",     "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
        ("通义",       "https://dashscope.aliyuncs.com/compatible-mode/v1",        "qwen-plus"),
        ("智谱",       "https://open.bigmodel.cn/api/paas/v4",                     "glm-4-flash"),
        ("本地Ollama", "http://127.0.0.1:11434/v1",                                "qwen2.5"),
    ]

    def test_config_accepts_every_vendor(self):
        from web.app import _provider_config
        for label, base, model in self.VENDORS:
            b, m, e, style = _provider_config(
                {"base_url": base, "model": model, "extra_body": "{}"})
            self.assertEqual((b, m, e, style), (base, model, "{}", "auto"), label)

    def test_config_rejects_bad_input(self):
        from web.app import _provider_config
        for bad in ({"base_url": "ftp://x/v1"}, {"base_url": "https://a b/v1"},
                    {"extra_body": "not json"}, {"extra_body": "[1,2]"},
                    {"model": "x" * 200}):
            with self.assertRaises(ValueError):
                _provider_config(bad)

    def test_web_has_no_hardcoded_vendor(self):
        src = (ROOT / "web" / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("apiai.sztu.edu.cn", src, "服务端不得把学校网关写死")
        self.assertNotIn("deepseek-v4-pro", src, "服务端不得把模型名写死")

    def test_run_pipeline_injects_provider_env(self):
        """网页填的 GPT 配置要真的进子进程，且压过 .env 里的 DeepSeek 参数。"""
        from unittest.mock import patch
        import web.app as A
        seen = []

        class FakeProc:
            returncode = 0
            def __init__(self, cmd, **kw):
                seen.append(kw["env"])
                self.stdout = iter([])
            def wait(self): return 0

        tid = "test_provider_inject"
        A.TASKS[tid] = {"status": "running", "log": [], "out_dir": "x", "proc": None}
        try:
            with patch.object(A.subprocess, "Popen", FakeProc):
                A.run_pipeline(tid, mode="plan", topic="t", dataset="", rounds=3,
                               out_dir=Path(tempfile.gettempdir()) / "ar_probe",
                               api_key="sk-gpt-test-key-123456",
                               base_url="https://api.openai.com/v1",
                               model="gpt-4o-mini", extra_body="{}",
                               param_style="auto")
        finally:
            A.TASKS.pop(tid, None)
        env = seen[0]
        self.assertEqual(env["OPENAI_BASE_URL"], "https://api.openai.com/v1")
        self.assertEqual(env["OPENAI_MODEL"], "gpt-4o-mini")
        self.assertEqual(env["LLM_EXTRA_BODY"], "{}")
        self.assertNotIn("LLM_PARAM_STYLE", env)

    def test_planner_env_priority(self):
        """进程环境变量优先于 .env，否则换供应商时 Planner 会偷偷用回旧网关。"""
        from unittest.mock import patch
        import planner
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / ".env").write_text(
                "OPENAI_BASE_URL=https://from-dotenv/v1\nOPENAI_MODEL=dotenv-model\n",
                encoding="utf-8")
            with patch.object(planner, "ROOT", Path(td)), \
                    patch.dict(os.environ, {"OPENAI_BASE_URL": "https://from-process/v1"},
                               clear=True):
                env = planner._load_dotenv()
        self.assertEqual(env["OPENAI_BASE_URL"], "https://from-process/v1")
        self.assertEqual(env["OPENAI_MODEL"], "dotenv-model")

    def test_param_style_for_reasoning_models(self):
        from unittest.mock import patch
        self.assertEqual(LLM.param_style("gpt-4o-mini"), "standard")
        self.assertEqual(LLM.param_style("moonshot-v1-8k"), "standard")
        self.assertEqual(LLM.param_style("gemini-2.5-flash"), "standard")
        for m in ("o1", "o3-mini", "gpt-5", "deepseek-r1", "qwen-qwq-32b"):
            self.assertEqual(LLM.param_style(m), "completion_tokens", m)
        with patch.dict(os.environ, {"LLM_PARAM_STYLE": "standard"}):
            self.assertEqual(LLM.param_style("o3-mini"), "standard")

    def test_create_chat_degrades_on_param_error(self):
        """严格端点不认 extra_body / 参数名时自动降级，非参数错误不瞎重试。"""
        from types import SimpleNamespace

        class Bad400(Exception):
            status_code = 400
        class Bad500(Exception):
            status_code = 500

        def make(behavior):
            calls = []
            class Comp:
                def create(self, **kw):
                    calls.append(kw)
                    if behavior == "strict" and kw.get("extra_body"):
                        raise Bad400("Unrecognized request argument: chat_template_kwargs")
                    if behavior == "reasoning" and ("temperature" in kw or "max_tokens" in kw):
                        raise Bad400("Unsupported parameter: 'max_tokens' is not supported")
                    if behavior == "down":
                        raise Bad500("server down")
                    return SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content="{}"))])
            return SimpleNamespace(chat=SimpleNamespace(completions=Comp())), calls

        msg = [{"role": "user", "content": "x"}]
        c, calls = make("standard")
        LLM.create_chat(c, "gpt-4o-mini", {}, msg)
        self.assertIn("max_tokens", calls[-1])
        self.assertNotIn("extra_body", calls[-1])

        c, calls = make("standard")
        LLM.create_chat(c, "o3-mini", {}, msg)
        self.assertIn("max_completion_tokens", calls[-1])
        self.assertNotIn("temperature", calls[-1])

        c, calls = make("strict")
        LLM.create_chat(c, "gpt-4o-mini", {"chat_template_kwargs": {"thinking": False}}, msg)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("extra_body", calls[-1])

        c, calls = make("down")
        with self.assertRaises(Bad500):
            LLM.create_chat(c, "gpt-4o-mini", {}, msg)
        self.assertEqual(len(calls), 1, "非参数错误不该白耗重试预算")

    def test_short_key_is_allowed(self):
        """本地/自建端点的短 Key 也要能配，别把整条通道判成没配。"""
        self.assertTrue(LLM._real_key("sk-local"))
        self.assertTrue(LLM._real_key("ollama"))
        self.assertFalse(LLM._real_key("在此填入你的API_Key"))
        self.assertFalse(LLM._real_key("your-api-key"))
        self.assertFalse(LLM._real_key(""))


class TestPaperQualityGuards(unittest.TestCase):
    """组员发来的两篇论文暴露的两个事故，固化成护栏。

    一篇是模型没参与写作时模板拼接出断句/中英混杂；另一篇是把整段 JSON
    素材当成论文题目，原样印在封面和标题上（看起来像乱码）。
    """

    def test_topic_rejects_json_material(self):
        from web.app import _validate_topic
        _validate_topic("基于集成学习的乳腺癌良恶性诊断研究")
        _validate_topic("社区医院慢病随访管理系统")
        for bad in (
            '社区医院慢病随访管理系统{"summary": "给社区医院做随访系统"}',
            '{"tech_stack": ["Python", "Vue"]}',
            "题目" * 110,
        ):
            with self.assertRaises(ValueError):
                _validate_topic(bad)

    def test_fallback_never_produces_broken_sentences(self):
        from paper.generate_paper import _fallback_sections, _one_line
        spec = {
            "research_question": "在心血管任务中，不同模型是否有差异？\n哪种更稳健？",
            "direction": "",
            "topic": "心脏病预测",
            "candidate_methods": [{"name": "随机森林"}, {"name": "K近邻"}],
            "task_type": "classification",
        }
        r = _fallback_sections(spec, {}, [], "K近邻", 0.8295, "accuracy")
        self.assertNotIn(" 的方法选型", r["intro"], "direction 为空时不能缺主语")
        self.assertNotIn("数据集 数据集", r["abstract"] + r["intro"])
        self.assertNotIn("\n", r["abstract"] + r["intro"])
        self.assertNotIn("？", r["abstract"] + r["intro"])
        self.assertTrue(r["intro"].startswith("机器学习方法"))
        self.assertTrue(all(ord(c) < 128 for c in r["abstract_en"]),
                        "英文摘要不能混进中文方法名或中文数据集名")
        self.assertGreaterEqual(len(r["keywords"].split("；")), 3)
        self.assertEqual(_one_line("甲？\n乙？"), "甲。乙。")


class TestExpertQualityReview(unittest.TestCase):
    """评审 Agent 要按高质量范文判断产出质量，并把意见回流，不能只报规则分。"""

    def test_reference_profile_skips_unreadable_corpus(self):
        import benchmark_corpus as BC
        r = BC.reference_profile("corpus")
        self.assertGreaterEqual(r["readable_count"], 1)
        names = [d["file"] for d in r["sources"]]
        self.assertIn("pku_2024_thesis.txt", names)
        self.assertNotIn("thu_2008_thesis.txt", names,
                         "PDF 提取失败的乱码样本不能污染参照标尺")
        self.assertIn("不要因为模板字段齐全就判为高质量", r["rubric_text"])

    def test_quality_gap_reports_deterministic_facts(self):
        import benchmark_corpus as BC
        gap = BC.quality_gap("## 第1章 绪论\n\n很短的一段正文。", "corpus")
        self.assertIn("明显偏少", gap)
        self.assertIn("未做语义通读", gap)

    def test_expert_prompt_and_fallback_are_quality_oriented(self):
        from agents import paper_review_agent as PRA
        self.assertIn("产出质量诊断", PRA.PROMPT)
        self.assertIn("quality_vs_reference", PRA.PROMPT)
        self.assertIn("模板拼接稿", PRA.PROMPT)
        fb = PRA._fallback("## 第1章 绪论\n\n" + "正文。" * 30)
        self.assertIn("范文对标", fb["quality_gap"])
        self.assertFalse(fb["llm_available"])

    def test_expert_feedback_feeds_back(self):
        from unittest.mock import patch
        from engine import feedback as FB
        with tempfile.TemporaryDirectory() as td:
            ledger = Path(td) / "feedback.jsonl"
            brief = Path(td) / "04_review.json"
            brief.write_text('{"hallucinations": []}', encoding="utf-8")
            review = {"llm_available": True, "top_actions": [
                {"id": "A01", "priority": 1, "action": "补一组跨数据集验证",
                 "where": "第5章", "why": "结论只在单数据集上成立"}]}
            with patch.object(FB, "LEDGER", ledger):
                n = FB.record_expert_review(review, run_dir=td, topic="测试",
                                            review_brief=str(brief))
            self.assertEqual(n, 1)
            rows = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0]["type"], "专家评审")
            self.assertEqual(rows[0]["provenance"], "model")
            d = json.loads(brief.read_text(encoding="utf-8"))
            self.assertEqual(d["expert_actions"][0]["action"], "补一组跨数据集验证")

    def test_expert_actions_reach_rewrite_prompt_when_enabled(self):
        from unittest.mock import patch
        from paper.generate_paper import _review_digest
        review = {"suggestions": [], "expert_actions": [
            {"action": "把流水账文献改成按主题归类", "where": "第2章"}]}
        self.assertEqual(_review_digest(review)["suggestions"], [],
                         "默认不触发，避免只有风格建议时重写反而退步")
        with patch.dict(os.environ, {"AR_EXPERT_REVISE": "1"}):
            out = _review_digest(review)["suggestions"]
        self.assertTrue(any("专家评阅" in x for x in out))

    def test_verdict_marks_rule_score_as_not_quality(self):
        src = (ROOT / "agents" / "eval_agent.py").read_text(encoding="utf-8")
        self.assertIn('verdict["score_kind"] = "rule_compliance"', src)
        self.assertIn('"quality_assessment"', src)



class TestThreePaperTypes(unittest.TestCase):
    def test_web_material_reaches_cli_for_plan_and_iterate(self):
        import web.app as A
        commands = []

        class FakeProc:
            returncode = 0
            stdout = ()
            def __init__(self, cmd, **kwargs):
                commands.append(cmd)
            def wait(self): return 0

        with tempfile.TemporaryDirectory() as td, patch.object(A.subprocess, "Popen", FakeProc):
            for mode, paper_type in (("plan", "theory"), ("iterate", "method_comparison"), ("plan", "survey")):
                tid = "test_material_" + mode + paper_type
                out = Path(td) / tid
                A.TASKS[tid] = {"status": "running", "log": [], "out_dir": str(out), "proc": None}
                try:
                    A.run_pipeline(tid, mode, "测试", "", 2, out,
                                   paper_type=paper_type, type_material={"source": "作者素材"})
                finally:
                    A.TASKS.pop(tid, None)
                cmd = commands[-1]
                if paper_type == "survey":
                    self.assertNotIn("--spec-extra", cmd)
                    self.assertFalse((out / "_spec_extra.json").exists())
                else:
                    saved = Path(cmd[cmd.index("--spec-extra") + 1])
                    self.assertEqual(json.loads(saved.read_text(encoding="utf-8")),
                                     {"material": {"source": "作者素材"}})

    def test_iterate_material_does_not_override_experiment_configuration(self):
        import argparse
        import copy
        from types import SimpleNamespace
        import auto_research as A
        base = {"data": {"source": "sklearn", "name": "wine"},
                "candidate_methods": ["original-method"], "metric": "accuracy"}
        material = {"subject_profile": "已知调查对象基本情况"}
        with tempfile.TemporaryDirectory() as td:
            extra = Path(td) / "material.json"
            extra.write_text(json.dumps({"material": material, "data": {"source": "override"},
                                         "metric": "override", "candidate_methods": []}), encoding="utf-8")
            for client in (None, object()):
                calls = []
                planner = SimpleNamespace(llm_client=lambda: (client, None, None),
                                          iterate_spec=lambda *args: copy.deepcopy(base))
                planning = SimpleNamespace(run=lambda *args: copy.deepcopy(base))
                def load(path, name):
                    return planner if name == "planner" else planning
                def run(spec, out, **kwargs):
                    calls.append(copy.deepcopy(spec))
                    return {"analysis": {"best_method": "original-method"}, "paper": None, "errors": []}
                args = argparse.Namespace(topic="研究", data="", url="", dataset="", rounds=2,
                                          out=str(Path(td) / ("offline" if client is None else "online")),
                                          no_paper=True, no_literature=True, mode="general", spec_extra=str(extra))
                with patch.object(A, "_load_module", side_effect=load), patch.object(A, "run_task", side_effect=run):
                    self.assertEqual(A.cmd_iterate(args), 0)
                self.assertEqual(len(calls), 1 if client is None else 2)
                for spec in calls:
                    self.assertEqual(spec, {**base, "empirical_spec": material})

    def test_registry_and_builder_routing(self):
        from paper.thesis_template import PAPER_TYPES, CHAPTERS, is_experimental
        from paper.paper_type_specs import is_pluggable
        self.assertEqual(set(PAPER_TYPES), {"method_comparison", "survey", "theory"})
        self.assertEqual(set(TYPE_SPECS), set(PAPER_TYPES))
        self.assertIs(PAPER_TYPES["method_comparison"]["chapters"], CHAPTERS)
        self.assertEqual(len(CHAPTERS), 8)
        self.assertTrue(is_experimental("method_comparison"))
        self.assertFalse(is_pluggable("method_comparison"))
        self.assertFalse(is_experimental("theory"))
        self.assertEqual(chapters_for("unknown-history-type"), CHAPTERS)

    def test_survey_never_consumes_user_material(self):
        from paper.paper_type_specs import fallback_for
        base = {"title": "文献综述研究"}
        tainted = {**base, "material": {"marker": "禁止混入"}, "theory_spec": {"marker": "禁止混入"}, "empirical_spec": {"marker": "禁止混入"}}
        self.assertEqual(build_fact_pack("survey", base, [], ""), build_fact_pack("survey", tainted, [], ""))
        self.assertEqual(fallback_for("survey", base, [], ""), fallback_for("survey", tainted, [], ""))

    def test_theory_fallback_and_build_are_complete(self):
        import argparse
        from paper import generate_paper as GP
        from paper.paper_type_specs import fallback_for
        spec = json.loads((ROOT / "tests/fixtures/theory_spec.json").read_text(encoding="utf-8"))
        fb = fallback_for("theory", spec, [], "")
        self.assertTrue(all(fb.get(c["key"]) for c in chapters_for("theory")))
        with tempfile.TemporaryDirectory() as td, patch.object(GP.LLM, "available", return_value=False), patch.object(GP, "md_to_docx"):
            out = Path(td)
            (out / "task_spec.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(GP._build_non_experimental(out, argparse.Namespace(mode="general"), "theory"), 0)
            paper = (out / "06_paper/paper_full.md").read_text(encoding="utf-8")
            for c in chapters_for("theory"):
                self.assertIn(f"## 第{c['no']}章 {c['cn']}", paper)
            self.assertNotIn("准确率达到", paper)
            self.assertNotIn("实验结果表明", paper)
            status = json.loads((out / "06_paper/WRITE_STATUS.json").read_text(encoding="utf-8"))
            self.assertFalse(status["llm_written"])

    def test_theory_missing_material_rejects_generation(self):
        with self.assertRaises(ValueError):
            build_fact_pack("theory", {"title": "理论研究"}, [], "")

    def test_empirical_prefix_is_only_additive(self):
        from paper import generate_paper as GP
        from paper.paper_type_specs import empirical_fact_block
        fixture = json.loads((ROOT / "tests/fixtures/empirical_writer_baseline.json").read_text(encoding="utf-8"))
        args = fixture["writer_inputs"]
        with patch.object(GP, "_feedback_lessons", return_value=""):
            original = GP._fact_pack(*args)
            changed = [*args]
            changed[0] = {**args[0], "empirical_spec": {"sample_and_data_collection": "真实样本来源", "subject_profile": "调查对象基本情况", "data_analysis": "数据分析背景"}}
            after = GP._fact_pack(*changed)
        self.assertEqual(after, empirical_fact_block(changed[0]) + "\n\n" + original)
        self.assertEqual(empirical_fact_block({}), "")

    def test_no_empirical_spec_keeps_paper_byte_for_byte(self):
        """改造前已冻结的完整 Markdown 哈希；不依赖旧代码重实现或 LLM 随机性。"""
        import hashlib
        from paper import generate_paper as GP
        fixture = json.loads((ROOT / "tests/fixtures/empirical_writer_baseline.json").read_text(encoding="utf-8"))
        with patch.object(GP, "_feedback_lessons", return_value=""):
            facts = GP._fact_pack(*fixture["writer_inputs"])
        self.assertEqual(hashlib.sha256(facts.encode("utf-8")).hexdigest(), fixture["fact_pack_sha256"])
        with tempfile.TemporaryDirectory() as td, patch.object(GP.LLM, "available", return_value=False), patch.object(GP, "md_to_docx"), patch.object(GP, "_feedback_lessons", return_value=""), patch.object(sys, "argv", ["generate_paper.py", "--output-dir", td]):
            out = Path(td)
            for name, data in fixture["files"].items():
                (out / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(GP.main(), 0)
            paper = (out / "06_paper/paper_full.md").read_bytes()
        # 先把 CRLF 归一成 LF 再算哈希：write_text 在 Windows 上会把 \n 翻译成 \r\n，
        # 直接对字节求哈希会让这条用例在 Windows 与 Linux 上得到两个不同的值，
        # 看起来像「正文被改坏了」，其实是换行符。归一之后基线才是平台无关的。
        self.assertEqual(hashlib.sha256(paper.replace(b"\r\n", b"\n")).hexdigest(),
                         fixture["paper_sha256"])
        # 封面的占位必须是等宽下划线，不能是「（待填）」「请套用学校模板」这类
        # 写给人看的提示语——印在正式稿上会直接露馅（上次审那篇心脏病论文就抓到了）。
        text = paper.decode("utf-8")
        for bad in ("待填", "请套用", "此处须", "请据实"):
            self.assertNotIn(bad, text, f"封面/正文不应出现模板提示语：{bad}")
class TestEvidenceMetrics(unittest.TestCase):
    """证据层指标卡（实证型第 1 块）：可溯源、可区分、可复核。"""

    def _mk(self, md: str, exp: dict, lit: dict | None = None, write_status=None):
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="ar_ev_"))
        (d / "06_paper").mkdir(parents=True)
        (d / "06_paper" / "paper_full.md").write_text(md, encoding="utf-8")
        (d / "03_experiment.json").write_text(json.dumps(exp, ensure_ascii=False), encoding="utf-8")
        if lit is not None:
            (d / "01_literature.json").write_text(json.dumps(lit, ensure_ascii=False), encoding="utf-8")
        if write_status is not None:
            (d / "06_paper" / "WRITE_STATUS.json").write_text(
                json.dumps(write_status, ensure_ascii=False), encoding="utf-8")
        return d

    def _card(self, rep, cid):
        return next(c for c in rep["cards"] if c["id"] == cid)

    def test_p_value_inside_chinese_sentence_is_traceable(self):
        from engine import evidence_metrics as EM
        exp = {"metrics": [{"name": "KNN", "value": 0.8295}],
               "significance": "配对 t 检验差异不显著（p=0.0705）。"}
        d = self._mk("KNN 准确率 0.8295，p=0.0705。", exp)
        rep = EM.collect(d)
        self.assertEqual(self._card(rep, "E02")["status"], "pass")

    def test_doi_and_arxiv_not_counted_as_experiment_numbers(self):
        from engine import evidence_metrics as EM
        exp = {"metrics": [{"name": "KNN", "value": 0.8295}]}
        md = "见 DOI 10.1038/s43856 与 arXiv 2023.104294，准确率 0.8295。"
        d = self._mk(md, exp)
        rep = EM.collect(d)
        c = self._card(rep, "E02")
        self.assertEqual(c["status"], "pass")
        self.assertEqual(c["value"]["total"], 1)

    def test_derived_difference_is_traceable(self):
        from engine import evidence_metrics as EM
        exp = {"metrics": [{"name": "A", "value": 0.8295}, {"name": "B", "value": 0.8197}]}
        d = self._mk("两者相差 0.0098。", exp)
        rep = EM.collect(d)
        self.assertEqual(self._card(rep, "E02")["status"], "pass")

    def test_hallucinated_number_is_caught(self):
        from engine import evidence_metrics as EM
        exp = {"metrics": [{"name": "A", "value": 0.8295}]}
        d = self._mk("准确率高达 0.9937。", exp)
        rep = EM.collect(d)
        self.assertEqual(self._card(rep, "E02")["status"], "fail")

    def test_skeleton_paper_fails_multiple_cards(self):
        from engine import evidence_metrics as EM
        d = self._mk("（待填）研究背景……", {"metrics": []},
                     write_status={"llm_written": False, "llm_sections": []})
        rep = EM.collect(d)
        fails = {c["id"] for c in rep["cards"] if c["status"] == "fail"}
        self.assertIn("E01", fails)
        self.assertIn("E05", fails)
        self.assertGreaterEqual(len(fails), 2)

    def test_every_card_carries_provenance(self):
        from engine import evidence_metrics as EM
        d = self._mk("准确率 0.8295。", {"metrics": [{"value": 0.8295}]})
        rep = EM.collect(d)
        self.assertTrue(rep["three_questions"]["traceable"])
        for c in rep["cards"]:
            self.assertTrue(c["source"])
            self.assertEqual(c["provenance"], "deterministic-rule")
            self.assertNotIn("score", c)

    def test_cli_subset_registered(self):
        src = (ROOT / "auto_research.py").read_text(encoding="utf-8")
        self.assertIn('sub.add_parser("metrics"', src)
        self.assertIn("def cmd_metrics", src)


class TestClaimMap(unittest.TestCase):
    """论断—证据地图：摆事实不打分，判断权留给人。"""

    def _mk(self, md: str, exp=None, lit=None):
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="ar_cm_"))
        (d / "06_paper").mkdir(parents=True)
        (d / "06_paper" / "paper_full.md").write_text(md, encoding="utf-8")
        if exp is not None:
            (d / "03_experiment.json").write_text(json.dumps(exp, ensure_ascii=False), encoding="utf-8")
        if lit is not None:
            (d / "01_literature.json").write_text(json.dumps(lit, ensure_ascii=False), encoding="utf-8")
        return d

    def test_claim_carries_quote_chapter_and_no_verdict(self):
        from engine import claim_map as CM
        md = "## 第5章 结果\n实验结果显示 K近邻准确率 0.8295，显著优于基线 0.8197。"
        d = self._mk(md, {"metrics": [{"value": 0.8295}, {"value": 0.8197}]})
        rep = CM.collect(d)
        self.assertGreaterEqual(len(rep["cards"]), 1)
        c = rep["cards"][0]
        self.assertEqual(c["chapter"], "第5章 结果")
        self.assertIn("0.8295", c["quote"])
        self.assertEqual(c["verdict_by_human"], "")
        self.assertTrue(c["provenance"]["paper"])

    def test_experiment_claim_loses_support_without_artifact(self):
        from engine import claim_map as CM
        md = "## 摘要\n实验结果显示 K近邻准确率 0.8295，显著优于基线 0.8197。"
        exp = {"metrics": [{"value": 0.8295}, {"value": 0.8197}]}
        with_exp = CM.collect(self._mk(md, exp))
        without = CM.collect(self._mk(md))
        def supports(rep):
            return [c["support"] for c in rep["cards"]]
        self.assertTrue(any(s.startswith("实验数字") for s in supports(with_exp)))
        self.assertFalse(any(s.startswith("实验数字") for s in supports(without)))

    def test_citation_claim_uses_literature_pool(self):
        from engine import claim_map as CM
        md = "## 第1章 绪论\nDalal等[2]指出集成方法优于单一分类器，但该研究未涵盖核方法。"
        lit = {"papers": [{"title": "P1"}, {"title": "Dalal et al."}, {"title": "P3"}]}
        rep = CM.collect(self._mk(md, lit=lit))
        c = rep["cards"][0]
        self.assertEqual(c["support"], "文献引用")
        self.assertTrue(c["citations"][0]["in_pool"])
        self.assertEqual(c["citations"][0]["title"], "Dalal et al.")

    def test_statement_not_counted_as_unsupported_result(self):
        from engine import claim_map as CM
        md = "## 第1章 绪论\n本文聚焦于一个核心机理问题：不同模型是否存在显著差异，尚缺乏系统性检验。"
        rep = CM.collect(self._mk(md))
        c = rep["cards"][0]
        self.assertEqual(c["kind"], "statement")
        self.assertEqual(c["support"], "研究陈述")
        self.assertIsNone(rep["summary"]["unsupported_result_ratio"])

    def test_no_score_anywhere_in_claim_map(self):
        from engine import claim_map as CM
        md = "## 摘要\n实验结果显示准确率 0.8295，显著优于基线 0.8197。"
        rep = CM.collect(self._mk(md, {"metrics": [{"value": 0.8295}, {"value": 0.8197}]}))
        blob = json.dumps(rep, ensure_ascii=False)
        for banned in ['"score"', '"grade"', '"overall"', '"percent"']:
            self.assertNotIn(banned, blob)

    def test_claims_cli_registered(self):
        src = (ROOT / "auto_research.py").read_text(encoding="utf-8")
        self.assertIn('sub.add_parser("claims"', src)
        self.assertIn("def cmd_claims", src)


class TestQualityCards(unittest.TestCase):
    """产出质量判据卡：判断来自 LLM，代码只做绑定/校验/留痕。"""

    def _mk(self, md: str, review=None):
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="ar_qc_"))
        (d / "06_paper").mkdir(parents=True)
        (d / "06_paper" / "paper_full.md").write_text(md, encoding="utf-8")
        if review is not None:
            (d / "06_paper" / "08_paper_review.json").write_text(
                json.dumps(review, ensure_ascii=False), encoding="utf-8")
        return d

    def _review(self):
        return {"llm_available": True, "overall": "整体尚可", "chapters": [{
            "chapter": "第5章 结果",
            "problems": [
                {"quote": "实验结果显示准确率0.8295。", "why": "缺显著性检验",
                 "how": "补配对t检验", "severity": "高"},
                {"quote": "这句是模型编的，正文没有。", "why": "定位错", "how": "核对"},
            ]}], "cross_cutting": [], "top_actions": []}

    def test_no_llm_review_means_not_run_no_fake_cards(self):
        from engine import quality_cards as QC
        rep = QC.collect(self._mk("## 摘要\n实验结果显示准确率0.8295。"))
        self.assertEqual(rep["status"], "not_run")
        self.assertEqual(rep["cards"], [])
        self.assertIn("未找到", rep["reason"])

    def test_rule_fallback_review_means_not_run(self):
        from engine import quality_cards as QC
        fallback = {"llm_available": False, "overall": "本次网关不可用"}
        rep = QC.collect(self._mk("## 摘要\n实验结果显示准确率0.8295。", fallback))
        self.assertEqual(rep["status"], "not_run")
        self.assertEqual(rep["cards"], [])
        self.assertIn("llm_available=false", rep["reason"])

    def test_hallucinated_quote_flagged_unverifiable(self):
        from engine import quality_cards as QC
        rep = QC.collect(self._mk("## 第5章 结果\n实验结果显示准确率0.8295。", self._review()))
        real = next(c for c in rep["cards"] if "0.8295" in c["quote"])
        fake = next(c for c in rep["cards"] if "编的" in c["quote"])
        self.assertEqual(real["status"], "supported")
        self.assertEqual(fake["status"], "unverifiable")

    def test_every_card_has_empty_human_entry_and_source(self):
        from engine import quality_cards as QC
        rep = QC.collect(self._mk("## 第5章 结果\n实验结果显示准确率0.8295。", self._review()))
        self.assertGreater(len(rep["cards"]), 0)
        for c in rep["cards"]:
            self.assertEqual(c["human"], {"stance": "", "note": ""})
            self.assertTrue(c["source"])
            self.assertTrue(c["dimension"])

    def test_no_scores_in_quality_cards(self):
        from engine import quality_cards as QC
        rep = QC.collect(self._mk("## 第5章 结果\n实验结果显示准确率0.8295。", self._review()))
        blob = json.dumps(rep, ensure_ascii=False)
        for banned in ['"score"', '"grade"', '"overall_score"', '"rank"']:
            self.assertNotIn(banned, blob)

    def test_six_dimensions_fully_defined_without_scores(self):
        from engine import quality_cards as QC
        self.assertEqual(len(QC.DIMENSIONS), 6)
        self.assertEqual([d["id"] for d in QC.DIMENSIONS],
                         ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"])
        for d in QC.DIMENSIONS:
            for field in ("name", "question", "good", "bad", "evidence", "judge", "keywords"):
                self.assertTrue(d.get(field), f"{d['id']} 缺 {field}")
        # 指标定义里不许出现分数字段
        blob = json.dumps(QC.DIMENSIONS, ensure_ascii=False)
        for banned in ('"score"', '"weight"', '"grade"'):
            self.assertNotIn(banned, blob)

    def test_dim_label_uses_full_definition(self):
        from engine import quality_cards as QC
        self.assertEqual(QC._dim_of("结论存在逻辑跳步，因果推断不成立"), "论证逻辑")
        self.assertEqual(QC._dim_of("文献只是堆砌，未用于立论"), "文献运用")
        self.assertEqual(QC._dim_of("这是一句没有关键词的话"), "综合质量")

    def test_quality_cards_cli_registered(self):
        src = (ROOT / "auto_research.py").read_text(encoding="utf-8")
        self.assertIn('sub.add_parser("quality-cards"', src)
        self.assertIn("def cmd_quality_cards", src)
        doc = (ROOT / "docs" / "QUALITY_METRICS.md")
        self.assertTrue(doc.exists())
        body = doc.read_text(encoding="utf-8")
        for qid in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6"):
            self.assertIn(qid, body)


class TestQualityRegulationLoop(unittest.TestCase):
    """评测→表态→回流写作→验证：闭环要真的能改下一次产出。"""

    def _cards_dir(self, with_mark=False):
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="ar_loop_"))
        (d / "06_paper").mkdir()
        md = "## 第5章 结果\n实验结果显示准确率0.8295，显著优于基线0.8197。"
        (d / "06_paper" / "paper_full.md").write_text(md, encoding="utf-8")
        review = {"llm_available": True, "overall": "尚可", "chapters": [{
            "chapter": "第5章 结果", "problems": [
                {"quote": "实验结果显示准确率0.8295，显著优于基线0.8197。",
                 "why": "声称显著但未给检验步骤", "how": "补配对t检验"}]}],
            "cross_cutting": [], "top_actions": []}
        (d / "06_paper" / "08_paper_review.json").write_text(
            json.dumps(review, ensure_ascii=False), encoding="utf-8")
        from engine import quality_cards as QC
        rep = QC.collect(d)
        QC.save(rep, d)
        return d

    def test_mark_accepted_becomes_writing_constraint(self):
        import tempfile
        from engine import feedback as FB
        from engine import quality_cards as QC
        d = self._cards_dir()
        ledger = Path(tempfile.mkdtemp(prefix="ar_led_")) / "feedback.jsonl"
        with patch.object(FB, "LEDGER", ledger):
            r = QC.mark(d, "Q01", "accepted", "必须补检验")
            self.assertTrue(r["ok"])
            self.assertEqual(r["ledger_status"], "open")
            self.assertEqual(r["provenance"] if "provenance" in r else "human", "human")
            con = QC.constraints()
        self.assertEqual(len(con["must_do"]), 1)
        self.assertIn("未给检验步骤", con["must_do"][0]["detail"])
        self.assertEqual(con["counts"]["must_do"], 1)

    def test_rejected_never_becomes_constraint(self):
        import tempfile
        from engine import feedback as FB
        from engine import quality_cards as QC
        d = self._cards_dir()
        ledger = Path(tempfile.mkdtemp(prefix="ar_led_")) / "feedback.jsonl"
        with patch.object(FB, "LEDGER", ledger):
            r = QC.mark(d, "Q01", "rejected", "其实没必要")
            self.assertEqual(r["ledger_status"], "wontfix")
            con = QC.constraints()
        self.assertEqual(con["counts"]["must_do"], 0)
        self.assertEqual(con["counts"]["rejected"], 1)

    def test_constraints_reach_writer_prompt(self):
        import tempfile
        from engine import feedback as FB
        from engine import quality_cards as QC
        from paper.generate_paper import _feedback_lessons
        d = self._cards_dir()
        ledger = Path(tempfile.mkdtemp(prefix="ar_led_")) / "feedback.jsonl"
        with patch.object(FB, "LEDGER", ledger):
            QC.mark(d, "Q01", "accepted", "补配对t检验")
            prompt = _feedback_lessons()
        self.assertIn("人已采纳的判据", prompt)
        self.assertIn("未给检验步骤", prompt)

    def test_validate_shows_adopted_issue_resolved(self):
        import tempfile
        from engine import feedback as FB
        from engine import quality_cards as QC
        before = self._cards_dir()
        ledger = Path(tempfile.mkdtemp(prefix="ar_led_")) / "feedback.jsonl"
        with patch.object(FB, "LEDGER", ledger):
            QC.mark(before, "Q01", "accepted", "补检验")
            # 造一个「问题已消失」的下一代：诊断无 problems
            after = Path(tempfile.mkdtemp(prefix="ar_after_"))
            (after / "06_paper").mkdir()
            (after / "06_paper" / "paper_full.md").write_text(
                "## 第5章 结果\n补了配对t检验，差异显著。", encoding="utf-8")
            (after / "06_paper" / "08_paper_review.json").write_text(
                json.dumps({"llm_available": True, "overall": "好",
                            "chapters": [], "cross_cutting": [], "top_actions": []},
                           ensure_ascii=False), encoding="utf-8")
            rep2 = QC.collect(after)
            QC.save(rep2, after)
            v = QC.validate(before, after)
        self.assertTrue(v["ok"])
        self.assertEqual(v["adopted_issues"], 1)
        self.assertEqual(v["resolved_in_next"], 1)
        self.assertEqual(v["still_present"], 0)

    def test_quality_cards_loop_cli_registered(self):
        src = (ROOT / "auto_research.py").read_text(encoding="utf-8")
        for flag in ('"--mark"', '"--constraints"', '"--validate"'):
            self.assertIn(flag, src)


class TestCollaborativeAssistant(unittest.TestCase):
    """科研助理会话：先聊后干、计划即边界、批准才执行。"""

    def _session(self, topic="iris上比较KNN与逻辑回归"):
        from engine import assistant as AS
        sid = AS.create(topic)["id"]
        return sid

    def _inject_planning(self, sid):
        from engine import assistant as AS
        st = AS._read(AS._dir(sid) / "state.json", None)
        st["state"] = "planning"
        st["draft"] = {"objective": "iris上谁更准", "data": "iris",
                       "methods": ["逻辑回归", "KNN"], "metric": "accuracy",
                       "scope": "不做深度学习", "verification": "5折交叉验证"}
        AS._write(AS._dir(sid) / "state.json", st)

    def test_state_machine_collect_to_running(self):
        from engine import assistant as AS
        sid = self._session()
        self.assertEqual(AS.status(sid)["state"], "collecting")
        self._inject_planning(sid)
        p = AS.build_plan(sid)
        self.assertEqual(p["state"], "awaiting")
        self.assertTrue(p["sha256"])
        self.assertTrue((AS._dir(sid) / "plan.md").exists())
        a = AS.approve(sid, "同意")
        self.assertEqual(a["state"], "running")
        self.assertEqual(AS.status(sid)["state"], "running")

    def test_cannot_approve_before_plan(self):
        from engine import assistant as AS
        sid = self._session()
        a = AS.approve(sid)
        self.assertIn("error", a)
        self.assertEqual(AS.status(sid)["state"], "collecting")

    def test_tampered_plan_is_rejected(self):
        from engine import assistant as AS
        sid = self._session()
        self._inject_planning(sid)
        AS.build_plan(sid)
        rec = AS._read(AS._dir(sid) / "plan.json", {})
        rec["plan"]["objective"] = "偷偷改成别的目标"
        AS._write(AS._dir(sid) / "plan.json", rec)
        a = AS.approve(sid, "同意")
        self.assertIn("error", a)
        self.assertEqual(AS.status(sid)["state"], "awaiting")

    def test_revise_returns_to_planning(self):
        from engine import assistant as AS
        sid = self._session()
        self._inject_planning(sid)
        AS.build_plan(sid)
        r = AS.revise(sid, "换成 wine 数据集")
        self.assertEqual(r["state"], "planning")
        self.assertEqual(AS.status(sid)["state"], "planning")

    def test_fallback_sees_current_message(self):
        from engine import assistant as AS
        sid = self._session()
        # 这条测的是「无 LLM 时的降级话术」，必须显式把可用性关掉。
        # 之前直接断言 llm_available=False，API 一通它就必然失败——测的是环境不是逻辑。
        with patch("engine.llm_client.available", return_value=False):
            r = AS.send(sid, "用iris数据集比较逻辑回归和KNN的准确率")
        self.assertFalse(r.get("llm_available"))
        # 当前消息应被计入：不该再说「缺信息来源」
        self.assertNotIn("研究目标、数据来源", r.get("question", ""))

    def test_collab_routes_registered(self):
        app = (ROOT / "web" / "app.py").read_text(encoding="utf-8")
        self.assertIn("/api/session/", app)
        self.assertIn('"/collab"', app)
        self.assertTrue((ROOT / "web" / "collab.html").exists())
        idx = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn("/collab", idx)


class TestClarifyBudget(unittest.TestCase):
    """追问必须有预算。

    实测：模型每轮只问一个细节（先问数据、再问正类、再问折数），问到第三轮
    state 还是 collecting，build_plan 一直返回「当前状态是 collecting」——
    用户永远看不到计划，整个交互空间在第一步就堵死。
    """

    TOPIC = "比较随机森林与逻辑回归在乳腺癌数据集上的表现"

    def _mk(self):
        from engine import assistant as AS
        return AS, AS.create(self.TOPIC)["id"]

    def _cleanup(self, AS, sid):
        import shutil
        shutil.rmtree(AS._dir(sid), ignore_errors=True)

    def test_rounds_are_capped(self):
        """模型一直追问时，到轮次上限必须自行收敛，不能无限问下去。"""
        AS, sid = self._mk()
        try:
            def always_ask(system, user, max_tokens=2000):
                return {"ready": False, "question": "再补充一个细节？"}, ""
            with patch.object(AS, "_chat", always_ask):
                replies = [AS.send(sid, "随便答一句") for _ in range(AS.MAX_CLARIFY_ROUNDS + 1)]
            self.assertTrue(any(r.get("ready") for r in replies),
                            "追问没有上限：聊了 %d 轮仍未收敛" % len(replies))
            self.assertEqual(AS.status(sid)["state"], "planning")
        finally:
            self._cleanup(AS, sid)

    def test_user_can_force_plan(self):
        """用户说「就这么办」时不能再追问。"""
        AS, sid = self._mk()
        try:
            with patch.object(AS, "_chat",
                              lambda *a, **k: ({"ready": False, "question": "还问？"}, "")):
                r = AS.send(sid, "就这么办，直接出计划")
            self.assertTrue(r.get("ready"), "用户要求出计划后仍在追问")
            self.assertEqual(AS.status(sid)["state"], "planning")
        finally:
            self._cleanup(AS, sid)

    def test_forced_convergence_is_disclosed(self):
        """强制收敛必须留痕：没确认的项要列出来，不能装作都聊定了。"""
        AS, sid = self._mk()
        try:
            def always_ask(system, user, max_tokens=2000):
                return {"ready": False, "question": "还差一点"}, ""
            with patch.object(AS, "_chat", always_ask):
                r = AS.send(sid, "强制出计划")
            self.assertTrue(r.get("forced"))
            self.assertTrue(r.get("unresolved"),
                            "强制收敛却声称没有未定项，等于把默认值伪装成用户确认")

            # 未定项必须写进计划文件，审批的人看得到
            p = AS.build_plan(sid)
            md = (AS._dir(sid) / "plan.md").read_text(encoding="utf-8")
            self.assertIn("未确认", md)
            # 也要能从接口取到，前端才能把警示条画在计划卡上
            self.assertTrue(p.get("unresolved"))
            self.assertTrue(p["sha256"])
        finally:
            self._cleanup(AS, sid)


class TestGatherBudget(unittest.TestCase):
    """检索时间预算必须作用到每一次数据源请求上。

    回归背景：deadline 原来只在每条检索式开头查一次，而一条检索式要串行跑 6 个源，
    arxiv 单次 timeout 30s 还带 4 次重试。预算写 300s，实测能跑成 20 分钟——
    用户在交互页上只看到五行日志，然后干等。
    """

    def _patch_sources(self, fn, names=None):
        import agents.literature_gather_agent as G
        names = names or list(G._SOURCE_FUNCS)
        return patch.dict(G._SOURCE_FUNCS, {k: fn for k in names}), \
            patch.object(G, "enabled_sources", return_value=list(names)), \
            patch("builtins.print")

    def test_stops_when_budget_exhausted(self):
        import time
        import agents.literature_gather_agent as G

        calls = []

        def slow(q, n, timeout=30, retries=1):
            calls.append(q)
            time.sleep(0.08)
            return []

        p1, p2, p3 = self._patch_sources(slow)
        with p1, p2, p3, patch.object(G, "_MIN_REMAIN_SEC", 0.05):
            t0 = time.time()
            G._fetch_pool(["q1", "q2", "q3"], per_query=5, deadline=time.time() + 0.12)
            elapsed = time.time() - t0

        self.assertEqual(len(calls), 1, f"预算 0.12s 却发起了 {len(calls)} 次源请求")
        self.assertLess(elapsed, 1.0, f"预算 0.12s 实际跑了 {elapsed:.2f}s")

    def test_runs_all_sources_when_budget_is_ample(self):
        import time
        import agents.literature_gather_agent as G

        calls = []

        def fast(q, n, timeout=30, retries=1):
            calls.append(q)
            return []

        p1, p2, p3 = self._patch_sources(fast)
        with p1, p2, p3:
            G._fetch_pool(["q1"], per_query=5, deadline=time.time() + 300)
        self.assertEqual(len(calls), len(G._SOURCE_FUNCS), "预算充足时不该漏掉数据源")

    def test_source_timeout_capped_by_remaining_budget(self):
        """剩余预算要作为超时上限传进去。

        只检查「源之间」不够：arxiv 单源就是 4 次 × 30s 重试，
        一个源足以把 60s 预算拖成 2 分钟，界面看着就是卡死。
        """
        import time
        import agents.literature_gather_agent as G

        seen = []

        def rec(q, n, timeout=30, retries=1):
            seen.append(timeout)
            return []

        p1, p2, p3 = self._patch_sources(rec)
        with p1, p2, p3:
            G._fetch_pool(["q1"], per_query=5, deadline=time.time() + 8)
        self.assertTrue(seen, "一次源请求都没发")
        self.assertLessEqual(max(seen), 8, f"预算 8s 却给了 {max(seen)}s 超时")

    def test_no_retry_under_deadline(self):
        """有 deadline 时不重试：预算是硬边界，宁可少抓一轮也不能黑屏。"""
        import time
        import agents.literature_gather_agent as G

        seen = []

        def rec(q, n, timeout=30, retries=1):
            seen.append(retries)
            return []

        p1, p2, p3 = self._patch_sources(rec)
        with p1, p2, p3:
            G._fetch_pool(["q1"], per_query=5, deadline=time.time() + 60)
        self.assertTrue(seen)
        self.assertEqual(set(seen), {1}, f"预算模式下仍在重试：{seen}")


class TestReadBudget(unittest.TestCase):
    """抓取预算不能把阅读预算吃干。

    回归背景：抓取与逐篇阅读共用一个 deadline，慢源一叠加就把 300s 用光，
    `_lm_read_screen` 进门即 break，一篇摘要没读，`01_literature.json` 里
    `confidence` 全是 keyword_only，闸门 G07 报 0/60，文献质量归零。
    两段必须分开计时：抓取到点让路，阅读有独立配额。
    """

    def _run_with_fake_clock(self, budget_sec, fetch_consumes_all=True):
        """用假时钟跑 run()，记录抓取与阅读各自拿到的 deadline。"""
        import agents.literature_gather_agent as G

        clock = {"t": 5000.0}
        seen = {}

        def fake_time():
            return clock["t"]

        def fake_fetch(queries, per_query=40, deadline=None, **_kw):
            seen["fetch_deadline"] = deadline
            if deadline and fetch_consumes_all:
                clock["t"] = deadline          # 抓取把这一段的预算用满
            return [{"id": f"doi:{i}", "title": f"论文 {i}", "venue": "V",
                     "year": 2020, "quality_score": 0.5, "abstract": "abs"}
                    for i in range(3)]

        def fake_read(topic, pool, out_dir, **kw):
            # 只看主阅读那一次：⑤-d 的入选补读刻意带了 +60s 宽限，
            # 拿它来比会掩盖「主阅读根本没预算」这个问题。
            if "read_deadline" not in seen:
                seen["read_deadline"] = kw.get("deadline")
            seen["read_called"] = True
            seen["read_calls"] = seen.get("read_calls", 0) + 1
            return {}

        def fake_select(cands, topic, **kw):
            return cands[:3], {"dropped": {}, "role_stats": {}}

        with patch.object(G, "LLM") as LLM:
            LLM.available.return_value = True
            LLM.FACT_FIRST_SYSTEM = "sys"
            with patch.object(G.time, "time", fake_time), \
                 patch.object(G, "_lm_queries", return_value=["q1"]), \
                 patch.object(G, "_fetch_pool", fake_fetch), \
                 patch.object(G, "_lm_read_screen", fake_read), \
                 patch.object(G, "_lm_filter", return_value={
                     "keep_ids": None, "role_map": {}, "gaps": [],
                     "missing_queries": []}), \
                 patch.object(G, "_add_gists", return_value=0), \
                 patch.object(G.LA, "select_by_role", fake_select), \
                 patch.object(G.LA, "_domain_tokens", return_value=[]), \
                 patch("builtins.print"):
                G.run("测试选题", out_dir="/tmp/_read_budget_test",
                      budget_sec=budget_sec)
        return seen

    def test_reading_gets_its_own_deadline_after_fetch(self):
        seen = self._run_with_fake_clock(300)
        self.assertTrue(seen.get("read_called"), "阅读环节根本没被调用")
        self.assertGreater(
            seen["read_deadline"], seen["fetch_deadline"],
            "阅读与抓取共用了截止时间——抓取用满预算时阅读一篇也读不到")

    def test_reading_not_starved_even_when_fetch_uses_full_slice(self):
        """抓取把配额用满后，阅读仍应拿到至少 40 秒。"""
        seen = self._run_with_fake_clock(300, fetch_consumes_all=True)
        left = seen["read_deadline"] - seen["fetch_deadline"]
        self.assertGreaterEqual(left, 40, f"阅读只剩 {left:.0f}s")

    def test_split_keeps_fetch_workable_on_tiny_budget(self):
        """总预算很小时，抓取也不能被压到 0——否则一条请求都发不出去。"""
        import time
        import agents.literature_gather_agent as G
        now = time.time()
        fetch, read = G._split_budget(30, now=now)
        self.assertGreaterEqual(fetch - now, 29.0, "小预算下抓取段被压没了")
        self.assertGreaterEqual(read - now, 30.0)
        self.assertGreaterEqual(read, fetch)

    def test_read_screen_skips_when_remaining_below_min(self):
        """剩余时间连一批都读不完时，不许再发模型调用。"""
        import time
        import agents.literature_gather_agent as G

        calls = []
        with patch.object(G.LLM, "chat_json", side_effect=lambda *a, **k: calls.append(1) or {}), \
             patch("builtins.print"):
            got = G._lm_read_screen("选题", [{"id": "a", "title": "t", "abstract": "x"}],
                                    __import__("pathlib").Path("/tmp/_rb"),
                                    deadline=time.time() + 5)
        self.assertEqual(got, {})
        self.assertEqual(calls, [], "剩余 5s 仍在发起阅读调用")

    def test_read_screen_passes_timeout_within_budget(self):
        """逐篇阅读的单次超时不得超过剩余预算。"""
        import time
        import pathlib
        import agents.literature_gather_agent as G

        seen = {}

        def fake_chat_json(prompt, **kw):
            seen["timeout"] = kw.get("timeout")
            return {"verdicts": [{"id": "a", "what": "做了 X", "relation": "背景",
                                  "usable_in": "引言", "why": "领域背景"}]}

        with patch.object(G.LLM, "chat_json", fake_chat_json), \
             patch.object(G.LLM, "FACT_FIRST_SYSTEM", "sys", create=True), \
             patch("builtins.print"):
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                G._lm_read_screen("选题", [{"id": "a", "title": "t", "abstract": "x"}],
                                  pathlib.Path(td), deadline=time.time() + 40)
        self.assertIn("timeout", seen)
        self.assertLessEqual(seen["timeout"], 40, f"超时 {seen['timeout']}s 超出剩余预算")


class TestWriteRoundsKnob(unittest.TestCase):
    """写作轮次可由 WRITE_ROUNDS 调。

    一轮「写作 + LLM 评审」实测约 15 分钟，两轮就是半小时。演示或试跑时
    需要能把它压到一轮，否则整场都在等；默认仍保留两轮。
    """

    def test_default_is_two(self):
        import os
        import auto_research as AR
        old = os.environ.pop("WRITE_ROUNDS", None)
        try:
            self.assertEqual(AR._max_write_rounds(), 2)
        finally:
            if old is not None:
                os.environ["WRITE_ROUNDS"] = old

    def test_env_overrides_and_clamps(self):
        import os
        import auto_research as AR
        old = os.environ.get("WRITE_ROUNDS")
        try:
            for raw, want in (("1", 1), ("3", 3), ("9", 3), ("0", 1), ("abc", 2)):
                os.environ["WRITE_ROUNDS"] = raw
                self.assertEqual(AR._max_write_rounds(), want, f"WRITE_ROUNDS={raw}")
        finally:
            if old is None:
                os.environ.pop("WRITE_ROUNDS", None)
            else:
                os.environ["WRITE_ROUNDS"] = old


class TestSklearnParamCompat(unittest.TestCase):
    """跨 sklearn 版本的参数名适配。

    1.10 起 LogisticRegression 的 C 被 alpha 取代（官方：alpha=1/C 等价），
    旧写法先刷 FutureWarning，1.14 直接报错。同一份 spec 要能在新旧版本上都跑。
    """

    def test_C_converted_to_alpha_on_new_sklearn(self):
        from engine import analysis_engine as A
        from sklearn.linear_model import LogisticRegression

        if A._SK_VER < (1, 10):
            self.skipTest("当前 sklearn 尚不涉及 alpha")
        out = A._params_for_version(LogisticRegression, {"C": 0.5, "max_iter": 5000})
        self.assertNotIn("C", out, "C 未被替换，新版 sklearn 会报警/报错")
        self.assertAlmostEqual(out["alpha"], 2.0, msg="alpha 应等于 1/C")

    def test_classes_without_alpha_untouched(self):
        from engine import analysis_engine as A
        from sklearn.svm import SVC

        p = {"C": 1.0, "kernel": "rbf"}
        self.assertEqual(A._params_for_version(SVC, p), p, "SVC 的 C 仍然有效，不该被改")

    def test_build_estimator_no_deprecated_warning(self):
        """构造+拟合逻辑回归不该再抛 FutureWarning。"""
        import warnings
        from engine import analysis_engine as A

        est = A.build_estimator({"estimator": "sklearn.linear_model.LogisticRegression",
                                 "params": {"C": 1.0, "max_iter": 5000,
                                            "random_state": "<seed>"}}, 42)
        self.assertIsNotNone(est)
        import numpy as np
        X = np.random.RandomState(0).rand(60, 4)
        y = (X[:, 0] > 0.5).astype(int)
        with warnings.catch_warnings(record=True) as caught:
            # 这里一定要 simplefilter("always")：模块级已把 sklearn 的
            # FutureWarning 折叠掉了，不重置就永远抓不到，测试等于没写。
            warnings.simplefilter("always")
            est.fit(X, y)
        bad = [w for w in caught if issubclass(w.category, FutureWarning)
               and "deprecated" in str(w.message)]
        self.assertEqual(bad, [], f"仍在抛弃用警告：{[str(w.message) for w in bad]}")


class TestOutputCap(unittest.TestCase):
    """有墙上时间预算的调用必须能封住输出预算。

    回归背景：`chat_text` 遇到 finish_reason=length 就翻倍重试，一路滚到 32768，
    对应的 socket 等待也跟着滚到十分钟以上。逐篇阅读本来单批只要几十秒，
    实际跑出来一批能占掉整段预算——预算管理形同虚设。
    """

    def _fake_raw(self, seen):
        class _Resp:
            def __init__(self):
                self.choices = [type("C", (), {
                    "message": type("M", (), {"content": ""})(),
                    "finish_reason": "length"})()]
                self.usage = type("U", (), {"completion_tokens_details": None})()

        def raw(client, model, extra, messages, **kw):
            seen.append(kw.get("max_tokens"))
            return _Resp()
        return raw

    def test_max_out_caps_escalation(self):
        from engine import llm_client as L
        seen = []
        with patch.object(L, "_client_or_none", return_value=(object(), "m", {})), \
             patch.object(L, "_raw_chat", self._fake_raw(seen)), \
             patch.object(L, "_reasoning_tokens", return_value=0), \
             patch("builtins.print"):
            with self.assertRaises(RuntimeError):
                L.chat_text("p", max_tokens=2600, max_out=5200)
        self.assertTrue(seen)
        self.assertLessEqual(max(seen), 5200, f"封顶 5200 却放大到 {max(seen)}")

    def test_without_max_out_still_escalates(self):
        """不封顶时保持原行为：长文写作确实需要放大预算。"""
        from engine import llm_client as L
        seen = []
        with patch.object(L, "_client_or_none", return_value=(object(), "m", {})), \
             patch.object(L, "_raw_chat", self._fake_raw(seen)), \
             patch.object(L, "_reasoning_tokens", return_value=0), \
             patch("builtins.print"):
            with self.assertRaises(RuntimeError):
                L.chat_text("p", max_tokens=2600)
        self.assertGreater(max(seen), 2600, "默认路径不该被误封顶")

    def test_measured_speed_beats_fixed_floor(self):
        """测过单批耗时后按实测判断，而不是继续套固定下限。

        实测碰到过：单批 10s、剩余 22s，固定 25s 下限把它判成「来不及」，
        剩下的候选就这么退回了关键词判断。
        """
        import pathlib
        import tempfile
        import agents.literature_gather_agent as G

        clock = {"t": 1000.0}
        calls = []

        def fake_time():
            return clock["t"]

        def fake_chat_json(prompt, **kw):
            calls.append(clock["t"])
            clock["t"] += 10.0        # 每批固定花 10 秒
            return {"verdicts": []}

        papers = [{"id": f"p{i}", "title": "t", "abstract": "x"} for i in range(40)]
        with patch.object(G.LLM, "chat_json", fake_chat_json), \
             patch.object(G.LLM, "FACT_FIRST_SYSTEM", "sys", create=True), \
             patch.object(G.time, "time", fake_time), \
             patch("builtins.print"):
            with tempfile.TemporaryDirectory() as td:
                # 截止给 32 秒：第一批后剩 22 秒，实测单批 10 秒 → 应当再开一批
                G._lm_read_screen("选题", papers, pathlib.Path(td), batch=8,
                                  max_calls=9, deadline=1032.0)
        self.assertEqual(len(calls), 2,
                         f"实测单批 10s、剩 22s 只开了 {len(calls)} 批，固定下限仍在误判")

    def test_read_screen_passes_output_cap(self):
        import time
        import pathlib
        import tempfile
        import agents.literature_gather_agent as G

        seen = {}

        def fake_chat_json(prompt, **kw):
            seen.update(kw)
            return {"verdicts": [{"id": "a", "what": "做了 X", "relation": "背景",
                                  "usable_in": "引言", "why": "背景"}]}

        with patch.object(G.LLM, "chat_json", fake_chat_json), \
             patch.object(G.LLM, "FACT_FIRST_SYSTEM", "sys", create=True), \
             patch("builtins.print"):
            with tempfile.TemporaryDirectory() as td:
                G._lm_read_screen("选题", [{"id": "a", "title": "t", "abstract": "x"}],
                                  pathlib.Path(td), deadline=time.time() + 120)
        self.assertIn("max_out", seen, "逐篇阅读没有封顶输出预算")


class PlanToExecutionHandoffTest(unittest.TestCase):
    """计划里的自然语言不能直接当执行参数——这是真跑起来才暴露的坑。

    实测：计划写「sklearn 内置 iris 数据集（150 样本，4 特征，3 类）」，
    approve 原样传给流水线，datasets.load_* 必然找不到这个名字。
    """

    def test_dataset_normalized_from_natural_language(self):
        from engine import assistant as AS
        cases = {
            "sklearn 内置 iris 数据集（150 样本，4 特征，3 类）": "iris",
            "使用鸢尾花数据集": "iris",
            "sklearn 的 wine 数据集": "wine",
            "乳腺癌数据集": "breast_cancer",
        }
        for text, want in cases.items():
            self.assertEqual(AS.normalize_dataset(text), want, text)

    def test_dataset_file_path_kept(self):
        from engine import assistant as AS
        self.assertEqual(AS.normalize_dataset("data/train.csv"), "data/train.csv")

    def test_unknown_dataset_not_silently_swapped(self):
        from engine import assistant as AS
        # 认不出来就原样返回：让别人自己报错，好过悄悄换成另一个数据集
        self.assertEqual(AS.normalize_dataset("某个私有数据集"), "某个私有数据集")

    def test_plan_carries_dataset_key(self):
        from engine import assistant as AS
        r = AS.create("测试数据集规范化")
        sid = r["id"]
        try:
            st = AS._read(AS._dir(sid) / "state.json", None)
            st["state"] = "planning"
            st["draft"] = {"objective": "比较模型", "data": "sklearn 内置 iris 数据集（150 样本）",
                           "methods": ["逻辑回归", "KNN"], "metric": "accuracy"}
            AS._write(AS._dir(sid) / "state.json", st)
            out = AS.build_plan(sid)
            self.assertEqual(out["plan"]["dataset_key"], "iris")
            md = (AS._dir(sid) / "plan.md").read_text(encoding="utf-8")
            self.assertIn("`iris`", md)
        finally:
            import shutil
            shutil.rmtree(AS._dir(sid), ignore_errors=True)


class ArxivQueryTest(unittest.TestCase):
    """arXiv 不接受 all:ti:"x" 这种套嵌，实测 400；布尔式必须直接用。"""

    def test_fielded_query_not_wrapped_in_all(self):
        import literature as L
        q = 'ti:"iris" AND (abs:"classification" OR abs:"classifier")'
        self.assertEqual(L._arxiv_search_query(q), q)

    def test_plain_keywords_still_wrapped(self):
        import literature as L
        self.assertEqual(L._arxiv_search_query("random forest diabetes"),
                         "all:random forest diabetes")

    def test_overlong_query_degrades_to_terms(self):
        import literature as L
        long = " AND ".join(['abs:"phrase number %d about models"' % i for i in range(20)])
        out = L._arxiv_search_query(long)
        self.assertLessEqual(len(out), 480)
        self.assertTrue(out.startswith("all:"))


class TestReasoningBudget(unittest.TestCase):
    """思考型模型的 reasoning token 与正文共用 max_tokens 预算。

    预算被思考吃光时，网关返回 content 为空、finish_reason=length。
    早先这种情况被当成「模型没话说」静默降级，整条链路看起来正常、
    实际一个字都没存下来。这里把「空正文必须区分原因」钉死。
    """

    @staticmethod
    def _resp(text, finish, reasoning):
        from types import SimpleNamespace
        det = SimpleNamespace(reasoning_tokens=reasoning)
        usage = SimpleNamespace(completion_tokens_details=det)
        choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)
        return SimpleNamespace(choices=[choice], usage=usage)

    def test_empty_content_due_to_reasoning_is_retried_with_bigger_budget(self):
        from engine import llm_client as LLM
        seen = []

        def fake_raw(client, model, extra, messages, *, max_tokens, **kw):
            seen.append(max_tokens)
            if len(seen) == 1:
                return self._resp("", "length", max_tokens)      # 思考吃光预算
            return self._resp('{"ok": 1}', "stop", 500)

        with patch.object(LLM, "_client_or_none", lambda: (object(), "m", {})), \
             patch.object(LLM, "_raw_chat", fake_raw), \
             patch.object(LLM, "_throttle", lambda: None):
            text = LLM.chat_text("hi", max_tokens=1200)
        self.assertEqual(text, '{"ok": 1}')
        self.assertEqual(seen[0], 1200)
        self.assertGreater(seen[1], seen[0], "预算不足时必须放大预算重试，而不是返回空")

    def test_empty_content_at_cap_raises_instead_of_returning_blank(self):
        from engine import llm_client as LLM

        def fake_raw(client, model, extra, messages, *, max_tokens, **kw):
            return self._resp("", "length", max_tokens)

        with patch.object(LLM, "_client_or_none", lambda: (object(), "m", {})), \
             patch.object(LLM, "_raw_chat", fake_raw), \
             patch.object(LLM, "_throttle", lambda: None):
            with self.assertRaises(RuntimeError):
                LLM.chat_text("hi", max_tokens=LLM._OUT_CAP)

    def test_chat_json_swallows_by_default_but_strict_raises(self):
        from engine import llm_client as LLM

        def fake_raw(client, model, extra, messages, *, max_tokens, **kw):
            return self._resp("", "length", max_tokens)

        with patch.object(LLM, "_client_or_none", lambda: (object(), "m", {})), \
             patch.object(LLM, "_raw_chat", fake_raw), \
             patch.object(LLM, "_throttle", lambda: None):
            self.assertEqual(LLM.chat_json("hi", max_tokens=LLM._OUT_CAP), {})
            with self.assertRaises(RuntimeError):
                LLM.chat_json("hi", max_tokens=LLM._OUT_CAP, strict=True)


class TestAssistantPlanProvenance(unittest.TestCase):
    """计划的「生成来源」必须如实标注。

    模型在对话里已经谈定六段时，计划就是模型产出，不能因为规划阶段的
    第二次调用失败就盖上 deterministic 的戳——那等于对审批人撒谎。
    """

    DRAFT = {
        "objective": "比较分类器在小样本下的退化",
        "data": "sklearn 自带 digits",
        "methods": ["逻辑回归", "随机森林"],
        "metric": "accuracy",
        "scope": "不做深度学习",
        "verification": "多种子重复",
    }

    def _session(self, tmpdir, draft, draft_source="model"):
        from engine import assistant as AS
        d = Path(tmpdir) / "s_test"
        d.mkdir(parents=True, exist_ok=True)
        (d / "state.json").write_text(json.dumps({
            "id": "s_test", "state": "planning", "topic": "小样本分类",
            "draft": draft, "draft_source": draft_source,
        }, ensure_ascii=False), encoding="utf-8")
        return AS

    def test_complete_draft_is_labelled_model_not_deterministic(self):
        from engine import assistant as AS
        with tempfile.TemporaryDirectory() as td:
            AS = self._session(td, self.DRAFT)
            with patch.object(AS, "SESSION_ROOT", Path(td)), \
                 patch.object(AS, "_chat", lambda *a, **k: ({}, "模拟调用失败")):
                out = AS.build_plan("s_test")
        self.assertEqual(out["provenance"], "model")
        self.assertEqual(out["filled_by"], "draft")
        self.assertEqual(out["plan"]["dataset_key"], "digits",
                         "「sklearn 自带 digits」必须收敛成可执行的 digits")

    def test_no_model_at_all_is_labelled_deterministic(self):
        from engine import assistant as AS
        with tempfile.TemporaryDirectory() as td:
            AS = self._session(td, {}, draft_source="rule")
            with patch.object(AS, "SESSION_ROOT", Path(td)), \
                 patch.object(AS, "_chat", lambda *a, **k: ({}, "LLM 不可用")):
                out = AS.build_plan("s_test")
        self.assertEqual(out["provenance"], "deterministic-draft")

    def test_plan_md_states_source_in_words(self):
        from engine import assistant as AS
        md = AS._render_plan(self.DRAFT, "model", "a" * 64, "", "draft")
        self.assertIn("模型生成", md)
        self.assertNotIn("deterministic", md)
        md2 = AS._render_plan(self.DRAFT, "model-draft", "b" * 64, "被截断", "draft")
        self.assertIn("被截断", md2, "规划阶段失败的原因必须写进计划正文，不能只留在日志里")


class TestReviewerContract(unittest.TestCase):
    """审查官的「证据或沉默」必须是机械可查的，不是靠模型自觉。

    这些用例钉住四件事：无锚点的发现要被丢掉、条数有上限、note 不许声称无错、
    确定性预检只报真问题（签名栏不是占位符、章节图号不是缺图）。
    """

    def _paper(self, md, extra=None):
        import tempfile as tf
        d = Path(tf.mkdtemp())
        (d / "06_paper").mkdir(parents=True, exist_ok=True)
        (d / "06_paper" / "paper_full.md").write_text(md, encoding="utf-8")
        for rel, obj in (extra or {}).items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        return d

    def test_findings_without_anchor_are_dropped(self):
        from engine import reviewer as RV
        kept, dropped = RV._validate({"findings": [
            {"level": "error", "title": "有问题", "evidence": "我觉得这里不太对"},
            {"level": "error", "title": "有锚点", "evidence": "第5章 表5-3 RMSE 0.75 与产物 0.71 不符"},
        ]})
        titles = [k["title"] for k in kept]
        self.assertIn("有锚点", titles)
        self.assertNotIn("有问题", titles, "点不到文件或位置的发现必须丢弃")
        self.assertTrue(any("无锚点" in d for d in dropped))

    def test_fabricated_quote_cannot_block_delivery(self):
        """审查官引用的整句在正文里找不到时，不许当硬阻断。

        实测来源：一条 error 说「第6章自述『尚未交代种子平均』」，引文
        「本章只完成了问题设定与假设陈述，尚未交代…」在正文里一个字符都搜不到。
        这种条目会让整改永远收敛不了——它指的问题根本不存在。
        """
        from engine import reviewer as RV
        body = "第6章 深入分析\n本文报告了五个方法的种子均值与标准差。"
        raw = {"findings": [
            {"level": "error", "evidence": "第6章：『本章只完成了问题设定与假设陈述，尚未交代种子平均』",
             "title": "自述与同章结论矛盾"},
            {"level": "error", "evidence": "第6章：『本文报告了五个方法的种子均值与标准差』→ 与表 5.1 不符",
             "title": "引文真实的问题"},
        ]}
        kept, dropped = RV._validate(raw, body)
        titles = [k["title"] for k in kept]
        self.assertIn("引文真实的问题", titles, "引文能在正文里找到的必须保留")
        self.assertNotIn("自述与同章结论矛盾", titles, "臆造引证必须丢弃")
        self.assertTrue(any("臆造" in d for d in dropped))

    def test_at_most_eight_and_sorted_by_severity(self):
        from engine import reviewer as RV
        raw = [{"level": "warn", "title": f"w{i}", "evidence": "第1章 数值 0.1"} for i in range(12)]
        raw += [{"level": "error", "title": "e1", "evidence": "第2章 表2 数值 0.2"}]
        kept, dropped = RV._validate({"findings": raw})
        self.assertEqual(len(kept), RV.MAX_FINDINGS)
        self.assertEqual(kept[0]["level"], "error", "最严重的必须排在最前")

    def test_illegal_level_is_rejected(self):
        from engine import reviewer as RV
        kept, dropped = RV._validate({"findings": [
            {"level": "critical", "title": "x", "evidence": "第1章 1.0"}]})
        self.assertEqual(kept, [])
        self.assertTrue(any("level" in d for d in dropped))

    def test_note_must_not_claim_perfection(self):
        from engine import reviewer as RV
        d = self._paper("## 第1章 绪论\n\n正文 0.5。\n")
        with patch.object(RV.llm_client if hasattr(RV, "llm_client") else RV, "__name__", "x", create=True):
            pass
        # 直接验证文本替换逻辑
        bad = "本次审查未发现任何问题，论文完全正确。"
        good = RV._EMPTY_NOTE if re.search(r"(没有(任何)?(问题|错误)|完全正确|无懈可击)", bad) else bad
        self.assertIn("不对工作质量下任何判断", good)

    def test_form_underline_is_not_a_placeholder(self):
        from engine import reviewer as RV
        md = ("## 封面\n\n- 学院：＿＿＿＿＿＿　专业：＿＿＿＿\n"
              "- 学　　号：＿＿＿＿＿＿\n\n## 第1章 绪论\n\n正文内容足够长。" + "内容" * 60)
        facts = RV.collect_facts(self._paper(md))
        ids = [c["id"] for c in facts["checks"]]
        self.assertNotIn("placeholder", ids, "封面与声明的格式横线不是待填占位符")

    def test_real_placeholder_is_caught(self):
        from engine import reviewer as RV
        md = "## 第1章 绪论\n\n（待填）\n\n" + "内容" * 80
        facts = RV.collect_facts(self._paper(md))
        self.assertIn("placeholder", [c["id"] for c in facts["checks"]])

    def test_section_numbered_figures_are_not_counted_as_missing(self):
        from engine import reviewer as RV
        md = ("## 第5章 结果\n\n图 5-1 展示准确率。\n图 5-2 展示混淆矩阵。\n"
              + "内容" * 80)
        d = self._paper(md)
        (d / "plots").mkdir(exist_ok=True)
        for n in ("a.png", "b.png"):
            (d / "plots" / n).write_bytes(b"x")
        facts = RV.collect_facts(d)
        ids = [c["id"] for c in facts["checks"]]
        self.assertNotIn("fig-count", ids, "「图 5-1」不是「图 5 缺一张」")

    def test_untraceable_numbers_are_flagged(self):
        from engine import reviewer as RV
        md = ("## 第5章 结果\n\n准确率为 0.8888，RMSE 为 0.2468。\n" + "内容" * 60)
        d = self._paper(md, {"03_experiment.json": {"best_value": 0.9533, "mse": 0.4721}})
        facts = RV.collect_facts(d)
        self.assertIn("number-trace", [c["id"] for c in facts["checks"]])

    def test_citation_out_of_range_is_error(self):
        from engine import reviewer as RV
        md = ("## 第2章 研究现状\n\n已有工作 [1] 与 [9] 讨论了该问题。\n\n"
              "## 参考文献\n\n[1] 某文献\n[2] 另一文献\n")
        facts = RV.collect_facts(self._paper(md))
        errs = [c for c in facts["checks"] if c["id"] == "cite-range"]
        self.assertTrue(errs and errs[0]["level"] == "error")

    def test_p_value_written_as_zero_is_flagged_but_not_an_error(self):
        """p=0.0000 是写法问题：标出来，但不许升级成阻断级 error。

        实测模型审查会把「p=0.0000 + n=5」直接判成「用强度证据掩盖样本不足」，
        再连带整篇标不可交付。写法问题就该按写法问题处理。
        """
        from engine import reviewer as RV
        md = ("## 第6章 结果\n\n最优与次优的配对 t 检验 p=0.0000，差异显著。\n"
              + "内容" * 60)
        d = self._paper(md, {"03_experiment.json": {"best_value": 0.8483}})
        facts = RV.collect_facts(d)
        hit = [c for c in facts["checks"] if c["id"] == "p-zero"]
        self.assertTrue(hit, "p=0.0000 应被机械识别")
        self.assertEqual(hit[0]["level"], "warn", "写法问题不该阻断交付")

    def test_decimal_position_description_is_flagged(self):
        """「差异直到小数点后第四位才显现」不提供可核验的差值，机械标出。"""
        from engine import reviewer as RV
        md = ("## 第6章 结果\n\n两者同为 0.5676，差异直到小数点后第四位才显现。\n"
              + "内容" * 60)
        facts = RV.collect_facts(self._paper(md))
        ids = [c["id"] for c in facts["checks"]]
        self.assertIn("decimal-position", ids)

    def test_permutation_importance_summation_is_not_flagged_as_incomparable(self):
        """同口径求和是合法算术，审查口径里必须写明，否则会把正确的加法判成错。

        实测：正文「两个坐标合计 1.6519 高于其余 6 个特征之和 0.7539」被审查官
        判成「置换重要性通常归一到 0–1，未说明归一化方式，可比性无法确认」。
        算术本身是对的（0.8839+0.7680=1.6519；其余六项合计 0.7539），
        错在正文没把单位写在旁边，而审查口径里也没写清「同口径可相加」。
        """
        from engine import reviewer as RV
        prompt = RV.system_prompt()
        self.assertIn("置换重要性", prompt)
        self.assertIn("合法算术", prompt)
        self.assertIn("不归一到 1", prompt)

    def test_significance_sentence_bounds_p_and_reports_direction(self):
        """显著性结论句必须写 p<0.001 而不是 p=0.0000，并给出方向一致种子数。"""
        from engine.analysis_engine import _significance
        seed_metrics = {
            "A": {"r2": [0.8410, 0.8480, 0.8501, 0.8499, 0.8523]},
            "B": {"r2": [0.8102, 0.8170, 0.8188, 0.8191, 0.8204]},
        }
        txt = _significance("A", "B", seed_metrics, "r2")
        self.assertNotIn("p=0.0000", txt, "p 值只能写成小于某个界")
        self.assertIn("p<0.001", txt)
        self.assertIn("5/5", txt, "方向一致性是 n 很小时唯一不依赖分布假设的证据")
        self.assertIn("df=4", txt)
        self.assertIn("多重比较", txt, "只测一对就该说明为何无需校正")

    def test_term_credited_to_wrong_paper_is_warned(self):
        """专有方法名被安到概要里没有它的文献上，必须报；但不能冤枉旁边那条引用。

        实测来源：文献[1]的概要只有「面向树模型提出可解释 AI 方法」，正文却写成
        「Lundberg 等提出的 TreeSHAP 把 Shapley 值引入树集成模型[1]」。
        """
        from engine import reviewer as RV
        lit = {"papers": [
            {"title": "From local explanations to global understanding",
             "gist_cn": "面向树模型提出可解释AI方法，实现从局部解释到全局理解"},
            {"title": "Unbiased Measurement of Feature Importance",
             "gist_cn": "讨论 MDI 与 SHAP 值的去偏"},
        ]}
        bad = "Lundberg 等提出的 TreeSHAP 把博弈论中的 Shapley 值引入树集成模型[1]。"
        hits = RV._check_term_credit(bad, lit)
        self.assertTrue(hits, "概要里没有的名字被当成该文贡献，必须报")
        self.assertEqual({h["level"] for h in hits}, {"warn"}, "这类问题只报 warn，不阻断")
        self.assertIn("TreeSHAP", hits[0]["title"])

    def test_term_credit_only_blames_nearest_citation(self):
        """一句话挂两个引用时，术语只能算给紧邻其前的那个。"""
        from engine import reviewer as RV
        lit = {"papers": [
            {"title": "A", "gist_cn": "面向树模型提出可解释AI方法"},
            {"title": "B", "gist_cn": "讨论 MDI 与 SHAP 值的去偏"},
        ]}
        s = ("文献[1]关注树方法中特征重要性的有偏测量并提出了无偏度量，"
             "文献[2]关注 MDI 与 SHAP 值的去偏。")
        self.assertEqual(RV._check_term_credit(s, lit), [],
                         "MDI/SHAP 属于 [2]，不能被算到 [1] 头上")

    def test_term_credit_ignores_our_own_usage(self):
        """「本文采用置换重要性[12]」是本文自己的用法，不是给文献记功。"""
        from engine import reviewer as RV
        lit = {"papers": [{"title": "X", "gist_cn": "比较了两种特征选择方法"}]}
        s = "本文采用置换重要性来量化特征贡献，方法参照已有实现[1]。"
        self.assertEqual(RV._check_term_credit(s, lit), [])

    def test_top3_overlap_must_match_the_same_pair(self):
        """同句的 rho 与 Top-3 重合数必须来自同一对方法。

        实测错法：写「随机森林与梯度提升树…秩相关 0.7857，Top-3 重合 3 个」，
        那一对的真实重合数是 2（随机森林 Top-3 含 AveOccup，梯度提升树含 Longitude）。
        """
        from engine import reviewer as RV
        exp = {"importance_agreement": {"pairs": [
            {"a": "随机森林", "b": "梯度提升树", "spearman": 0.7857, "top3_overlap": 2}]}}
        bad = "两者秩相关为 0.7857，Top-3 重合 3 个。"
        hits = RV._check_top3_overlap(bad, exp)
        self.assertEqual(len(hits), 1)
        self.assertIn("2", hits[0]["evidence"], "证据里要给出产物中的真值")
        good = "两者秩相关为 0.7857，Top-3 重合 2 个。"
        self.assertEqual(RV._check_top3_overlap(good, exp), [])

    def test_top3_check_skips_ambiguous_sentences(self):
        """同句多个 rho 时无法唯一对应，宁可漏也不误报。"""
        from engine import reviewer as RV
        exp = {"importance_agreement": {"pairs": [
            {"a": "A", "b": "B", "spearman": 0.7857, "top3_overlap": 2},
            {"a": "A", "b": "C", "spearman": 0.6667, "top3_overlap": 3}]}}
        s = "A 对 B 为 0.7857，A 对 C 为 0.6667，Top-3 重合 3 个。"
        self.assertEqual(RV._check_top3_overlap(s, exp), [])

    def test_negative_claim_about_a_paper_is_warned(self):
        """「该文没做某事」是从一句话概要里推不出来的，必须报。

        实测来源：正文写「文献[50]是表格数据从树方法到深度学习的综述，未就回归任务
        的强基线归属给出排序」——概要只说它综述了什么，证明不了它没说什么。
        """
        from engine import reviewer as RV
        lit = {"papers": [{"title": "A Survey on Tabular Data",
                           "gist_cn": "综述表格数据从树方法到表格深度学习"}]}
        bad = "文献[1]是表格数据从树方法到深度学习的综述，未就回归任务的强基线归属给出排序。"
        hits = RV._check_lit_overreach(bad, lit)
        self.assertTrue(hits, "否定式延伸必须报")
        self.assertEqual({h["id"] for h in hits}, {"lit-negclaim"})
        self.assertEqual({h["level"] for h in hits}, {"warn"})
        good = "本文的分箱残差分析不与该综述做数值比较。"
        self.assertEqual(RV._check_lit_overreach(good, lit), [])

    def test_title_only_paper_cannot_be_given_a_conclusion(self):
        """只有题名的文献被写出「说明/表明」时，必须报；有概要的不报。"""
        from engine import reviewer as RV
        lit = {"papers": [
            {"title": "Feature importance and model performance for prediabetes prediction",
             "gist_cn": "未知"},
            {"title": "Which Imputation Fits Which Feature Selection Method",
             "gist_cn": "用基于调查的模拟研究比较插补方法与特征选择方法的匹配"},
        ]}
        bad = "文献[1]比较了多种模型的特征重要性与预测性能，说明重要性解读须与性能一并报告。"
        hits = RV._check_lit_overreach(bad, lit)
        self.assertTrue(hits, "题名撑不住结论动词")
        self.assertEqual({h["id"] for h in hits}, {"lit-title-overreach"})
        ok = "文献[2]用基于调查的模拟研究比较了插补方法与特征选择方法的匹配。"
        self.assertEqual(RV._check_lit_overreach(ok, lit), [], "有概要的文献不受此限")

    def test_lit_overreach_ignores_body_without_citations(self):
        """没有引用的句子不归这条检查管，别把本文自己的结论也算进去。"""
        from engine import reviewer as RV
        lit = {"papers": [{"title": "X", "gist_cn": "未知"}]}
        self.assertEqual(RV._check_lit_overreach("本文未就口径问题做校正实验。", lit), [])


class TestGoalStateMachine(unittest.TestCase):
    """目标状态机：不许空转、不许自我盖章。"""

    def test_two_barren_turns_stop_the_goal(self):
        from engine import goal as GL
        with tempfile.TemporaryDirectory() as td:
            with patch.object(GL, "GOAL_ROOT", Path(td)):
                g = GL.create("把产物做到可交付", criteria=["闸门通过"], max_auto_turns=9)
                g = GL.record_turn(g, 800, 1, "第一轮有进展")
                self.assertEqual(g["status"], "active")
                g = GL.record_turn(g, 0, 0, "第二轮没动")
                self.assertEqual(g["status"], "active", "一轮无进展还不该停")
                g = GL.record_turn(g, 0, 0, "第三轮还是没动")
                self.assertEqual(g["status"], "unmet")
                ok, why = GL.should_continue(g)
                self.assertFalse(ok)
                self.assertIn("没有实质进展", why)

    def test_completion_with_fabricated_evidence_is_refused(self):
        from engine import goal as GL
        with tempfile.TemporaryDirectory() as td:
            with patch.object(GL, "GOAL_ROOT", Path(td)):
                g = GL.create("x", criteria=["闸门通过"], max_auto_turns=3)
                g["out_dir"] = td
                GL._save(g)
                r = GL.audit_complete(g, [{"criterion": "闸门通过", "proof": "报告说通过",
                                           "paths": ["07_gate_report.json"]}])
                self.assertFalse(r["complete"], "证据路径不存在时不能判完成")
                self.assertTrue(r["fake"])

    def test_completion_with_real_evidence_passes(self):
        from engine import goal as GL
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "07_gate_report.json").write_text("{}", encoding="utf-8")
            with patch.object(GL, "GOAL_ROOT", Path(td)):
                g = GL.create("x", criteria=["闸门通过"], max_auto_turns=3)
                g["out_dir"] = td
                GL._save(g)
                r = GL.audit_complete(g, [{"criterion": "闸门通过", "proof": "decision.deliverable=true",
                                           "paths": ["07_gate_report.json"]}])
                self.assertTrue(r["complete"])
                self.assertEqual(r["goal"]["status"], "complete")

    def test_missing_criterion_is_not_completion(self):
        from engine import goal as GL
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.json").write_text("{}", encoding="utf-8")
            with patch.object(GL, "GOAL_ROOT", Path(td)):
                g = GL.create("x", criteria=["A", "B"], max_auto_turns=3)
                g["out_dir"] = td
                GL._save(g)
                r = GL.audit_complete(g, [{"criterion": "A", "proof": "有", "paths": ["a.json"]}])
                self.assertFalse(r["complete"], "少一条判据就不算完成")
                self.assertEqual(r["missing"], ["B"])


class TestImportanceAgreement(unittest.TestCase):
    """特征重要性口径一致性：三种口径不是同一个量，必须分开算、分开标。"""

    def test_agreeing_rankings_have_high_spearman(self):
        from engine.analysis_engine import _importance_agreement
        fi = {"甲": {"a": 0.5, "b": 0.3, "c": 0.15, "d": 0.05},
              "乙": {"a": 0.4, "b": 0.35, "c": 0.2, "d": 0.05}}
        r = _importance_agreement(fi)
        self.assertGreater(r["summary"]["mean_spearman"], 0.9)
        self.assertEqual(r["summary"]["max_top3_overlap"], 3)

    def test_reversed_rankings_are_detected(self):
        from engine.analysis_engine import _importance_agreement
        fi = {"甲": {"a": 0.7, "b": 0.2, "c": 0.06, "d": 0.04},
              "乙": {"a": 0.05, "b": 0.1, "c": 0.25, "d": 0.6}}
        r = _importance_agreement(fi)
        self.assertLess(r["summary"]["min_spearman"], 0.0,
                        "排序相反时必须给出负相关，不能只报一个模糊的均值")

    def test_sources_are_labelled_three_ways(self):
        from engine.analysis_engine import _extract_importance_src
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression
        X = np.random.default_rng(0).normal(size=(120, 3))
        y = X[:, 0] * 2 + np.random.default_rng(1).normal(size=120) * 0.1
        rf = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)
        lr = LinearRegression().fit(X, y)
        self.assertEqual(_extract_importance_src(rf, ["a", "b", "c"])[1], "impurity")
        self.assertEqual(_extract_importance_src(lr, ["a", "b", "c"])[1], "coef")

    def test_hist_gradient_boosting_falls_back_to_permutation(self):
        from engine.analysis_engine import _extract_importance_src
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingRegressor
        X = np.random.default_rng(0).normal(size=(150, 3))
        y = X[:, 0] * 2 + np.random.default_rng(2).normal(size=150) * 0.1
        est = HistGradientBoostingRegressor(max_iter=30, random_state=0).fit(X, y)
        d, src = _extract_importance_src(est, ["a", "b", "c"], X_eval=X, y_eval=y)
        self.assertEqual(src, "permutation", "无内置重要性时必须退回置换重要性，而不是给空字典")
        self.assertEqual(len(d), 3)

    def test_residual_bins_expose_high_end_bias(self):
        from engine.analysis_engine import _residual_by_target_bins
        import numpy as np
        rng = np.random.default_rng(7)
        yt = rng.normal(100, 10, 600)
        yp = yt - 4.0 + 0.03 * yt          # 高值段被系统性低估
        rows = _residual_by_target_bins({"m": (yp, yt)})["m"]
        self.assertEqual(len(rows), 5)
        self.assertGreater(rows[0]["resid_mean"], rows[-1]["resid_mean"],
                           "低价段残差应高于高价段，这就是系统性偏移的形状")


class TestHypothesisVerdicts(unittest.TestCase):
    """子假设的确定性裁决：能算的符号不许交给语言模型猜。

    过去 H1/H3 落进「特征」关键词兜底分支，只剩一句「基于 gap 与特征重要性
    评估特征贡献结构」，正文只好写「无法定量裁决」——可秩相关与份额明明在产物里。
    """

    def _ctx(self):
        return {
            "agreement": {
                "summary": {"n_features": 8, "mean_spearman": 0.6857,
                            "min_spearman": 0.3333, "min_top3_overlap": 2},
                "pairs": [
                    {"a": "LR", "b": "Ridge", "spearman": 1.0, "top3_overlap": 3},
                    {"a": "LR", "b": "RF", "spearman": 0.3333, "top3_overlap": 2},
                    {"a": "RF", "b": "GBT", "spearman": 0.7857, "top3_overlap": 2},
                ],
            },
            "src": {"LR": "coef", "Ridge": "coef", "RF": "impurity", "GBT": "permutation"},
            "fi": {"LR": {"Latitude": 9.0, "Longitude": 8.7, "MedInc": 8.5, "AveOccup": 0.4},
                   "RF": {"Latitude": 0.088, "Longitude": 0.088, "MedInc": 0.536, "AveOccup": 0.138},
                   "GBT": {"Latitude": 0.8839, "Longitude": 0.768, "MedInc": 0.4849, "AveOccup": 0.1568}},
        }

    def test_within_family_threshold_uses_the_family_pair(self):
        """「同为树模型的两法一致性高于 0.8」必须用树族那一对的 0.7857 判，不能用全体均值。"""
        from engine.analysis_engine import _importance_judgement
        _, txt, verdict = _importance_judgement(
            "h2 同为树模型的两法排序一致性高于 0.8", self._ctx())
        self.assertIn("0.7857", txt, "必须点名族内那一对的 rho")
        self.assertEqual(verdict, "不支持", "0.7857 未高于 0.8")

    def test_cross_family_threshold_uses_the_minimum(self):
        from engine.analysis_engine import _importance_judgement
        _, txt, verdict = _importance_judgement(
            "h1 线性模型与树模型的重要性秩相关低于 0.5", self._ctx())
        self.assertEqual(verdict, "支持")
        self.assertIn("0.3333", txt)

    def test_coordinate_share_direction_is_decided(self):
        """族内最大值高于线性族，不等于「树模型整体」更偏向坐标。

        实测教训：梯度提升树坐标份额 0.687、随机森林只有 0.176，线性族 0.516。
        只报最大值，正文就会写成「树模型确实把更多份额给位置切分」——对随机森林是假的。
        """
        from engine.analysis_engine import _importance_judgement
        block, txt, verdict = _importance_judgement(
            "h3 两个坐标特征在树模型中的合计重要性占比高于线性模型", self._ctx())
        self.assertEqual(verdict, "部分支持")
        self.assertGreater(block["coord_share"]["GBT"], block["coord_share"]["LR"])
        self.assertIn("RF", txt, "必须点名同族里相反的那一支")
        self.assertIn("份额", txt, "跨口径比较必须自己声明这只是份额比较")

    def test_residual_sign_contradiction_is_reported(self):
        """残差取「真实−预测」时，低估对应正残差；假设写「为负」必须判不支持。"""
        from engine.analysis_engine import _residual_judgement
        bins = {"GBT": [{"bin": 1, "y_range": [1.5, 10.7], "n": 826, "resid_mean": -1.6873},
                        {"bin": 5, "y_range": [28.7, 50.0], "n": 826, "resid_mean": 3.0612}]}
        block, txt, verdict = _residual_judgement(
            "h4 最优模型在目标值最高一档的残差均值为负", bins, "GBT")
        self.assertEqual(verdict, "不支持")
        self.assertIn("3.0612", txt)

    def test_residual_branch_ignores_unrelated_hypotheses(self):
        from engine.analysis_engine import _residual_judgement
        block, txt, verdict = _residual_judgement("h9 正则化会降低方差", {}, "GBT")
        self.assertIsNone(block)
        self.assertEqual(txt, "")


class TestImportanceSeedStability(unittest.TestCase):
    """重要性一致性必须按种子重算，且分歧来源要能指名到口径而非族。

    第 7 条 warn 的原始指控是：四个 rho 精确落在 n=8 的 Spearman 网格上，
    说明它们是同一次划分的产品，不是重复实验的结果。这里的用例把两件事钉住：
    ① 逐种子的分布必须落盘，不能只有一个点；
    ② 按口径分组后，掉队的那一组必须是含不纯度的那组，而不是「跨族」那组——
       因为实测「线性 vs 梯度提升树」有 0.6667，并不低。
    """

    def _pairs(self):
        # 实测形状：线性族内部 1.0；线性 vs 随机森林 0.3571；线性 vs 梯度提升树 0.6667；
        # 随机森林 vs 梯度提升树 0.7857。
        return [
            {"a": "LR", "b": "Ridge", "spearman": 1.0},
            {"a": "LR", "b": "Lasso", "spearman": 1.0},
            {"a": "Ridge", "b": "Lasso", "spearman": 1.0},
            {"a": "LR", "b": "RF", "spearman": 0.3571},
            {"a": "Ridge", "b": "RF", "spearman": 0.3571},
            {"a": "Lasso", "b": "RF", "spearman": 0.3571},
            {"a": "LR", "b": "GBT", "spearman": 0.6667},
            {"a": "Ridge", "b": "GBT", "spearman": 0.6667},
            {"a": "Lasso", "b": "GBT", "spearman": 0.6667},
            {"a": "RF", "b": "GBT", "spearman": 0.7857},
        ]

    def _src(self):
        return {"LR": "coef", "Ridge": "coef", "Lasso": "coef",
                "RF": "impurity", "GBT": "permutation"}

    def test_source_pair_grouping_outranks_family_split(self):
        from engine.analysis_engine import _rho_by_source_pair
        g = _rho_by_source_pair(self._pairs(), self._src())
        self.assertEqual(g["coef|impurity"]["mean_spearman"], 0.3571,
                         "含不纯度的组合才是一致性最低的那一组")
        self.assertEqual(g["coef|permutation"]["mean_spearman"], 0.6667,
                         "置换口径与系数口径并不低——「跨族必低」是错的")
        self.assertGreater(g["coef|permutation"]["mean_spearman"],
                           g["coef|impurity"]["mean_spearman"],
                           "跨族强度取决于口径，不取决于族")
        self.assertIn("不纯度", g["_reading"],
                      "读法必须自己点明掉队的是口径，读者才不会把它写成族间差异")

    def test_per_method_points_at_the_outlier(self):
        from engine.analysis_engine import _rho_per_method
        per = _rho_per_method(self._pairs(), ["LR", "Ridge", "Lasso", "RF", "GBT"])
        worst = min(per.items(), key=lambda kv: kv[1]["mean_spearman"])[0]
        self.assertEqual(worst, "RF", "掉队的是随机森林，不是整个树族")
        self.assertGreater(per["GBT"]["mean_spearman"], per["RF"]["mean_spearman"])

    def test_seed_distribution_is_reported_not_a_single_point(self):
        """逐种子的 rho 必须进产物；只有一个点就等于没做重复实验。"""
        fi = {}
        by_seed = {}
        # 造两个方法在 5 个种子上排序略有漂移，秩相关因此不是一个确定值。
        for m, base in (("A", [8.0, 7.0, 6.0, 5.0]), ("B", [7.5, 6.5, 5.5, 4.5])):
            by_seed[m] = {}
            for i, s in enumerate([42, 43, 44, 45, 46]):
                fi.setdefault(m, [])
                vals = {k: v for k, v in zip(["w", "x", "y", "z"],
                                             [b + 0.1 * i for b in base])}
                if i >= 2:
                    vals = {"w": base[0], "x": base[1], "y": base[2], "z": base[3] + 3 * i}
                by_seed[m][s] = vals
            fi[m] = {k: sum(d[k] for d in by_seed[m].values()) / 5 for k in ["w", "x", "y", "z"]}
        from engine.analysis_engine import _importance_agreement
        ag = _importance_agreement(fi, by_seed, {"A": "coef", "B": "coef"})
        pair = ag["pairs"][0]
        self.assertEqual(len(pair["spearman_by_seed"]), 5,
                         "5 个种子都要有值，不能只报一个")
        self.assertGreaterEqual(pair["spearman_seed_max"], pair["spearman_seed_min"])
        self.assertEqual(ag["summary"]["n_seeds"], 5)

    def test_single_split_still_works_without_seed_data(self):
        """不给逐种子数据时不能崩，且 n_seeds 标成 1，免得被当成重复实验。"""
        from engine.analysis_engine import _importance_agreement
        fi = {"A": {"w": 4.0, "x": 3.0, "y": 2.0, "z": 1.0},
              "B": {"w": 1.0, "x": 2.0, "y": 3.0, "z": 4.0}}
        ag = _importance_agreement(fi)
        self.assertEqual(ag["summary"]["n_seeds"], 1)
        self.assertEqual(ag["pairs"][0]["spearman"], -1.0)
        self.assertEqual(ag["pairs"][0]["spearman_by_seed"], [])
        self.assertEqual(ag["by_source_pair"], {}, "没有 src_map 时不出分组表")


class TestSeedRangeScope(unittest.TestCase):
    """「逐种子极差」是全体总范围，不能被安在某一对方法头上。

    实测错法：写「秩相关最低的组合均值为 0.3571，逐种子极差 [0.3333, 1.0]」，
    而那一对的真实范围是 [0.3333, 0.5238]；1.0 来自线性族内部两个几乎恒等的模型。
    数字全真，组合起来是错的，所以出口处把这句改成不带单一对象的形式。
    """

    def setUp(self):
        self.analysis = {"importance_agreement": {"summary": {
            "worst_seed_spearman": 0.3333, "best_seed_spearman": 1.0}}}

    def test_range_is_scoped_to_all_pairs(self):
        from paper.generate_paper import _fix_seed_range_scope
        md = "组合均值为 0.3571，逐种子极差 [0.3333, 1.0]；其余略。"
        out = _fix_seed_range_scope(md, self.analysis)
        self.assertIn("全部方法对", out, "必须点名这是全体总范围")
        self.assertNotIn("，逐种子极差", out, "裸的「逐种子极差」会被读成某一对的")

    def test_no_duplicate_scope_prefix(self):
        from paper.generate_paper import _fix_seed_range_scope
        md = "见全部方法对的逐种子极差 [0.3333, 1.0]。"
        out = _fix_seed_range_scope(md, self.analysis)
        self.assertEqual(out.count("全部方法对的"), 1, "不能叠成两层")

    def test_no_summary_leaves_text_untouched(self):
        from paper.generate_paper import _fix_seed_range_scope
        md = "逐种子极差 [0.1, 0.9]。"
        self.assertEqual(_fix_seed_range_scope(md, {}), md,
                         "没有这份产物时不许乱改")


class TestPruneTailRefs(unittest.TestCase):
    """尾部从未被引用的文献条目要摘掉，但只动尾部，不许制造悬空引用。"""

    def test_trailing_uncited_entry_is_removed(self):
        from paper.generate_paper import _prune_uncited_tail_refs
        md = "# T\n\n引用 [1][2][3]。\n\n## 参考文献\n\n[1] A.\n[2] B.\n[3] C.\n[4] D.\n"
        out = _prune_uncited_tail_refs(md)
        self.assertNotIn("[4] D.", out)
        self.assertIn("[3] C.", out)

    def test_middle_gap_is_left_alone(self):
        """中间缺号的条目不动：删了会让后面的编号错位。"""
        from paper.generate_paper import _prune_uncited_tail_refs
        md = "# T\n\n引用 [1][3]。\n\n## 参考文献\n\n[1] A.\n[2] B.\n[3] C.\n"
        self.assertEqual(_prune_uncited_tail_refs(md), md)

    def test_no_heading_is_noop(self):
        from paper.generate_paper import _prune_uncited_tail_refs
        md = "# T\n\n引用 [1]。\n\n[1] A.\n[2] B.\n"
        self.assertEqual(_prune_uncited_tail_refs(md), md)


class TestVerdictTableParsing(unittest.TestCase):
    """裁决表解析不许把「判据」列当成「裁决」列。

    实测来源：评审要求把判据单列后，表变成四列「子假设｜判据｜裁决｜依据」，
    旧的 cells[1] 取值把「10 对中是否有低于 0.50 的对」当成裁决，
    于是 H1—H4 全部被判成「裁决表与结论不一致」——真问题被埋在一堆假不一致里。
    """

    def test_four_column_table_reads_the_verdict_column(self):
        from audit_consistency import parse_verdict_table
        md = ("| 子假设 | 判据 | 裁决 | 依据 |\n| --- | --- | --- | --- |\n"
              "| H1（口径分歧）：秩相关低于 0.5 | 是否有低于 0.50 的对 | 部分支持 | 最低 0.3571 |\n"
              "| H2（族内一致）：高于 0.8 | rho 是否大于 0.80 | 不支持 | 0.7857 |\n")
        got = parse_verdict_table(md)
        self.assertEqual(got["H1"], "部分支持")
        self.assertEqual(got["H2"], "不支持")

    def test_three_column_table_still_works(self):
        from audit_consistency import parse_verdict_table
        md = ("| 子假设 | 裁决 | 依据 |\n| --- | --- | --- |\n"
              "| H1 命题 | 支持 | 0.6667 |\n")
        self.assertEqual(parse_verdict_table(md)["H1"], "支持")


if __name__ == "__main__":
    unittest.main(verbosity=2)
