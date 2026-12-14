#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""论断—证据地图（Claim-Evidence Map）——面向「产出够不够好、够不够用」。

与合规检查的区别：
  合规检查问「有没有出错」，本模块问「每条核心结论靠什么支撑」。
  它不打分、不判好坏，只把每条论断的证据链摆出来，让人一眼判断。

设计约束（审指标三问法）：
  可溯源：每条论断都带原文位置（章节 + 句序 + 原文摘录），证据标出取自哪个产物字段；
  可区分：拿掉实验产物后，所有「实验支撑」的论断自动降级为「无实验支撑」；
  可复核：纯确定性抽取 + 数值比对，同输入同输出，无 LLM 参与。

一张论断卡包含：
  claim      论断原文 + 位置
  numbers    句内数字，逐个标能否追回实验产物
  citations  句内引用编号，逐个标是否在文献池内
  support    证据形态：实验数字 / 文献引用 / 实验+文献 / 无可见支撑
  verdict_by_human 留空——判断权交给人，系统绝不替人下结论

产物：<out_dir>/09_claim_map.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import evidence_metrics as EM  # noqa: E402

REPORT_FILE = "09_claim_map.json"
SCHEMA = "claim-map/v1"

# 结论句的语言信号：命中才进地图，避免把方法描述、图注都算成论断。
CLAIM_MARKERS = [
    "表明", "显示", "说明", "证实", "揭示", "发现", "证明", "意味着", "指出",
    "优于", "高于", "低于", "显著", "不显著", "最优", "最佳",
    "位居首位", "垫底", "主导", "归因于", "反映出", "提示", "支持", "不支持",
    "因此", "综上", "得出",
]
# 结果型论断：声称「做出了什么结果」，必须拿证据；其余（问题陈述/机制解释/
# 假设提出/章节过渡）是研究陈述，本来就不带数字，不能算「无支撑」。
RESULT_MARKERS = [
    "结果显示", "实验结果显示", "表明", "证实", "揭示", "发现", "得出",
    "优于", "高于", "低于", "显著", "不显著", "最优", "最佳", "位居首位",
    "垫底", "为", "识别出", "达到", "录得", "相差", "占据",
]
STATEMENT_MARKERS = [
    "本文聚焦", "本文提出三个", "假定", "尚缺乏", "Questions", "问题：",
    "本章", "本节", "将在后续", "如下", "组织结构", "定义为", "指的是",
    "假设空间", "决策边界",
]
# 过短、纯目录、纯图注不算论断
_MIN_LEN = 18


def _load(out: Path, rel: str):
    return EM._load_text(out, rel)


def _split_sentences(md: str):
    """按中文句末标点切句，保留章节归属。返回 [(chapter, sent), ...]。"""
    chapter = "（未分章）"
    rows = []
    for line in md.splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"^#{1,6}\s+(.+)$", s)
        if m:
            chapter = m.group(1).strip()
            continue
        if s.startswith(">") or s.startswith("|") or s.startswith("- "):
            continue  # 引文、表格、列表项不是论断句
        for part in re.split(r"(?<=[。；！？])", s):
            p = part.strip()
            if len(p) >= _MIN_LEN:
                rows.append((chapter, p))
    return rows


def _is_claim(sent: str) -> bool:
    return any(k in sent for k in CLAIM_MARKERS)


def _numbers_in(sent: str):
    """抽句内 0~1 的四位小数，排除 DOI/arXiv/年份编号。"""
    cands = re.findall(r"(?<!\d)(0\.\d{3,})(?!\d)", sent)
    cands += [m.group(1) for m in re.finditer(r"p\s*[=＝]\s*(0?\.\d+)", sent, re.I)]
    out = []
    for s in cands:
        if re.match(r"^(10\.\d+|20\d{2}\.\d+)$", s):
            continue
        try:
            out.append((s, float(s)))
        except ValueError:
            pass
    return out


def _citations_in(sent: str):
    return sorted({int(m.group(1)) for m in re.finditer(r"\[(\d+)\]", sent)})


def _support_kind(nums: list, cits: list, pool_size: int) -> str:
    has_exp = any(n["in_experiment"] for n in nums)
    has_lit = bool(cits) and all(1 <= i <= pool_size for i in cits)
    if has_exp and has_lit:
        return "实验数字+文献"
    if has_exp:
        return "实验数字"
    if has_lit:
        return "文献引用"
    return "无可见支撑"


def collect(out_dir: str | Path) -> dict:
    out = Path(out_dir).resolve()
    md, pm = EM._load_text(out, "06_paper/paper_full.md")
    exp, pe = EM._load_json(out, "03_experiment.json")
    lit, pl = EM._load_json(out, "01_literature.json")

    if md is None:
        return {"schema": SCHEMA, "out_dir": str(out), "error": "缺 paper_full.md",
                "cards": [], "summary": {}}

    pool = []
    if exp is not None:
        EM._nums(exp, pool)
    papers = (lit.get("papers") or []) if isinstance(lit, dict) else []
    pool_size = len(papers)

    seen = set()
    cards = []
    for chapter, sent in _split_sentences(md):
        if not _is_claim(sent) or sent in seen:
            continue
        seen.add(sent)
        nums = []
        for s, v in _numbers_in(sent):
            nums.append({"value": s, "in_experiment": EM._near(v, pool) if pool else False})
        cits = _citations_in(sent)
        cit_cards = []
        for i in cits:
            entry = papers[i - 1] if 1 <= i <= pool_size else None
            cit_cards.append({
                "index": i,
                "in_pool": entry is not None,
                "title": (entry.get("title") or "")[:120] if isinstance(entry, dict) else "",
            })
        # 只有结果型论断才需要证据；研究陈述单列，不进支撑率分母。
        is_statement = any(k in sent for k in STATEMENT_MARKERS)
        is_result = (not is_statement) and any(k in sent for k in RESULT_MARKERS)
        kind = "研究陈述" if is_statement else (
            _support_kind(nums, cits, pool_size) if is_result else "待判定"
        )
        cards.append({
            "id": f"C{len(cards) + 1:02d}",
            "chapter": chapter,
            "quote": sent[:300],
            "kind": "statement" if is_statement else ("result" if is_result else "other"),
            "numbers": nums,
            "citations": cit_cards,
            "support": kind,
            "provenance": {"paper": pm, "experiment": pe, "literature": pl},
            "verdict_by_human": "",  # 判断权留给人，系统不填
        })

    kinds = {}
    for c in cards:
        kinds[c["support"]] = kinds.get(c["support"], 0) + 1
    total = len(cards)
    result_cards = [c for c in cards if c["kind"] == "result"]
    bare = sum(1 for c in result_cards if c["support"] == "无可见支撑")
    return {
        "schema": SCHEMA,
        "out_dir": str(out),
        "summary": {
            "claims": total,
            "result_claims": len(result_cards),
            "by_support": kinds,
            "unsupported_result_ratio": round(bare / len(result_cards), 4) if result_cards else None,
            "unsupported_results": [c["id"] for c in result_cards if c["support"] == "无可见支撑"],
            "claim": "结果型论断的证据形态分布，供人判断是否够用；不是质量分",
        },
        "cards": cards,
        "three_questions": {
            "traceable": "每条论断带 chapter + quote + provenance 三处来源",
            "discriminative": "删掉 03_experiment.json 后所有实验支撑自动降级",
            "reproducible": "纯确定性抽取，无 LLM、无随机性",
        },
    }


def render_text(rep: dict) -> str:
    if rep.get("error"):
        return f"论断地图失败：{rep['error']}"
    s = rep["summary"]
    lines = [
        "论断—证据地图（%s）" % rep["schema"],
        "目录：%s" % rep["out_dir"],
        "",
        "共 %d 条论断，其中结果型 %d 条：%s" % (
            s["claims"], s.get("result_claims", 0),
            "，".join(f"{k} {v}" for k, v in s["by_support"].items())),
        "结果型论断中无可见支撑 %s 条（只作提示，不作判决）" % s.get("unsupported_result_ratio"),
        "",
    ]
    for c in rep["cards"]:
        nums = "、".join(f"{n['value']}{'✓' if n['in_experiment'] else '✗'}" for n in c["numbers"]) or "—"
        cits = "、".join(str(x["index"]) for x in c["citations"]) or "—"
        lines.append(f"[{c['id']}] {c['support']} | {c['chapter']}")
        lines.append(f"    数字：{nums}  引用：{cits}")
        lines.append(f"    论断：{c['quote'][:120]}")
    lines.append("")
    lines.append("注意：本表只摆证据，不判好坏。请逐条填写 verdict_by_human。")
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("用法: python engine/claim_map.py <out_dir> [--write]")
        return 2
    out = Path(argv[0])
    rep = collect(out)
    print(render_text(rep))
    if "--write" in argv:
        p = out / REPORT_FILE
        p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
