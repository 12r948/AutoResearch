#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""证据层指标卡（实证型论文 · 第 1 块）——只回答一个问题：

论文里写出来的数字和引用，能不能一路点回原始产物？

设计约束（对应「审指标三问法」）：
  可溯源：每张卡必须写 provenance（哪个文件的哪个字段），报告里带 source_path；
  可区分：确定性规则，模板骨架稿必然大面积 missing，真实成稿能过；
  可复核：纯 Python 正则 + 数值比对，不用 LLM、不打分、同输入同输出。

本模块不判「论文好不好」，只查证据链是否闭合。质量判断留给人。

产物：<out_dir>/08_evidence_metrics.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORT_FILE = "08_evidence_metrics.json"
SCHEMA = "evidence-metrics/v1"

# 指标卡目录：新增指标必须同时给出 source 与算法，否则不许进表。
CATALOG = [
    {"id": "E01", "name": "模型参与写作", "stage": "write",
     "source": "06_paper/WRITE_STATUS.json", "field": "llm_written",
     "rule": "llm_written is not False；llm_sections 非空",
     "why": "模型没参与时产出的是模板骨架，数字与引用都无从谈起",
     "kind": "gate"},
    {"id": "E02", "name": "正文数字可溯源", "stage": "write",
     "source": "06_paper/paper_full.md + 03_experiment.json", "field": "metrics / seed_variance / significance / confusion_matrix / per_class / feature_importance",
     "rule": "正文四位小数及 p 值，按 1e-3~1e-4 精度能在实验产物中找到同源值",
     "why": "数字若追不回实验产物，就是幻觉或手写编造",
     "kind": "ratio"},
    {"id": "E03", "name": "引用编号有效", "stage": "write",
     "source": "06_paper/paper_full.md + 01_literature.json", "field": "papers[].id",
     "rule": "正文 [n] 编号落在文献池 1..N 内，且对应条目有非空 id/title",
     "why": "引用越界或指向空条目，说明文献没真正落地",
     "kind": "ratio"},
    {"id": "E04", "name": "图表引用有实物", "stage": "write",
     "source": "06_paper/paper_full.md + plots/", "field": "03_experiment.json.plots[].path",
     "rule": "正文提到的『图 X』/plots 文件名在实验产物里存在对应图片",
     "why": "只有图注没有图，是模板稿的典型特征",
     "kind": "ratio"},
    {"id": "E05", "name": "无模板占位残留", "stage": "write",
     "source": "06_paper/paper_full.md", "field": "全文",
     "rule": "不出现（待填/待补/此处须/请据实/请套用）等模板提示语",
     "why": "残留提示语说明未经人工整理，不是可提交稿",
     "kind": "gate"},
]


def _load_json(out: Path, rel: str):
    p = out / rel
    if not p.exists():
        return None, str(p)
    try:
        return json.loads(p.read_text(encoding="utf-8")), str(p)
    except Exception:
        return None, str(p)


def _load_text(out: Path, rel: str):
    p = out / rel
    if not p.exists():
        return None, str(p)
    try:
        return p.read_text(encoding="utf-8"), str(p)
    except Exception:
        return None, str(p)


def _nums(obj, acc):
    """递归收集实验产物里的所有浮点数（保留原始精度）。

    数值字段和中文叙述里的数字都要收（如 significance="…p=0.0705…"），
    否则会把真实但写在句子里的数字误报成幻觉。
    """
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        acc.append(float(obj))
    elif isinstance(obj, str):
        for s in re.findall(r"(?<!\d)\d+\.\d+(?!\d)", obj):
            try:
                acc.append(float(s))
            except ValueError:
                pass
    elif isinstance(obj, dict):
        for v in obj.values():
            _nums(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _nums(v, acc)


def _near(val: float, pool) -> bool:
    """数值比对：绝对误差 < 5e-4 视为同源（正文一般四舍五入到四位）。

    支持三类来源：
      1) 直接命中实验产物里的数；
      2) 两数之差（如 0.8295-0.8197=0.0098，正文写作「相差 0.0098」）；
      3) 两数之和（占比互补等）。
    派生值必须能由池内数字算出，否则仍算未溯源。
    """
    tol = 5e-4
    for p in pool:
        if abs(val - p) <= tol:
            return True
    n = len(pool)
    if n > 2000:  # 防止大池 O(n^2) 拖慢
        sample = pool[:2000]
    else:
        sample = pool
    for i, a in enumerate(sample):
        for b in sample[i + 1:]:
            if abs(val - (a - b)) <= tol or abs(val - (a + b)) <= tol:
                return True
    return False


_PLACEHOLDERS = ["待填", "待补", "此处须", "请据实", "请套用", "提示语", "TODO", "TBD"]


def _card(meta: dict, status: str, value, detail: str, sources: list) -> dict:
    return {
        "id": meta["id"], "name": meta["name"], "stage": meta["stage"],
        "status": status, "value": value, "detail": detail[:400],
        "source": meta["source"], "source_paths": sources,
        "rule": meta["rule"], "why": meta["why"], "kind": meta["kind"],
        "provenance": "deterministic-rule", "confidence": "high",
    }


def _e01(out: Path, meta: dict) -> dict:
    d, p = _load_json(out, "06_paper/WRITE_STATUS.json")
    if d is None:
        return _card(meta, "unknown", None, "找不到写作状态产物", [p])
    w = d.get("llm_written")
    secs = d.get("llm_sections") or []
    ok = (w is not False) and bool(secs)
    return _card(meta, "pass" if ok else "fail",
                 {"llm_written": w, "llm_sections": len(secs)},
                 f"llm_written={w}, llm_sections={len(secs)}", [p])


def _e02(out: Path, meta: dict) -> dict:
    md, pm = _load_text(out, "06_paper/paper_full.md")
    exp, pe = _load_json(out, "03_experiment.json")
    if md is None or exp is None:
        return _card(meta, "unknown", None, "缺正文或实验产物", [pm, pe])
    pool = []
    _nums(exp, pool)
    # 正文数字：四位小数、p 值、整数百分比
    # 只统计 0~1 的四位小数：准确率/std/p 值/特征权重都在此区间。
    # DOI（10.xxxx）、arXiv（YYYY.NNNNN）、卷期、电话号等大数天然被排除。
    cands = re.findall(r"(?<!\d)(0\.\d{3,})(?!\d)", md)
    cands += [m.group(1) for m in re.finditer(r"p\s*[=＝]\s*(0?\.\d+)", md, re.I)]
    vals = []
    for s in cands:
        try:
            vals.append((s, float(s)))
        except ValueError:
            pass
    if not vals:
        return _card(meta, "fail", {"total": 0}, "正文未出现可核验的四位小数", [pm, pe])
    missing = [(s, v) for s, v in vals if not _near(v, pool)]
    ratio = 1.0 - len(missing) / len(vals)
    sample = "、".join(s for s, _ in missing[:8]) or "无"
    return _card(meta, "pass" if not missing else "fail",
                 {"total": len(vals), "traceable": len(vals) - len(missing), "ratio": round(ratio, 4)},
                 f"未溯源 {len(missing)}/{len(vals)}：{sample}", [pm, pe])


def _e03(out: Path, meta: dict) -> dict:
    md, pm = _load_text(out, "06_paper/paper_full.md")
    lit, pl = _load_json(out, "01_literature.json")
    if md is None or lit is None:
        return _card(meta, "unknown", None, "缺正文或文献池", [pm, pl])
    papers = lit.get("papers") or [] if isinstance(lit, dict) else []
    n = len(papers)
    ids = set()
    for m in re.finditer(r"\[(\d+)\]", md):
        ids.add(int(m.group(1)))
    out_of_range = sorted(i for i in ids if i < 1 or i > n)
    empty_entries = []
    for i in sorted(ids):
        if 1 <= i <= n:
            e = papers[i - 1]
            if not (e.get("id") or e.get("title")):
                empty_entries.append(i)
    ok = bool(n) and not out_of_range and not empty_entries
    return _card(meta, "pass" if ok else "fail",
                 {"cited_ids": len(ids), "pool_size": n, "out_of_range": out_of_range, "empty": empty_entries},
                 f"引用编号 {len(ids)} 个，文献池 {n} 条，越界 {len(out_of_range)}，空条目 {len(empty_entries)}",
                 [pm, pl])


def _e04(out: Path, meta: dict) -> dict:
    md, pm = _load_text(out, "06_paper/paper_full.md")
    exp, pe = _load_json(out, "03_experiment.json")
    if md is None or exp is None:
        return _card(meta, "unknown", None, "缺正文或实验产物", [pm, pe])
    plots = exp.get("plots") or [] if isinstance(exp, dict) else []
    files = [p.get("file") for p in plots if isinstance(p, dict) and p.get("file")]
    # 正文提到的 .png 文件名
    mentioned = set(re.findall(r"[\w\u4e00-\u9fff-]+\.png", md))
    if not mentioned and not files:
        return _card(meta, "unknown", None, "正文与产物均未提及图片（可能本就不含图）", [pm, pe])
    missing = sorted(mentioned - set(files))
    existing = [str(out / "plots" / f) for f in files if (out / "plots" / f).exists()]
    ok = not missing and len(existing) == len(files)
    return _card(meta, "pass" if ok else "fail",
                 {"mentioned": len(mentioned), "declared": len(files), "on_disk": len(existing), "missing_in_exp": missing[:10]},
                 f"正文提到 {len(mentioned)} 张，实验声明 {len(files)} 张，磁盘实存 {len(existing)} 张",
                 [pm, pe])


def _e05(out: Path, meta: dict) -> dict:
    md, pm = _load_text(out, "06_paper/paper_full.md")
    if md is None:
        return _card(meta, "unknown", None, "缺正文", [pm])
    hits = [t for t in _PLACEHOLDERS if t in md]
    return _card(meta, "pass" if not hits else "fail",
                 {"hits": hits},
                 "无模板占位残留" if not hits else "发现模板提示语：" + "、".join(hits),
                 [pm])


_FN = {"E01": _e01, "E02": _e02, "E03": _e03, "E04": _e04, "E05": _e05}


def collect(out_dir: str | Path) -> dict:
    out = Path(out_dir).resolve()
    cards = [_FN[m["id"]](out, m) for m in CATALOG]
    counts = {}
    for c in cards:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    passed = counts.get("pass", 0)
    failed = counts.get("fail", 0)
    unknown = counts.get("unknown", 0)
    return {
        "schema": SCHEMA,
        "out_dir": str(out),
        "summary": {
            "total": len(cards), "pass": passed, "fail": failed, "unknown": unknown,
            "claim": "证据链是否闭合（不等于论文质量）",
        },
        "cards": cards,
        "three_questions": {
            "traceable": all(bool(c["source_paths"]) for c in cards),
            "discriminative": "E01/E02/E03/E04/E05 均为确定性规则，模板骨架稿必然 fail",
            "reproducible": "纯正则与数值比对，无 LLM 参与，同输入同输出",
        },
    }


def render_text(rep: dict) -> str:
    lines = [f"证据层指标报告（{rep['schema']}）", f"目录：{rep['out_dir']}", ""]
    s = rep["summary"]
    lines.append(f"通过 {s['pass']} / 失败 {s['fail']} / 未验证 {s['unknown']}（共 {s['total']} 张卡）")
    lines.append("")
    for c in rep["cards"]:
        mark = {"pass": "✓", "fail": "✗", "unknown": "?"}.get(c["status"], "-")
        lines.append(f"[{mark}] {c['id']} {c['name']}：{c['detail']}")
        lines.append(f"     来源：{c['source']}")
    lines.append("")
    lines.append("注意：本报告只查证据链是否闭合，不判断论文写得好不好。")
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("用法: python engine/evidence_metrics.py <out_dir> [--write]")
        return 2
    out = Path(argv[0])
    rep = collect(out)
    print(render_text(rep))
    if "--write" in argv:
        p = out / REPORT_FILE
        p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {p}")
    return 1 if rep["summary"]["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
