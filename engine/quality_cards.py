#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""产出质量判据卡（Quality Cards）——服务「够不够好、够不够用」。

和零编造检查的根本区别
----------------------
零编造问「数字真不真」，代码能查；质量问「真的东西用得好不好」，是语义判断，
只能由 LLM 通读上下文得出。本模块**不做任何判断**：它把 paper_review_agent
已经给出的 LLM 质量诊断，重组成一组可审核的判据卡。

一张判据卡 = 一个质量维度 + 模型判断 + 支撑原文 + 人的反驳入口：
  dimension  质量维度（论证/证据运用/文献运用/独立见解/表达与叙事/结构完整性）
  judgment   模型的原话判断（why + how，逐字来自诊断，不改写）
  quote      支撑该判断的原文片段（确定性校验：必须逐字出现在正文）
  status     supported（有原文）/ unverifiable（无原文，需人核）
  human      留空的反驳/采纳入口；人对这张卡表态后才算审过

设计约束：
  - 不打分、不排序出「第几名」；top_actions 的 priority 是改稿顺序，不是质量分；
  - 没有 LLM 诊断产物（或 llm_available=false）时不造卡，明确标注「未运行」；
  - quote 逐字校验，编造的定位句一律剔除，这正是「LLM 幻觉可识别」的落点。

产物：<out_dir>/10_quality_cards.json + 10_quality_cards.md
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REVIEW = "06_paper/08_paper_review.json"
PAPER = "06_paper/paper_full.md"
REPORT_JSON = "10_quality_cards.json"
REPORT_MD = "10_quality_cards.md"
SCHEMA = "quality-cards/v1"

# 六个产出质量指标（定稿）。每一条都回答「够不够好、够不够用」，不是「有没有」。
#
# 字段含义：
#   question  这个指标要回答的判断问题（给人看，用来建立判断力）
#   good/bad  好与差各是什么样（人据此对比，不是打分）
#   evidence  判断要落在什么证据上
#   judge     谁来判（LLM 给出初判，人做终判）
#   keywords  给 LLM 的诊断判断贴标签用的归类线索；标签错了人能改
#
# 注意：这里没有 score / weight / grade。指标不下分数，判断权在人。
DIMENSIONS = [
    {
        "id": "Q1", "name": "论证逻辑",
        "question": "结论是不是从证据一步步推出来的？中间有没有跳步、夸大、把相关当因果？",
        "good": "每个结论都带前提和推理链；反例、边界条件有交代；不把『有关联』写成『导致』。",
        "bad": "结论突然冒出来；用一句『结果表明』跳过推理；把单次观察说成普遍规律。",
        "evidence": "结论句 + 它前面的数据/推理句；是否成对出现、是否连得上。",
        "judge": "LLM 初判推理是否成立，人对照原文确认或反驳。",
        "keywords": ["论证", "逻辑", "推理", "跳步", "结论", "因果", "推断", "夸大", "前提"],
    },
    {
        "id": "Q2", "name": "证据与方法可靠度",
        "question": "实验方法论述够不够别人照着重做？结论真的被数据支撑吗？可靠度说得清吗？",
        "good": "划分、种子、基线、超参、显著性检验交代完整；结论有对应数据；失败结果如实报。",
        "bad": "只报最好的数；方法写『用了某模型』没参数；声称显著却不给检验；负面结果藏起来。",
        "evidence": "方法章的具体设置 + 结果章的数据 + 二者是否一一对应。",
        "judge": "LLM 初判可复现性与支撑强度，人核对方法细节是否真的够重做。",
        "keywords": ["证据", "数据", "支撑", "显著性", "实验", "方差", "对照", "方法", "复现", "可靠", "种子", "超参"],
    },
    {
        "id": "Q3", "name": "文献运用",
        "question": "文献是真被用来立论、对比、定位工作，还是只是堆在综述里充数？",
        "good": "每处引用都承担作用——支撑论点、给出对比基准、或说明本文差异；有综述脉络。",
        "bad": "文献流水账，A 做了什么 B 做了什么；引用和自己的论证脱节；关键主张无出处。",
        "evidence": "引用出现的上下文句子；是否在立论/对比/讨论处被真正使用。",
        "judge": "LLM 初判引用是否被用起来，人抽查关键引用是否真支撑论点。",
        "keywords": ["文献", "引用", "综述", "相关工作", "堆砌", "立论", "脉络", "基准", "出处"],
    },
    {
        "id": "Q4", "name": "独立见解",
        "question": "这篇有没有作者自己的东西？贡献说清了没有？局限认得诚恳吗？",
        "good": "明确提出本文贡献/见解；说清与已有工作的差别；承认局限并解释影响。",
        "bad": "通篇复述别人工作；『创新点』是套话；局限一节空泛或不认。",
        "evidence": "贡献陈述 + 与已有工作的对比 + 局限讨论。",
        "judge": "LLM 初判是否真有增量，人判断这增量是否成立。",
        "keywords": ["见解", "创新", "贡献", "原创", "观点", "局限", "差别", "增量"],
    },
    {
        "id": "Q5", "name": "成文质量",
        "question": "读得下去吗？章节是不是真的承担了论证任务，还是空话套话凑篇幅？",
        "good": "每章有明确任务且完成了；段落围绕一个点；图表到位；语言准确可读。",
        "bad": "章节小结复述正文；套话和排比堆砌；图表只有图注；篇幅够但内容空。",
        "evidence": "章节展开的实质内容 + 表述质量 + 图表是否随文。",
        "judge": "LLM 初判可读性与实质密度，人通读确认。",
        "keywords": ["表述", "语言", "文字", "可读", "套话", "叙事", "篇幅", "空话", "图表", "复述"],
    },
    {
        "id": "Q6", "name": "结构与叙事",
        "question": "整体结构服不服务论证？章节顺序有没有逻辑？前后结论自不自洽？",
        "good": "章节顺序推进论证；前后呼应；术语一致；结论与裁决表一致。",
        "bad": "章节顺序混乱；前后矛盾；术语漂移；结论与正文/裁决表对不上。",
        "evidence": "章标题序列 + 跨章术语/结论的一致性。",
        "judge": "LLM 初判叙事连贯性，人核对前后是否自洽。",
        "keywords": ["章节", "结构", "小结", "目录", "组织", "缺失", "顺序", "一致", "矛盾", "呼应"],
    },
]


def _dim_of(text: str) -> str:
    for d in DIMENSIONS:
        if any(k in text for k in d["keywords"]):
            return d["name"]
    return "综合质量"


def _load_json(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def collect(out_dir: str | Path) -> dict:
    out = Path(out_dir).resolve()
    rp = out / REVIEW
    pp = out / PAPER
    review = _load_json(rp)
    md = pp.read_text(encoding="utf-8") if pp.exists() else ""

    # 没有模型诊断，或诊断明确说了网关不可用 —— 不造卡，诚实标注。
    if not review or review.get("llm_available") is False or not review.get("overall"):
        return {
            "schema": SCHEMA, "out_dir": str(out),
            "status": "not_run",
            "reason": ("未找到 LLM 诊断产物" if not review else
                       "诊断产物标记为 llm_available=false（网关不可用时的规则兜底，不含质量判断）"),
            "cards": [],
            "how_to_run": (
                "配置任意 OpenAI 兼容 API 后重跑评审：\n"
                "  python auto_research.py step eval --out <目录>\n"
                "  python agents/paper_review_agent.py <目录>/06_paper/paper_full.md "
                "--out <目录>/06_paper --verdict <目录>/06_paper/07_eval_verdict.json\n"
                "  python auto_research.py quality-cards --out <目录>"),
        }

    cards = []
    n = 0

    def add(judgment: str, quote: str, where: str, source: str):
        nonlocal n
        n += 1
        q = (quote or "").strip()
        status = "supported" if q and q in md else "unverifiable"
        cards.append({
            "id": f"Q{n:02d}",
            "dimension": _dim_of(judgment),
            "judgment": judgment[:500],
            "quote": q[:300],
            "where": where,
            "status": status,
            "source": source,       # 判断来自诊断的哪个字段，可回溯
            "human": {"stance": "", "note": ""},  # 采纳 / 驳回 / 存疑，由人填
        })

    for ch in review.get("chapters") or []:
        where = ch.get("chapter") or ""
        for pr in ch.get("problems") or []:
            why = str(pr.get("why") or "").strip()
            how = str(pr.get("how") or "").strip()
            judgment = "问题：" + why + ("；改法：" + how if how else "")
            if judgment.strip("问题：；改法："):
                add(judgment, str(pr.get("quote") or ""), where, "chapters[].problems")

    for x in review.get("cross_cutting") or []:
        add("跨章节问题：" + str(x), "", "跨章节", "cross_cutting")

    for a in review.get("top_actions") or []:
        judgment = "优先动作：" + str(a.get("action") or "") + (
            "；原因：" + str(a.get("why") or "") if a.get("why") else "")
        add(judgment, "", str(a.get("where") or ""), "top_actions")

    dims = {}
    for c in cards:
        dims[c["dimension"]] = dims.get(c["dimension"], 0) + 1
    supported = sum(1 for c in cards if c["status"] == "supported")
    return {
        "schema": SCHEMA, "out_dir": str(out), "status": "ok",
        "source_review": str(rp),
        "llm_available": True,
        "summary": {
            "cards": len(cards),
            "by_dimension": dims,
            "with_original_quote": supported,
            "unverifiable": len(cards) - supported,
            "claim": "LLM 的质量判断卡；不是分数，判断权在人",
        },
        "cards": cards,
        "how_to_review": (
            "逐卡填写 human.stance（采纳/驳回/存疑）与 note。\n"
            "status=unverifiable 的卡没有原文支撑，优先让模型补 quote 或人工核对。\n"
            "填好后写回本文件即可，下一轮写作会读取 memory 里的表态。"),
        "ts": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }


def render_text(rep: dict) -> str:
    if rep.get("status") == "not_run":
        return ("产出质量判据卡：未运行\n"
                f"原因：{rep.get('reason')}\n\n{rep.get('how_to_run')}")
    s = rep["summary"]
    L = ["产出质量判据卡（%s）" % rep["schema"],
         "来源：模型通读诊断（不是代码打分）",
         "共 %d 张卡：%s" % (s["cards"], "、".join(f"{k} {v}" for k, v in s["by_dimension"].items())),
         "带原文 %d 张 / 无原文需核 %d 张" % (s["with_original_quote"], s["unverifiable"]),
         ""]
    for c in rep["cards"]:
        flag = "有原文" if c["status"] == "supported" else "无原文·需核"
        L.append("[%s] %s ｜ %s ｜ %s" % (c["id"], c["dimension"], flag, c["where"]))
        L.append("    判断：" + c["judgment"][:160])
        if c["quote"]:
            L.append("    原文：" + c["quote"][:120])
        L.append("")
    L.append(rep["how_to_review"])
    return "\n".join(L)


def save(rep: dict, out_dir: str | Path):
    out = Path(out_dir).resolve()
    (out / REPORT_JSON).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / REPORT_MD).write_text(render_text(rep), encoding="utf-8")
    return out / REPORT_JSON, out / REPORT_MD


# ---------------------------------------------------------------------------
# 调节闭环：评测不只是给人看，要能回流改下一次产出。
# ---------------------------------------------------------------------------

def _fingerprint(card: dict) -> str:
    """判断的稳定身份：用判断原文取哈希，跨运行一致。

    同一条质量判断在下一轮又出现时，能认出是同一条，不会重复记账；
    人对它驳回过一次，下次模型再提同样的判断就能被标出来。
    """
    return hashlib.sha1((card.get("judgment") or "").strip().encode("utf-8")).hexdigest()[:12]


def mark(out_dir: str | Path, card_id: str, stance: str, note: str = "") -> dict:
    """人对某张判据卡表态，把表态写成 feedback 记录（回流的第一步）。

    stance:
      accepted —— 判断成立，转成「下次写作必须做到」的约束（status=open）
      rejected —— 判断不成立，记 wontfix：下次同类判断再出现要被标记，不再当新约束
      unsure   —— 存疑，只记录不进约束

    写入两个地方：
      1) 10_quality_cards.json 的 human 栏（卡本身留痕）
      2) memory/feedback.jsonl（写作端真正会读的地方）
    """
    out = Path(out_dir).resolve()
    p = out / REPORT_JSON
    rep = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    if not rep or rep.get("status") != "ok":
        return {"ok": False, "error": "没有可用的判据卡（先跑 quality-cards 生成）"}

    card = next((c for c in rep["cards"] if c["id"] == card_id), None)
    if not card:
        return {"ok": False, "error": f"没有这张卡：{card_id}"}
    stance = (stance or "").strip().lower()
    if stance not in ("accepted", "rejected", "unsure"):
        return {"ok": False, "error": "stance 必须是 accepted / rejected / unsure"}

    card["human"] = {"stance": stance, "note": note[:300]}
    card["fingerprint"] = _fingerprint(card)
    p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    from engine import feedback as FB
    fp = card["fingerprint"]
    dim = card.get("dimension") or "综合质量"
    detail = f"[{dim}/{card_id}] {card['judgment'][:220]}"
    status = {"accepted": "open", "rejected": "wontfix", "unsure": "doing"}[stance]
    rec = FB.add(
        detail=detail,
        type="专家评审",
        severity="P1" if card.get("status") == "supported" else "P2",
        stage="quality_card",
        run_dir=str(out),
        evidence=(note or card.get("quote") or "")[:200],
        action=f"fingerprint={fp}; dimension={dim}; card={card_id}",
        status=status,
        source="quality_card_human",
        provenance="human",          # 人的表态权重最高，优先于模型初判
        confidence="high",
    )
    return {"ok": True, "card": card_id, "stance": stance,
            "fingerprint": fp, "ledger_status": status, "ts": rec.get("ts")}


def constraints() -> dict:
    """读人已表态的判据卡，产出给下一轮写作的调节信号。

    写作端据此知道：哪些问题必须规避（accepted）、哪些判断被驳回别再当新约束、
    哪些被驳回的判断又被模型重复提出（该提醒人：模型没学到教训）。
    """
    from engine import feedback as FB
    rows = [r for r in FB.load() if r.get("source") == "quality_card_human"]
    must_do, rejected, repeated = [], [], []
    seen_fp = {}
    for r in rows:
        act = r.get("action") or ""
        m = re.search(r"fingerprint=([0-9a-f]+)", act)
        fp = m.group(1) if m else ""
        item = {"fingerprint": fp, "detail": r.get("detail"),
                "type": r.get("type"), "note": r.get("evidence")}
        seen_fp[fp] = item
        if r.get("status") == "open":
            must_do.append(item)
        elif r.get("status") == "wontfix":
            rejected.append(item)
    # 当前生效的判据卡里，有没有命中被驳回过的判断
    for out in Path().glob("out_*"):
        p = out / REPORT_JSON
        if not p.exists():
            continue
        try:
            rep = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for c in rep.get("cards") or []:
            fp = _fingerprint(c)
            if fp in {x["fingerprint"] for x in rejected if x["fingerprint"]}:
                repeated.append({"struck": fp, "card": c.get("id"),
                                 "where": c.get("where"), "judgment": c.get("judgment")})
    return {
        "schema": "quality-constraints/v1",
        "must_do": must_do,          # 写作前必须规避/做到
        "rejected": rejected,        # 人驳回过的判断
        "repeated_after_reject": repeated,  # 驳回后模型又提，闭环没学到
        "counts": {"must_do": len(must_do), "rejected": len(rejected),
                   "repeated": len(repeated)},
    }


def validate(before_dir: str | Path, after_dir: str | Path) -> dict:
    """对比调节前后两轮判据卡，验证「产出是否真的变好」。

    只看两个客观量：
      - 被采纳的判断，在下一代卡里是否还命中（fingerprint 复现 = 没改进）
      - 整体判据卡数量与被标记 unverifiable 的比例变化
    这里依然不打分，只报告事实，判断权在人。
    """
    def load(d):
        p = Path(d).resolve() / REPORT_JSON
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    b, a = load(before_dir), load(after_dir)
    if not b or not a or b.get("status") != "ok" or a.get("status") != "ok":
        return {"ok": False, "error": "两轮都需要有可用的判据卡"}
    b_fps = {_fingerprint(c) for c in b["cards"]}
    a_fps = {_fingerprint(c) for c in a["cards"]}
    adopted = {c["fingerprint"] for c in b["cards"] if c.get("human", {}).get("stance") == "accepted"
               and c.get("fingerprint")}
    still = sorted(adopted & a_fps)
    resolved = sorted(adopted - a_fps)
    return {
        "ok": True, "schema": "quality-validate/v1",
        "adopted_issues": len(adopted),
        "resolved_in_next": len(resolved),        # 采纳的问题在下一代消失 = 改好了
        "still_present": len(still),              # 还在 = 没改掉
        "unverifiable_before": b["summary"].get("unverifiable"),
        "unverifiable_after": a["summary"].get("unverifiable"),
        "cards_before": b["summary"].get("cards"),
        "cards_after": a["summary"].get("cards"),
        "claim": "事实对比，不是质量分；采纳问题是否消失由人判断意义",
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("用法:")
        print("  python engine/quality_cards.py <out_dir> [--write]")
        print("  python engine/quality_cards.py --mark <out_dir> <卡号> accepted|rejected|unsure [--note 说明]")
        print("  python engine/quality_cards.py --constraints")
        print("  python engine/quality_cards.py --validate <before_dir> <after_dir>")
        return 2
    if argv[0] == "--mark" and len(argv) >= 4:
        note = ""
        if "--note" in argv:
            i = argv.index("--note")
            note = " ".join(argv[i + 1:])
        print(json.dumps(mark(argv[1], argv[2], argv[3], note), ensure_ascii=False, indent=2))
        return 0
    if argv[0] == "--constraints":
        print(json.dumps(constraints(), ensure_ascii=False, indent=2))
        return 0
    if argv[0] == "--validate" and len(argv) >= 3:
        print(json.dumps(validate(argv[1], argv[2]), ensure_ascii=False, indent=2))
        return 0
    out = Path(argv[0])
    rep = collect(out)
    print(render_text(rep))
    if "--write" in argv and rep.get("status") == "ok":
        j, m = save(rep, out)
        print(f"\n已写入 {j}\n已写入 {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
