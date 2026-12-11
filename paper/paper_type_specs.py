"""论文的「类型规格」（实证型仅登记可选素材，构建路径保持独立）——把「素材 → 分章提示 → 兜底文案」声明成数据。

设计目标（可扩展性）
--------------------
新增一种论文类型，只做两件事：

1. 在 ``paper/thesis_template.py`` 的 ``PAPER_TYPES`` 里登记 ``chapters``（章节骨架）；
2. 在本文件 ``TYPE_SPECS`` 里登记一份规格：素材来源、分批写作提示、兜底文案、附加小节。

**不需要**再写新的 builder 函数——``paper/generate_paper.py`` 的
``_build_non_experimental`` 会读取本文件的规格，统一完成「读素材 → 调 LLM →
字段级兜底 → 拼装 → 收尾」全流程。

零编造约定
----------
每种类型只允许使用自己声明的素材：
- ``literature``     ：01_literature.json（题名/作者/来源/年份/链接，**无摘要无指标**）
- ``theory_spec``    ：理论研究必须提供的理论来源、命题、概念、推演路径与边界
- ``empirical_spec`` ：实证研究可选补充材料，不覆盖实验事实


模型只能在这些素材范围内写，不得引入素材外的数字、技术、实验结论。
"""
from __future__ import annotations

import re

# ── 通用零编造条款 ─────────────────────────────────────────────────────
_NO_FABRICATE_LITERATURE_PLAIN = (
    "## ⚠️ 零编造硬约束（违背即判不可交付）\n"
    "你只拥有每篇文献的【题名 / 作者 / 来源(venue) / 年份 / 链接】，"
    "**没有摘要、没有正文、没有任何具体指标数字**。因此：\n"
    "1. 正文只能**定性**描述各文献的研究问题、方法路线类别、应用场景，"
    "以及『从题名可合理推断的贡献方向』；\n"
    "2. **严禁编造任何具体性能数字**（准确率、AUC、F1、敏感度、C-index、Dice 等），"
    "严禁编造实验设置、数据集规模、样本量；\n"
    "3. 若某文献题名已点明方法（如 'Deep learning for ...'、'A survey of ...'），"
    "可据此定性转述其方法类别，但**不得补造数字或结论**；\n"
    "4. 所有陈述必须能在下列『参考文献清单』的题名/来源/年份中找到依据或可合理推断，否则删除；\n"
    "5. 这类论文的价值在于『脉络、分歧、开放问题』的归纳，不在于列数字。"
)

_NO_FABRICATE_LITERATURE_WITH_ABSTRACTS = (
    "## ⚠️ 零编造硬约束（违背即判不可交付）\n"
    "你拥有每篇文献的【题名 / 作者 / 来源 / 年份 / 链接】，以及**部分文献的真实摘要节选**"
    "（见下方「文献摘要节选」，带 [编号]）。摘要里的具体数值已脱敏为「〔数值略〕」。\n"
    "1. **有摘要的文献**：可转述该摘要明确写出的研究问题、方法路线、数据来源与结论方向，"
    "须用「该文献报告……」「[N] 该研究……」等带归属的句式；\n"
    "2. **全文严禁任何具体数字**（样本量、记录数、准确率、AUC、F1、耗时、并发数等）；"
    "摘要已脱敏，你看不到这些数字，写了即视为编造。年份与参考文献编号除外；\n"
    "3. **无摘要的文献**：只能从题名定性推断其方法类别与应用方向，"
    "严禁补造摘要、结论、数据集或数字；\n"
    "4. 严禁把文献 A 的方法、数据或结论安到文献 B 或本文头上；"
    "严禁把任何文献的结果写成「本文实验得到」「本系统实测达到」；严禁编造清单之外的文献；\n"
    "5. 所有陈述必须能在题名或**对应编号**的摘要节选中找到依据，否则删除；\n"
    "6. 这类论文的价值在于『脉络、分歧、开放问题』的归纳，不在于堆砌数字。"
)


def _no_fabricate_literature(has_abstracts: bool) -> str:
    """零摘要的旧文献池保持原行为，避免历史产物回归。"""
    return (_NO_FABRICATE_LITERATURE_WITH_ABSTRACTS if has_abstracts
            else _NO_FABRICATE_LITERATURE_PLAIN)

_NO_FABRICATE_SPEC = (
    "## ⚠️ 零编造硬约束（违背即判不可交付）\n"
    "1. 正文只能基于下面给出的素材展开，**不得引入素材外的技术、组件、模块或数字**；\n"
    "2. **严禁编造实测/实验得到的结果数字**（响应时延、准确率、并发数、样本量、采样率等）。"
    "素材里给的是『目标值/验收标准』时，只能写『设计目标为…』『验收标准为…』，"
    "不得写成『实测达到…』；\n"
    "3. 模块职责、接口、数据流、类别标签一律以素材描述为准，不得虚构未声明的功能，"
    "也不得增删类别；\n"
    "4. 若某项信息素材未给出，正确做法是**不写**，而不是补一个看起来合理的值；\n"
    "5. **全文任何位置的数字都必须能在素材中逐字找到依据**（含验收阈值、偏差百分比、"
    "耗时分钟数、人数、次数、版本号）。落笔前逐句自检：这个数字素材里有吗？没有就删掉，"
    "改成『以验收时实测为准』『按试点结果确定』这类不含数字的表述。"
)


# ── 素材渲染 ──────────────────────────────────────────────────────────
def render_block(block, prefix: str = "") -> list[str]:
    """把任意 dict / list 结构渲染成「键：值」事实行（供提示词使用）。"""
    out: list[str] = []
    if isinstance(block, dict):
        for k, v in block.items():
            key = f"{prefix}{k}"
            if isinstance(v, str):
                if v.strip():
                    out.append(f"{key}：{v.strip()}")
            elif isinstance(v, bool):
                out.append(f"{key}：{'是' if v else '否'}")
            elif isinstance(v, (int, float)):
                out.append(f"{key}：{v}")
            elif isinstance(v, list):
                if not v:
                    continue
                if all(isinstance(x, str) for x in v):
                    out.append(f"{key}：" + "；".join(v))
                else:
                    for i, item in enumerate(v, 1):
                        if isinstance(item, dict):
                            name = item.get("name") or item.get("title") or f"#{i}"
                            pairs = [f"{ik}={iv}" for ik, iv in item.items()
                                     if ik not in ("name", "title")
                                     and isinstance(iv, (str, int, float)) and str(iv).strip()]
                            out.append(f"{key}[{name}]：" + "；".join(pairs))
                        else:
                            out.append(f"{key}[{i}]：{item}")
            elif isinstance(v, dict):
                out.extend(render_block(v, prefix=f"{key}."))
    elif isinstance(block, list):
        for i, item in enumerate(block, 1):
            if isinstance(item, str):
                out.append(f"{i}. {item}")
            elif isinstance(item, dict):
                out.extend(render_block(item, prefix=f"{prefix}{i}."))
    elif isinstance(block, str) and block.strip():
        out.append(block.strip())
    return out


def empirical_fact_block(spec: dict) -> str:
    """仅生成可选写作前缀；缺失或空对象返回空串，不改变既有提示。"""
    block = spec.get("empirical_spec")
    if not isinstance(block, dict) or not block:
        return ""
    lines = render_block(block)
    if not lines:
        return ""
    return ("# 实证研究可选素材（empirical_spec，用户提供，未经实验引擎核验）\n"
            "样本与数据收集 / 调查对象的基本情况 / 数据分析背景：\n"
            + "\n".join(lines)
            + "\n仅作对应背景的补充说明；不得覆盖或改写 03_experiment.json 的真实指标、"
              "基线、方差、消融和显著性结论；材料与实验冲突时以实验产物为准。"
              "不得把调查陈述写成实验测量，不得增补未给出的数字。")


def _spec_material(paper_type: str, spec: dict, block_key: str, label: str,
                   extra_rules: list[str] | None = None) -> str:
    """spec 类素材的统一事实包。"""
    block = spec.get(block_key) or spec.get(block_key.replace("_spec", "")) or {}
    lines = [f"# {label}事实素材（零编造：以下内容均来自 task_spec.json 的 {block_key} 字段）",
             f"论文主题：{_topic_of(spec)}",
             "",
             _NO_FABRICATE_SPEC]
    if extra_rules:
        lines.extend(extra_rules)
    lines.append("")
    if block:
        lines.append(f"## {label}素材（{block_key}）")
        lines.extend(render_block(block))
    else:
        lines.append(f"## ⚠️ 未提供 {block_key}")
        lines.append(f"task_spec.json 中没有 {block_key} 字段。请只依据题目与常识范围做"
                     f"**通用性**论述，并在文中明确说明本方案为基于题目推演的设计，"
                     f"不得虚构具体的产品参数、实测数据或未声明的功能。")
    return "\n".join(lines)


def _literature_material(spec: dict, refs: list, references_block: str,
                         abstract_text: str = "") -> str:
    topic = _topic_of(spec)
    lines = ["# 文献事实素材（零编造：以下内容均来自 01_literature.json，禁止引入素材外的文献/数字）",
             f"论文主题：{topic}",
             f"入选文献总数：{len(refs)} 篇",
             "",
             _no_fabricate_literature(bool(abstract_text))]
    by_role: dict[str, int] = {}
    for r in refs:
        role = (r.get("role") or "未分类")
        by_role[role] = by_role.get(role, 0) + 1
    if by_role:
        lines.append("文献角色分布：" + "；".join(f"{k} {v} 篇" for k, v in by_role.items()))
    years = [int(r["year"]) for r in refs
             if str(r.get("year", "")).strip().isdigit()]
    if years:
        near = sum(1 for y in years if y >= 2021)
        lines.append(f"文献年份跨度：{min(years)}–{max(years)}（近五年 {near} 篇）")
    lines += ["",
              f"## ⚠️ 引用编号范围：严格限定 [1]–[{len(refs)}]",
              f"正文只允许出现 [1] 到 [{len(refs)}] 的编号；出现 [{len(refs) + 1}] 及以上的编号"
              "即视为编造文献（不得凭印象续编号，也不得写「[31] 至 [40]」这类超出范围的区间）。",
              "",
              "## 参考文献清单（正文须用 [编号] 引用，不得编造素材外文献）",
              references_block or "（无文献数据）"]
    return "\n".join(lines)


def _topic_of(spec: dict) -> str:
    return (spec.get("title") or spec.get("topic") or spec.get("direction")
            or "（未提供主题）").strip()


def build_fact_pack(paper_type: str, spec: dict, refs: list,
                    references_block: str, lit: dict | None = None) -> tuple[str, dict]:
    """按类型返回 (事实包提示词前缀, 摘要统计)。

    ``lit`` 传入 01_literature.json 的内容时，会把该文献池里**真实存在**的摘要
    节选接进事实包。写作端与 ``eval_agent._ground_truth_for`` 共用
    ``paper.lit_abstracts.abstract_block``，保证两边逐字同源。
    """
    from paper.lit_abstracts import abstract_block, enabled
    from paper.lit_material import gist_block
    papers = ((lit or {}).get("papers") or []) if isinstance(lit, dict) else []
    ab_text, ab_stats = (abstract_block(papers) if enabled()
                         else ("", {"n_total": len(papers), "n_with_abstract": 0,
                                    "n_used": 0, "chars": 0}))
    # 一句话概要是检索阶段落盘的真实素材，一直只出现在正文引用块里、没进写作提示，
    # 模型写「研究现状」时只看得到题名，于是凭题名脑补文献结论。这里补上。
    gist_text, gist_stats = gist_block(papers, audience="writer")
    stats = {**ab_stats, "gists_used": gist_stats["n_used"]}

    s = TYPE_SPECS[paper_type]
    material = s["material"]
    if material == "experiment":
        return empirical_fact_block(spec), stats
    if paper_type == "theory":
        from paper.spec_check import check_spec
        result = check_spec("theory", spec)
        if not result["ok"]:
            raise ValueError("理论研究型缺少必要素材：" + "、".join(result["missing"]))
    if material == "literature":
        base = _literature_material(spec, refs, references_block, ab_text)
        if s.get("with_spec_block"):
            base += "\n\n" + _spec_material(paper_type, spec, s["with_spec_block"], s.get("spec_label", "题目"))
    elif material == "literature+spec":
        base = _spec_material(paper_type, spec, s["spec_block"], s.get("spec_label", "题目"),
                              s.get("extra_rules"))
        if refs:
            base += (f"\n\n## ⚠️ 引用编号范围：严格限定 [1]–[{len(refs)}]\n"
                     f"正文只允许出现 [1] 到 [{len(refs)}] 的编号；超出该范围即视为编造文献，"
                     "不得凭印象续编号。\n")
            base += "\n## 参考文献清单（可引用，用于文献对话；不得编造清单外文献）\n" + references_block
    else:
        return (_spec_material(paper_type, spec, s["spec_block"], s.get("spec_label", "题目"),
                               s.get("extra_rules")), stats)

    if ab_text:
        base += "\n\n" + ab_text
        base += ("\n提示：以上摘要属于文献原文，撰写「国内外研究现状」「相关工作」"
                 "「理论基础」等章节时应据此展开具体论述，而不是只按题名做空泛归类；"
                 "但无摘要的文献仍不得补造。\n")
    if gist_text:
        base += "\n\n" + gist_text
        base += ("\n提示：写「国内外研究现状」「相关工作」「理论基础」时，有概要的文献"
                 "必须依据对应编号的概要转述，不得只看题名就推断该文献得出了什么结论；"
                 "概要没写的结论一律不写。\n")
    # 人工对上一篇诊断书的批注与选材偏好，单条即生效（不必等台账攒够两次）。
    try:
        from engine import selection_ledger as SL
        _notes = SL.review_notes_for()
        if _notes:
            base += ("\n\n【人工批注：上一篇论文诊断书里人已确认要改的事，本次务必落实】\n"
                     + "\n".join(f"- {x['detail']}" for x in _notes))
        _pp = SL.preference_prompt(spec.get("title") or spec.get("topic") or "")
        if _pp:
            base += "\n\n" + _pp
    except Exception:
        pass
    return base, stats


# ── 分章写作提示 ──────────────────────────────────────────────────────
_COMMON_PRE = "请严格基于以上事实素材撰写"

TYPE_SPECS: dict[str, dict] = {
    # ══════════════════════════════════════════════════════════════════
    "survey": {
        "label": "综述型",
        "material": "literature",
        "field_alias": {"method_survey": "retrieval_method"},
        "cite_block_at": "intro",
        "related_work_after": None,
        "extras": [("### 7.0 本文的独立见解", "innovations"),
                   ("### 7.1 研究局限", "limitations")],
        "batches": [
            {"max_tokens": 4096, "fields": ["abstract", "keywords", "abstract_en", "keywords_en", "intro", "retrieval_method"], "prompt":
                _COMMON_PRE + "文献综述论文的前置与第 1–2 章，输出 JSON：\n"
                '{"abstract":"250-350字中文摘要（第三人称）：综述主题、文献规模、主要脉络、核心结论与开放问题",\n'
                '  "keywords":"3-4个中文关键词，用；分隔",\n'
                '  "abstract_en":"与中文摘要严格一致的英文摘要",\n'
                '  "keywords_en":"对应的英文关键词，逗号分隔",\n'
                '  "intro":"绪论正文 4 段（直接写正文，不写章标题）：①研究背景与实际/理论意义；②该领域的研究缺口与未解问题；③本文综述范围与组织方式（按主题/方法划分）；④本文的贡献（系统梳理若干主题、厘清争论、指出开放方向）",\n'
                '  "retrieval_method":"第2章「文献检索与分析方法」正文 2-3 段：检索策略（数据库/关键词/时间窗）、纳入排除标准、文献计量概况（总量、年份跨度、主题分布），须与素材中的真实数字一致"}'},
            {"max_tokens": 4096, "fields": ["framework", "status", "trend"], "prompt":
                _COMMON_PRE + "综述主体，输出 JSON：\n"
                '{"framework":"第3章「研究主题分类框架」正文 2-3 段：提出本文的综述分类维度（如按方法路线/应用场景/理论视角），说明为何这样划分，并给出各类别定义",\n'
                '  "status":"第4章「各主题研究现状」正文（不少于 1800 字，直接写正文，不写章标题）：按第3章框架逐主题综述，每个主题下按『代表工作→立场→局限→彼此关系』组织，必须广泛出现 [编号] 引用（至少覆盖 20 篇不同文献），明确指出各工作的贡献与不足，以及本文归纳出的主线。**只能定性描述方法路线与贡献方向，严禁写出任何具体性能数字（准确率/AUC/F1/敏感度等）或实验数字——你并没有这些文献的摘要与指标数据，写了即视为编造。**",\n'
                '  "trend":"第5章「研究趋势与争论」正文（不少于 800 字）：归纳近年研究趋势、不同阵营的方法论争论、尚未达成一致的关键分歧"}'},
            {"max_tokens": 3072, "fields": ["open", "conclusion", "innovations", "limitations"], "prompt":
                _COMMON_PRE + "综述的收尾部分，输出 JSON：\n"
                '{"open":"第6章「开放问题与未来方向」正文（不少于 600 字）：列出 3-5 个该领域尚未解决的关键问题，并给出有依据的未来方向",\n'
                '  "conclusion":"第7章「结论与展望」正文 3 段（不写章标题）：①复述核心发现（各主题的主线与共识）；②本文综述工作的整体价值；③可落地的后续研究建议",\n'
                '  "innovations":"本文的独立性见解（3 条，每条针对素材中的真实争论/空白，给出本文的归纳性判断；不是提出新方法，而是提出新的组织视角或判断）",\n'
                '  "limitations":"2-3 条本文综述本身的局限（如检索覆盖面、语种偏向、时效性）"}'},
        ],
        "fallback": "survey",
    },
    # ══════════════════════════════════════════════════════════════════
    "method_comparison": {
        "label": "实证研究型",
        "material": "experiment",
        "spec_block": "empirical_spec",
        "requires_experiment": True,
        "batches": [],  # 写作仍用 generate_paper.llm_write_sections，不走非实验构建器。
        "fallback": None,
    },
    "theory": {
        "label": "理论研究型",
        "material": "literature+spec",
        "spec_block": "theory_spec",
        "spec_label": "理论研究",
        "field_alias": {},
        "cite_block_at": "concepts",
        "related_work_after": None,
        "extras": [("### 6.1 独立见解", "innovations"), ("### 6.2 理论局限", "limitations")],
        "extra_rules": [
            "理论研究以阐述学科理论、方法或原理为目的，须体现抽象性与普遍性。",
            "只依据 theory_spec 与真实文献；理论来源须可核对，区分来源观点、给定前提、待论证命题和本文推断。",
            "命题是有条件的理论论述，不是已获验证的事实；不得宣称实验或实测支持，不得编造数字、公式证明或文献结论。",
            "推演中明确每步前提与论据；材料不足处说明论证缺口，不用常识臆造缺失材料。",
        ],
        "batches": [
            {"max_tokens": 4096, "fields": ["abstract", "keywords", "abstract_en", "keywords_en", "intro", "concepts"],
             "prompt": _COMMON_PRE + '理论研究型论文前置和第1–2章，输出 JSON：'
                       '{"abstract":"约300字，第三人称说明研究问题、理论来源、推演方式和边界，不声称实测结论",'
                       '"keywords":"中文关键词", "abstract_en":"与中文摘要一致", "keywords_en":"英文关键词",'
                       '"intro":"绪论（约900字）：研究问题与理论意义；不把命题当作已证事实",'
                       '"concepts":"概念界定与理论基础（约1100字）：逐项对齐 key_concepts 和 theory_source，引用真实文献"}'},
            {"max_tokens": 6144, "fields": ["framework", "reasoning"],
             "prompt": _COMMON_PRE + '第3–4章，输出 JSON：'
                       '{"framework":"理论框架与核心命题（约1400字）：明确前提、概念关系和 core_propositions 的条件性",'
                       '"reasoning":"推演与论证（约1700字）：逐步依据 reasoning_path 展开，明确每步前提与结论；说明反例与未被证明的环节，不编造证明或实验。材料不足则明确缺口，不为满足篇幅编造"}'},
            {"max_tokens": 4096, "fields": ["discussion", "conclusion", "innovations", "limitations"],
             "prompt": _COMMON_PRE + '第5–6章及收尾，输出 JSON：'
                       '{"discussion":"讨论与适用边界（约1100字）：依据 scope 讨论抽象性、普遍性、必要条件与不适用情形",'
                       '"conclusion":"结论（约600字）：概括理论阐述和条件性命题，区分推断与文献观点，不引入实验结果",'
                       '"innovations":"材料支持的独立理论见解，不宣称已完成未提供的证明",'
                       '"limitations":"论据、推演与适用范围的局限"}'},
        ],
        "fallback": "theory",
    },
}



# ── 确定性兜底（网关不可用时仍产出结构完整的骨架） ────────────────────
def _fallback_survey(spec: dict, refs: list, references_block: str) -> dict:
    topic = _topic_of(spec)
    n = len(refs)
    listing = "\n".join(
        f"- [{r['num']}] {r.get('title', '')}（{r.get('year', '')}）：{r.get('venue', '')}"
        for r in refs[:30]) or "（本次未检索到文献）"
    return {
        "abstract": f"本文对「{topic}」相关研究进行系统综述，梳理 {n} 篇文献的研究脉络与主要结论。",
        "keywords": "文献综述；研究现状；方法路线",
        "abstract_en": f"This paper surveys the literature on {topic}, summarizing {n} references.",
        "keywords_en": "survey, state of the art, methods",
        "intro": (f"本文围绕「{topic}」展开文献综述。近年来该方向受到较多关注，相关工作在方法路线"
                  f"与应用场景上呈现出多样化的发展。本文旨在系统梳理已入选的 {n} 篇文献，"
                  f"厘清主要研究脉络与尚存的分歧，为后续研究提供可参照的坐标。"),
        "retrieval_method": f"本文以「{topic}」为检索主题，经筛选后纳入 {n} 篇文献，覆盖近二十年的主要工作。",
        "framework": "本文按方法路线与应用场景对各相关工作进行分类，作为后续综述的主线。",
        "status": "本文依据入选文献，按主题梳理研究现状。\n\n" + listing,
        "trend": "近年该方向在性能与可解释性之间持续权衡，不同路线的方法论争论仍未完全达成一致。",
        "open": "仍有若干开放问题待解，包括评测口径的统一、跨域泛化能力的验证等。",
        "conclusion": f"综上，本文综述表明「{topic}」已形成较为丰富的研究积累，但关键分歧仍待后续工作弥合。",
        "innovations": f"本文从「{n} 篇文献」中归纳出统一的研究主题框架，为快速把握该领域提供坐标。",
        "limitations": "本文综述覆盖面受检索策略限制，部分小语种或最新预印本可能未充分纳入。",
    }


def _fallback_theory(spec: dict, refs: list, references_block: str) -> dict:
    """只复述用户材料并说明论证缺口；不冒充完成证明的成稿。"""
    block = spec.get("theory_spec") or {}
    def text(key):
        value = block.get(key)
        return "\n".join(render_block(value)) if isinstance(value, (dict, list)) else str(value or "（未提供）")
    topic = _topic_of(spec)
    return {
        "abstract": f"本文围绕「{topic}」阐述给定理论来源、核心概念及待论证命题，按提供的推演路径说明论证框架与适用边界。当前为材料整理骨架，不声称已完成严格证明或获得实验结论。",
        "keywords": "理论研究；概念界定；理论推演；适用边界",
        "abstract_en": f"This material outline discusses the supplied theoretical sources, concepts, propositions, reasoning path and scope for {topic}. It does not report completed proofs or experimental findings.",
        "keywords_en": "theoretical research, concepts, reasoning, scope",
        "intro": f"本文以「{topic}」为研究问题，以阐述理论、方法与原理为目的。下文区分来源观点、给定前提和待论证命题，不将材料陈述等同于已获验证的事实。",
        "concepts": "理论来源：" + text("theory_source") + "\n核心概念：\n" + text("key_concepts"),
        "framework": "核心命题（作为待论证论述）：\n" + text("core_propositions") + "\n命题仅在声明的前提和范围内讨论，不自动构成普遍成立的结论。",
        "reasoning": "用户提供的推演路径：\n" + text("reasoning_path") + "\n此处只整理推演安排；每步前提的成立与推导有效性仍须核对，不虚构证明过程或实测支持。",
        "discussion": "适用范围与边界：" + text("scope") + "\n抽象性与普遍性必须由明确前提支持，不能以特例替代普遍论证。",
        "conclusion": "本文整理了给定概念、理论来源和条件性命题，明确了推演路径与边界。当前骨架不宣称完成理论证明，不包含实验结论。",
        "innovations": "独立见解需在来源可核对、论证充分后形成，当前不虚构理论创新。",
        "limitations": "当前仅整理用户材料，尚缺完整论证与反例核对，不应作为已完成研究直接交付。",
    }


_FALLBACKS = {"survey": _fallback_survey, "theory": _fallback_theory}



def fallback_for(paper_type: str, spec: dict, refs: list,
                 references_block: str) -> dict:
    fn = _FALLBACKS.get(TYPE_SPECS[paper_type]["fallback"])
    if fn is None:
        return {}
    return fn(spec, refs, references_block)


# ── 对外查询接口 ──────────────────────────────────────────────────────
def is_pluggable(paper_type: str) -> bool:
    return paper_type in TYPE_SPECS and TYPE_SPECS[paper_type]["material"] != "experiment"


def batches_for(paper_type: str) -> list[dict]:
    return TYPE_SPECS[paper_type].get("batches", [])


def field_alias_for(paper_type: str) -> dict:
    return TYPE_SPECS[paper_type].get("field_alias", {})


def extras_for(paper_type: str) -> list[tuple[str, str]]:
    return TYPE_SPECS[paper_type].get("extras", [])


def cite_block_at(paper_type: str):
    return TYPE_SPECS[paper_type].get("cite_block_at")


def related_work_after(paper_type: str):
    return TYPE_SPECS[paper_type].get("related_work_after")


def label_of(paper_type: str) -> str:
    return TYPE_SPECS.get(paper_type, {}).get("label", paper_type)


def _selftest() -> None:  # pragma: no cover - 人工自检用
    import sys
    from pathlib import Path
    _root = str(Path(__file__).resolve().parents[1])
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from paper.thesis_template import PAPER_TYPES, chapters_for
    for pt in PAPER_TYPES:
        if PAPER_TYPES[pt]["requires_experiment"]:
            assert pt == "method_comparison" and TYPE_SPECS[pt]["material"] == "experiment"
            assert not is_pluggable(pt)
            assert empirical_fact_block({}) == ""
            print(f"  OK {pt:18s} chapters={len(chapters_for(pt))} existing experiment path retained")
            continue
        chs = chapters_for(pt)
        keys = {c["key"] for c in chs}
        spec = TYPE_SPECS[pt]
        alias = spec.get("field_alias", {})
        fields = [alias.get(k, k) for k in keys]
        fb = fallback_for(pt, {}, [], "")
        missing = [f for f in fields if not str(fb.get(f, "")).strip()]
        extra = [k for k in fb if k not in fields and k not in
                 ("abstract", "keywords", "abstract_en", "keywords_en",
                  "innovations", "limitations")]
        assert not missing, f"{pt} 兜底缺字段: {missing}"
        assert not extra, f"{pt} 兜底多余字段: {extra}"
        assert len(spec.get("batches", [])) >= 1, f"{pt} 缺写作批次"
        print(f"  OK {pt:18s} chapters={len(chs)} fields={len(fields)} "
              f"batches={len(spec['batches'])} extras={len(spec.get('extras', []))}")


if __name__ == "__main__":  # pragma: no cover
    _selftest()
