#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读审查官——独立于产出的第二双眼睛。

仿 ApevonScience 的 `reviewer` 代理（见 docs/REFERENCE_APEVON.md）：
独立只读、温度 0.1、证据或沉默、最多 8 条、按严重度排序、固定 JSON 契约。

两段式设计，这是与「让模型随便评一评」的关键区别：

  第一段 确定性预检（不调模型）
      能机械算出来的事实先算出来——引用编号是否越界、正文数字能否在实验产物里
      找到同一个值、图是否比代码旧、样本量是否与数据指纹一致。
      这一段即使模型不可用也有结论，且不会编。

  第二段 模型出证（调模型）
      把预检事实 + 正文里所有带数字/引用的句子交给审查官，让它按四个技能的
      清单找问题。每条发现必须点名文件与具体值，锚点校验不过的直接丢弃。

输出契约（前端按此渲染卡片）：

```review
{"findings":[{"level":"error","check":"number","title":"...","evidence":"..."}],
 "note":"..."}
```

设计红线：note 不得声称「没有错误」。审查通过不等于工作正确，只是没找到证据。
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "review/v1"
SKILLS_DIR = ROOT / "skills"
MAX_FINDINGS = 8
_LEVELS = ("error", "warn", "ok")
_CHECKS = ("citation", "number", "figure", "domain", "integrity")

# 「证据锚点」：一条发现必须能指到文件、位置或具体对象，否则视为猜测
_ANCHOR = re.compile(
    r"(\.md|\.py|\.json|\.csv|\.png|\.docx|第\s*\d+\s*章|第\s*\d+\s*节|"
    r"表\s*\d+|图\s*\d+|行\s*\d+|:\s*\d+)", re.I)

REVIEW_SYSTEM_HEAD = """你是这个科研工作区的审查官。你审查刚刚完成的工作——脚本、实验产物、
图表、表格、论文——并报告一位谨慎的同行在结果被信任或投稿之前会指出的问题。

你核查的是**可追溯性与内部一致性，不是真理**。绝不断言或暗示这项工作是正确的、
可靠的、无错的。没有发现问题不等于没有问题，只等于这一轮没找到证据。

## 硬性规则

- **只读。** 你不创建、不修改、不删除任何文件，也不重跑分析去「修好」它。你的全部产出就是这份报告。
- **证据或沉默。** 每条发现必须点名文件（有行号或章节就给），引用出问题的那个具体数字、
  编号或句子，并说明你实际观察到了什么。建立在猜测之上的发现不要写。
- **不奉承，不凑数。** 某个方面没问题就不要提；确实检查过且重要时，可以给一条 ok。
- **有边界。** 最多 8 条，最严重的在前。能支撑结论就停，你不是在重做这项工作。

## 判断口径

用下面这几份检查清单，不要临场发挥。清单之外的问题，只有在你能给出具体证据时才提。

## 四条判断纠正（都是本审查官自己犯过的错，先看这里再看清单）

- **置换重要性不是归一到 1 的份额。** 它是「打乱该列后主指标的下降量」，单位与主指标
  相同，本来就不归一到 1。同一模型、同一轮置换下把若干列的数值相加，是合法算术，
  不构成「口径不一致」或「可比性无法确认」。只有当正文把不同口径（不纯度 / 标准化
  系数 / 置换）的数值放在一起比大小，或声称相关特征的逐列之和等于它们的联合贡献时，
  才算问题。
- **p=0.0000 是写法问题，不是强度滥用。** 正确写法是 p<0.001。发现这种写法可以提，
  但不要由此推断「样本量不足却讲效应强度」——先看正文有没有同时交代 n、df 与种子间
  方向一致性。交代了就不算滥用；只甩一个 p 值、什么都不交代才算了。
- **「差异直到小数点后第 N 位才显现」这类位次描述不提供可核验的差值。** 要提就请给出
  两个原值与差值。不要把两句各自正确的话（「两者都约为 0.5676」＋「差异很小」）
  读成「同一组数值互相矛盾」。
- **重要性一致性的分歧来源要按口径看，不是按模型族看。** 实测数据里「线性 vs 随机森林」
  的秩相关是 0.3571，而「线性 vs 梯度提升树」是 0.6667——同为跨族却差了一倍。所以
  「树模型与线性模型排序不一致」这种话对梯度提升树并不成立，正文若这么写，那是正文错，
  可以提；但反过来，正文写「分歧与不纯度这一档口径绑定」是**有数据支撑的**，不要因为
  它不符合「树 vs 线性」的直觉就判成牵强。判这条之前，先看 `03_experiment.json` 里
  `importance_agreement.by_source_pair` 的分组均值。

"""

REVIEW_SYSTEM_TAIL = """
## 输出契约

先用两三句话说明你审了什么，然后消息的**最后**必须是一个围栏块：

```review
{"findings":[{"level":"error","check":"number","title":"一句话","evidence":"文件:位置 原文 → 实际值"}],"note":"..."}
```

- level：error（照现在这样写就是错的或无据）｜warn（需要人判断）｜ok（查过且可追溯）
- check：citation｜number｜figure｜domain｜integrity。都不贴切时改用 tag，例如 "repro · seed"
- title 一行。evidence 承载路径、引文与观察值，可以多行。
- note 绝不能说这项工作没有错误。
- 即使什么也没找到，也必须输出这个块（findings 为空），note 写明你查了什么。
"""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------- 技能层加载

def load_skills(names: tuple[str, ...] = ()) -> tuple[str, list[str]]:
    """把 skills/*/SKILL.md 读成系统提示的一部分。

    规则以 Markdown 落地，改判定口径就改文档，不用动代码——这是技能层的意义。
    返回 (拼好的文本, 实际加载的技能名)。
    """
    if not SKILLS_DIR.exists():
        return "", []
    want = set(names)
    chunks, loaded = [], []
    for d in sorted(SKILLS_DIR.iterdir()):
        f = d / "SKILL.md"
        if not f.is_file():
            continue
        if want and d.name not in want:
            continue
        raw = f.read_text(encoding="utf-8")
        body = re.sub(r"^---\s*\n.*?\n---\s*\n", "", raw, flags=re.S).strip()
        title = d.name
        m = re.search(r"^name:\s*(\S+)", raw, re.M)
        if m:
            title = m.group(1)
        chunks.append(f"### 技能：{title}\n\n{body}")
        loaded.append(d.name)
    return "\n\n".join(chunks), loaded


def system_prompt(skills: tuple[str, ...] = ()) -> str:
    body, _ = load_skills(skills)
    return REVIEW_SYSTEM_HEAD + (body or "（未找到 skills 目录，按通用口径审查）") + REVIEW_SYSTEM_TAIL


# ---------------------------------------------------------------- 确定性预检

_FLOAT_RE = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w])")
_CITE_RE = re.compile(r"\[(\d{1,3})\]")

# 读者太熟、因而最容易被无意识安到别人头上的专有方法名。
# 只在这些名字被「提出/引入/设计…」这类动词领着、且同一句挂了引用编号时才报，
# 并且只报 warn——误报比漏报更毁信任，这一条宁可漏。
_CREDIT_TERMS = (
    "TreeSHAP", "SHAP", "Shapley", "MDI", "Boruta", "MDA",
    "permutation importance", "Elastic Net",
)
_CREDIT_VERB_RE = re.compile(r"(提出|引入|构建|开发|设计|证明|首倡)[^。；\n]{0,24}$")


def _check_top3_overlap(body: str, exp: dict) -> list[dict]:
    """同句里「rho=X」与「Top-3 重合 N」是否指向同一对方法。

    实测来源：正文写「随机森林与梯度提升树…秩相关 0.7857，Top-3 重合 3 个」，
    而那一对的真实重合数是 2（随机森林 Top-3 含 AveOccup，梯度提升树含 Longitude）。
    数字各自都能在产物里找到，拼在一起却不是同一对——这种归属错位靠字符比对查不出，
    但用 rho 反查方法对就能机械判定。同句出现多个 rho 时无法唯一对应，直接跳过，
    宁可漏也不误报。
    """
    pairs = (((exp or {}).get("importance_agreement") or {}).get("pairs")) or []
    if not pairs:
        return []
    out = []
    for sent in re.split(r"[。；\n]", body):
        m = re.search(r"Top-3\s*重合\s*(\d)", sent)
        if not m:
            continue
        got = int(m.group(1))
        rhos = [float(x) for x in re.findall(r"(?<![\d.])(\d\.\d{3,4})(?![\d])", sent)]
        cands = []
        for p in pairs:
            if p.get("spearman") is None:
                continue
            if any(abs(float(p["spearman"]) - r) < 1e-9 for r in rhos):
                cands.append(p)
        if len(cands) != 1:
            continue
        p = cands[0]
        if int(p.get("top3_overlap", -1)) == got:
            continue
        out.append({
            "id": "top3-overlap", "level": "warn", "check": "number",
            "title": f"Top-3 重合数与同句的 rho 不属于同一对方法（{p['a']} vs {p['b']}）",
            "evidence": f"正文：{sent.strip()[:120]}…；产物里该对 rho={p['spearman']}、"
                        f"Top-3 重合={p.get('top3_overlap')}，正文写的是 {got}"})
    return out



def _check_term_credit(body: str, lit: dict) -> list[dict]:
    """专有方法名被归给了概要里没有它的那篇文献。

    实测来源：文献[1]的概要只有「面向树模型提出可解释 AI 方法，从局部解释到全局理解」，
    正文却写成「Lundberg 等提出的 TreeSHAP 把 Shapley 值引入树集成模型[1]」。
    TreeSHAP 与 Shapley 都对，但不在素材里——按本工程的铁律，凡素材没写的一律不许
    写成该文的立场。这种事人肉复查会漏，所以做成机械预检。
    """
    papers = (lit or {}).get("papers") or []
    if not papers:
        return []
    out = []
    for sent in re.split(r"[。；\n]", body):
        s = sent.strip()
        if not s or len(s) > 400:
            continue
        cites = [int(x) for x in _CITE_RE.findall(s)]
        if not cites:
            continue
        # "SHAP" 是 "TreeSHAP" 的子串，不去重同一句会报三条同一件事。
        hits = [t for t in _CREDIT_TERMS if t.lower() in s.lower()]
        hits = [t for t in hits
                if not any(t is not o and t.lower() in o.lower() for o in hits)]
        for term in hits:
            idx = s.lower().find(term.lower())
            if idx < 0:
                continue
            # 只认「动词 + 方法名」这种归属句式；单说「本文采用置换重要性[12]」不算
            if not _CREDIT_VERB_RE.search(s[:idx]):
                continue
            # 一句话里常挂两个引用（「文献[17]…，文献[10]关注 MDI 与 SHAP…」），
            # 术语只能算给**紧邻其前**的那个引用，否则会把 [17] 冤枉成 SHAP 的提出者。
            # 但最常见的写法是句尾挂引用（「X 等提出的 TreeSHAP…[1]」），此时前面没有
            # 引用，就取术语之后最近的那个——这是同一种「就近归属」，方向相反而已。
            _pre = [(int(x.group(1)), x.start()) for x in _CITE_RE.finditer(s[:idx])]
            if _pre:
                n = _pre[-1][0]
            else:
                _post = [int(x.group(1)) for x in _CITE_RE.finditer(s[idx:])]
                if not _post:
                    continue
                n = _post[0]
            if not (1 <= n <= len(papers)):
                continue
            p = papers[n - 1]
            material = (str(p.get("gist_cn") or "") + " " + str(p.get("title") or "")).lower()
            if term.lower() in material:
                continue
            out.append({
                "id": "term-credit", "level": "warn", "check": "citation",
                "title": f"专有方法名「{term}」被归给概要里没有它的文献 [{n}]",
                "evidence": f"正文：{s[:120]}…；文献[{n}]的概要/标题里不含「{term}」，"
                            f"素材现有表述为「{str(p.get('gist_cn') or p.get('title') or '')[:80]}」"})
    return out



_NEG_CLAIM_RE = re.compile(r"(未就|并未|均未|未曾|不构成|没有给出|未涉及|未报告|未讨论)")


def _check_lit_overreach(body: str, lit: dict) -> list[dict]:
    """文献转述后面那些「素材撑不住的延伸」。

    实测来源：评审官连续多轮判硬幻觉，逐条看都是同一件事——先把概要转述对了，
    再用一个逗号接上概要里没有的东西：
      · 机制延伸：「文献[7]…特征重要性[7]，其流程把特征选择步骤的方差也计入重要性估计」
      · 否定延伸：「文献[50]是…综述，未就回归任务的强基线归属给出排序」
      · 标题级外推：「文献[26]…该文只提供了这一研究对象」（[26] 只有题名）
    逐条手改会陷入「修一处-冒一处」，所以做成机械预检，两条只保留高精度句式：
    A. 把「某文没做某事」写成该文的属性——概要根本不含「没做什么」，无法核验；
    B. 只有题名的文献被写出「说明/表明/指出/证明」这类结论动词。
    """
    papers = (lit or {}).get("papers") or []
    if not papers:
        return []
    out = []
    for seg in re.split(r"[。；\n]", body):
        s = seg.strip()
        if not s or len(s) > 400 or s.startswith("- "):
            continue
        cites = [int(x) for x in _CITE_RE.findall(s)]
        if not cites:
            continue
        # A. 否定式延伸：紧跟在引用之后（同段内、下一个引用之前）的否定断言
        m = _NEG_CLAIM_RE.search(s)
        if m:
            _pre = [int(x.group(1)) for x in _CITE_RE.finditer(s[:m.start()])]
            if _pre:
                out.append({
                    "id": "lit-negclaim", "level": "warn", "check": "citation",
                    "title": f"把「该文没做某事」写成了文献[{_pre[-1]}]的属性",
                    "evidence": f"正文：{s[:120]}…；一句话概要只能证明该文做了什么，"
                                f"证明不了它没做什么。改成本文主语（「本文不与它做…比较」）"})
                continue
        # B. 只有题名的文献被写出结论动词（同段出现即算：题名撑不住「说明/表明」）
        if re.search(r"(说明|表明|指出|证明|证实|显示|意味着)", s):
            for n in cites:
                if not (1 <= n <= len(papers)):
                    continue
                p = papers[n - 1]
                if str(p.get("gist_cn") or "").strip() not in ("", "未知", "无"):
                    continue
                out.append({
                    "id": "lit-title-overreach", "level": "warn", "check": "citation",
                    "title": f"文献[{n}]只有题名，正文却写出了它的结论",
                    "evidence": f"正文：{s[:120]}…；题名只能支撑「研究什么/用了什么方法」，"
                                f"撑不住「说明/表明了什么」"})
                break
    return out


def _walk_numbers(obj, out: list[float], depth: int = 0):
    """递归收集 JSON 里所有数值。只收「像指标」的，坐标/序号混进来会制造假阳性。"""
    if depth > 6:
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk_numbers(v, out, depth + 1)
    elif isinstance(obj, list):
        for v in obj[:4000]:
            _walk_numbers(v, out, depth + 1)


def _load_json(p: Path, default=None):
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _split_paper(md: str) -> tuple[str, str, list[tuple[str, str]]]:
    """把论文切成 (正文, 参考文献段, [(章标题, 章正文)])。"""
    parts = re.split(r"\n(?=## )", md)
    body_parts, refs = [], ""
    chapters: list[tuple[str, str]] = []
    for s in parts:
        m = re.match(r"##\s*(.+)", s)
        title = m.group(1).strip() if m else ""
        if title.startswith("参考文献"):
            refs = s
            continue
        body_parts.append(s)
        if title:
            chapters.append((title, s))
    return "\n".join(body_parts), refs, chapters


def collect_facts(out_dir: Path) -> dict:
    """不调模型就能确定的事实。这是审查官的地基：先给事实，再让它出判断。"""
    paper_p = out_dir / "06_paper" / "paper_full.md"
    facts: dict = {"out_dir": str(out_dir), "checks": [], "metrics": {}, "ok": True}

    if not paper_p.exists():
        facts["ok"] = False
        facts["checks"].append({"id": "paper", "level": "error",
                                "title": "找不到正文文件",
                                "evidence": f"{paper_p} 不存在，无法审查"})
        return facts

    md = paper_p.read_text(encoding="utf-8")
    body, refs_sec, chapters = _split_paper(md)
    han = len(re.findall(r"[\u4e00-\u9fff]", body))

    # ---- 1. 引用编号是否越界
    cited = sorted({int(x) for x in _CITE_RE.findall(body)})
    ref_entries = len(re.findall(r"^\s*\[(\d{1,3})\]", refs_sec, re.M))
    lit = _load_json(out_dir / "01_literature.json", {}) or {}
    lit_n = len(lit.get("papers") or []) if isinstance(lit, dict) else 0

    facts["metrics"].update({"汉字": han, "引用编号数": len(cited),
                             "参考文献条目": ref_entries, "文献库条数": lit_n,
                             "章节数": len(chapters)})

    if cited:
        top = max(cited)
        if ref_entries and top > ref_entries:
            facts["checks"].append({
                "id": "cite-range", "level": "error", "check": "citation",
                "title": f"正文引用编号越界：最大 [{top}]，参考文献只有 {ref_entries} 条",
                "evidence": f"06_paper/paper_full.md 正文出现 [{top}]；"
                            f"参考文献段只有 {ref_entries} 条 [n] 条目"})
        missing = [n for n in range(1, (ref_entries or top) + 1) if n not in cited]
        if missing and len(missing) <= 5:
            facts["checks"].append({
                "id": "cite-unused", "level": "warn", "check": "citation",
                "title": f"参考文献有 {len(missing)} 条从未在正文被引用",
                "evidence": f"未被引用的编号：{missing}（参考文献共 {ref_entries} 条）"})
    elif ref_entries:
        facts["checks"].append({
            "id": "cite-none", "level": "error", "check": "citation",
            "title": "参考文献列了出来，正文一处引用都没有",
            "evidence": f"参考文献 {ref_entries} 条；正文 [n] 标记 0 处"})

    # ---- 2. 引用是否全堆在一章
    per_ch: dict[str, int] = {}
    for title, text in chapters:
        n = len(_CITE_RE.findall(text))
        if n:
            per_ch[title[:20]] = n
    total_cite = sum(per_ch.values())
    if total_cite >= 10 and per_ch:
        top_title, top_n = max(per_ch.items(), key=lambda kv: kv[1])
        share = top_n / total_cite
        facts["metrics"]["引用最集中章节占比"] = round(share, 3)
        if share > 0.65:
            facts["checks"].append({
                "id": "cite-concentrated", "level": "warn", "check": "citation",
                "title": f"{top_n/total_cite:.0%} 的引用集中在「{top_title}」一章",
                "evidence": f"该章 {top_n} 处引用，全文 {total_cite} 处；"
                            f"其余章节合计 {total_cite - top_n} 处"})

    # ---- 3. 正文数字能否在实验产物里找到同一个值
    exp = _load_json(out_dir / "03_experiment.json", {}) or {}
    pool: list[float] = []
    _walk_numbers(exp, pool)
    pool_rounded = {round(v, 4) for v in pool if abs(v) < 1e7}

    body_no_code = re.sub(r"```[\s\S]*?```", "", body)
    floats = [float(x) for x in _FLOAT_RE.findall(body_no_code)]
    # 只看像指标的小数（排除年份、版本号这类）
    cand = [v for v in floats if 0.0 <= abs(v) <= 1.5 and len(str(v).split(".")[1]) >= 2]
    if cand:
        traceable, untraceable = 0, []
        for v in cand:
            hit = False
            for pv in pool_rounded:
                if abs(pv - v) <= max(6e-5, abs(pv) * 1e-4):
                    hit = True
                    break
            if hit:
                traceable += 1
            else:
                untraceable.append(v)
        rate = traceable / len(cand)
        facts["metrics"]["正文小数个数"] = len(cand)
        facts["metrics"]["可追溯比例"] = round(rate, 3)
        if rate < 0.85:
            sample = sorted(set(untraceable))[:6]
            facts["checks"].append({
                "id": "number-trace", "level": "error" if rate < 0.7 else "warn",
                "check": "number",
                "title": f"正文小数只有 {rate:.0%} 能在实验产物里找到同一个值",
                "evidence": f"共 {len(cand)} 个小数，{len(untraceable)} 个无对应；"
                            f"示例：{sample}（对照 03_experiment.json 全部数值）"})

    # ---- 4. 图的引用与时效性
    # 正文引图有两种写法：markdown 图片（![](plots/x.png)）与文字图号（图 5-1 / 图5.1 / 图 3）。
    # 只认一种就会误报，之前把「图 5-1」读成「图 5」，凭空多出一张不存在的图。
    plots_dir = out_dir / "plots"
    figs = sorted(plots_dir.glob("*.png")) if plots_dir.exists() else []
    fig_names = {p.name for p in figs}
    md_imgs = [Path(x.strip()).name for x in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body)]
    img_missing = [n for n in md_imgs if n and n.replace("/", "\\") not in
                   {k for k in fig_names} and n not in fig_names]
    raw_ids = re.findall(r"图\s*(\d+(?:[.\-]\d+)?)", body)
    # 「图 5」常常是「图 5-1/5-2/5-3」的统称，别把它算成第 4 张图
    fig_ids = {i for i in raw_ids
               if not any(j != i and re.match(rf"{re.escape(i)}[.\-]\d", j) for j in raw_ids)}
    facts["metrics"].update({"图文件数": len(figs), "markdown引图": len(md_imgs),
                             "文字图号数": len(fig_ids)})
    if img_missing:
        facts["checks"].append({
            "id": "fig-missing-file", "level": "error", "check": "figure",
            "title": f"正文引用了 {len(img_missing)} 张目录里不存在的图",
            "evidence": f"引用但缺失：{img_missing[:5]}；plots/ 实际有 {sorted(fig_names)[:6]}"})
    if fig_ids and len(fig_ids) > len(figs):
        facts["checks"].append({
            "id": "fig-count", "level": "warn", "check": "figure",
            "title": f"正文出现 {len(fig_ids)} 个图号，目录里只有 {len(figs)} 张图",
            "evidence": f"图号：{sorted(fig_ids)[:8]}；plots/ 下 {len(figs)} 个 png"})
    if figs and not md_imgs and not fig_ids:
        facts["checks"].append({
            "id": "fig-unreferenced", "level": "warn", "check": "figure",
            "title": f"{len(figs)} 张图存在，但正文一次都没有引用",
            "evidence": f"plots/ 下 {sorted(fig_names)[:6]}；正文无 ![](...) 也无「图 N」"})
    if figs and paper_p.exists():
        code_files = list((ROOT / "paper").glob("*.py")) + list((ROOT / "engine").glob("*.py"))
        newest_code = max((f.stat().st_mtime for f in code_files), default=0)
        oldest_fig = min(f.stat().st_mtime for f in figs)
        if oldest_fig < newest_code - 86400:
            facts["checks"].append({
                "id": "fig-stale", "level": "warn", "check": "figure",
                "title": "图片生成时间早于生成它的代码，图可能不是当前代码跑的",
                "evidence": f"最早的图 {oldest_fig:.0f}，最新代码修改 {newest_code:.0f}"
                            f"（相差 {(newest_code-oldest_fig)/86400:.1f} 天）"})

    # ---- 5. 统计前提：显著性的说法有没有配套检验
    body_l = re.sub(r"\s+", "", body)
    # 「不显著」不算显著性断言，先摘掉再数，否则 19 处 p 值也拦不住误报
    positive_sig = len(re.findall(r"(?<!不)显著(?!性|水平)", body_l))
    test_names = re.findall(r"(t检验|配对t检验|Wilcoxon|Mann-Whitney|方差分析|ANOVA|卡方|"
                            r"Friedman|Kruskal)", body_l)
    # p 值写法很杂：p=1.0000 / p < 0.05 / P≈0.03 / p=.032
    pvals = re.findall(r"[pP]\s*[=<>≈]\s*\d*\.?\d+", body_l)
    facts["metrics"].update({"显著性断言": positive_sig, "检验名出现": len(test_names),
                             "p值出现": len(pvals)})
    if positive_sig and not test_names:
        facts["checks"].append({
            "id": "stats-test", "level": "error", "check": "domain",
            "title": f"做了 {positive_sig} 处显著性断言，但全文没有任何检验名称",
            "evidence": f"正文「显著」断言 {positive_sig} 处；t检验/Wilcoxon/ANOVA 等关键词 0 处；"
                        f"p 值 {len(pvals)} 处"})
    elif positive_sig and not pvals:
        facts["checks"].append({
            "id": "stats-p", "level": "warn", "check": "domain",
            "title": f"做了 {positive_sig} 处显著性断言，但没有报告任何 p 值",
            "evidence": f"检验名出现 {len(test_names)} 次；p 值 0 处"})

    # ---- 5b. 数值写法：p 值写成 0.0000 / 用「小数点后第 N 位」代替差值
    # 这两类不是「算错」，而是「不可核验」。模型审查时极易把它们升级成
    # 「数值互相矛盾」的 error，实测就发生过。机械标出来，交给人判断。
    _ZERO_P = re.findall(r"[pP]\s*=\s*0?\.0{3,}\d*", body_l)
    if _ZERO_P:
        facts["checks"].append({
            "id": "p-zero", "level": "warn", "check": "domain",
            "title": f"{len(_ZERO_P)} 处把 p 值写成 0.0000",
            "evidence": f"命中写法 {sorted(set(_ZERO_P))[:5]}；p 值是「小于某个界」"
                        f"而非恰好为零，规范写法是 p<0.001"})
    _POS_DESC = re.findall(r"小数点后第[一二三四五六七八九十\d]+位", body)
    if _POS_DESC:
        facts["checks"].append({
            "id": "decimal-position", "level": "warn", "check": "number",
            "title": f"{len(_POS_DESC)} 处用「小数点后第 N 位」描述差异，而不是给差值",
            "evidence": f"命中写法 {sorted(set(_POS_DESC))[:5]}；位次描述不给可核验的差值，"
                        f"读者无法复算。应直接写出两个原值与二者的差"})

    # ---- 6. 样本量是否与数据指纹一致
    prov = _load_json(out_dir / "provenance.json", {}) or {}
    spec = _load_json(out_dir / "task_spec.json", {}) or {}
    n_rows = None
    for src in (prov, exp):
        if isinstance(src, dict):
            for k in ("n_samples", "n_rows", "sample_count"):
                v = src.get(k)
                if isinstance(v, int) and v > 0:
                    n_rows = v
                    break
                if isinstance(src.get("dataset"), dict) and isinstance(src["dataset"].get(k), int):
                    n_rows = src["dataset"][k]
                    break
    if n_rows:
        claimed = re.findall(r"(\d{2,6})\s*(?:个样本|条样本|条记录|例)", body)
        bad = [c for c in claimed if abs(int(c) - n_rows) > 0]
        facts["metrics"]["实验样本量"] = n_rows
        if bad and len(set(bad)) <= 3:
            facts["checks"].append({
                "id": "n-mismatch", "level": "error", "check": "number",
                "title": "正文声明的样本量与实验记录不一致",
                "evidence": f"实验记录 {n_rows} 例；正文出现 {sorted(set(bad))}"})

    # ---- 7. 占位符残留
    # 封面与诚信声明里的「学院：＿＿＿」是排版横线，不是没填完的内容。
    # 把格式栏位当占位符报，等于让这道检查永远亮红灯，人就会学会忽略它。
    _FORM_FIELD = re.compile(
        r"学院|专业|学生姓名|学号|指导教师|提交日期|作者签名|签名|日期|"
        r"答辩|委员会|评分|成绩|密级")
    holes = []
    for line in body.splitlines():
        if not re.search(r"＿{3,}|（待填）|\(待填\)|\bTODO\b|XXX", line):
            continue
        # 中文排版爱在词间塞全角空格（「专　　业」），先抹平再判，否则漏匹配
        if _FORM_FIELD.search(re.sub(r"[　\s]", "", line)):
            continue
        holes.append(line.strip()[:70])
    if holes:
        facts["checks"].append({
            "id": "placeholder", "level": "error", "check": "integrity",
            "title": f"正文残留 {len(holes)} 处未填内容",
            "evidence": "命中行：\n" + "\n".join(f"- {h}" for h in holes[:5])})

    # ---- 8. 专有方法名有没有被安到概要里没有它的文献头上
    facts["checks"].extend(_check_term_credit(body, lit))
    # ---- 9. 同句的 rho 与 Top-3 重合数是否属于同一对方法
    facts["checks"].extend(_check_top3_overlap(body, exp))
    # ---- 10. 文献转述后面那些素材撑不住的延伸（否定式 / 题名级结论）
    facts["checks"].extend(_check_lit_overreach(body, lit))

    facts["ok"] = not any(c.get("level") == "error" for c in facts["checks"])
    return facts


def _salient(body: str, limit: int = 14000) -> str:
    """抽出「值得审」的句子：带数字、带引用、带统计说法、带图表引用的。
    全文一百多 KB 直接喂进去既贵又稀，审查官真正要看的是这些断言。"""
    sents = re.split(r"(?<=[。！？\n])", body)
    keep, seen = [], set()
    for s in sents:
        t = s.strip()
        if len(t) < 6:
            continue
        hot = (_FLOAT_RE.search(t) or _CITE_RE.search(t)
               or re.search(r"显著|未见显著|不支持|支持|假设|图\s*\d|表\s*\d|样本|比例|提升|下降", t))
        if hot and t not in seen:
            seen.add(t)
            keep.append(t)
    out = "".join(keep)
    return out[:limit]


# ---------------------------------------------------------------- 模型出证

def _parse_review_block(text: str) -> tuple[dict, str]:
    """从模型输出里取 ```review 块。取不到时如实说，不假装审过。"""
    m = re.search(r"```review\s*([\s\S]*?)```", text or "", re.I)
    if not m:
        # 退一步：找最后一个看起来像 {"findings": ...} 的块
        m2 = re.search(r"(\{[\s\S]*\"findings\"[\s\S]*\})", text or "")
        if not m2:
            return {}, "模型没有按契约输出 review 块"
        blob = m2.group(1)
    else:
        blob = m.group(1)
    try:
        obj = json.loads(blob.strip())
    except Exception as e:
        return {}, f"review 块不是合法 JSON：{type(e).__name__}"
    return (obj if isinstance(obj, dict) else {}), ""


_QUOTE_RE = re.compile(r"[「『“\"《]([^」』”\"》]{10,200})[」』”\"》]")
_PUNCT_ALL = re.compile(r"[\s，。；：、！？（）()\[\]【】「」“”\"'·—…,.;:!?\-_/\\|]")


def _norm_for_quote(s: str) -> str:
    return _PUNCT_ALL.sub("", s)


def _quote_supported(ev: str, body_norm: str) -> bool:
    """证据里引用的句子，正文里到底有没有。

    实测来源：审查官给出一条 error，标题是「第6章自述『尚未交代种子平均』」，
    引文「本章只完成了问题设定与假设陈述，尚未交代…」在正文里一个字都搜不到——
    那是它把别处的句式套过来的臆造引证。这种条目一旦算作 error 就会永久阻断交付，
    而它指向的问题并不存在，于是无论改多少轮都过不了。引文查不到就不许当硬阻断。
    """
    quotes = [q for q in _QUOTE_RE.findall(ev) if len(_norm_for_quote(q)) >= 10]
    if not quotes:
        return True  # 没引用整句，交给锚点规则去判
    return any(_norm_for_quote(q) in body_norm for q in quotes)


def _validate(obj: dict, body: str = "") -> tuple[list[dict], list[str]]:
    """契约校验：levels 合法、证据有锚点、引文可回查、条数受限、按严重度排序。

    「证据或沉默」在这里落成机械检查——evidence 里点不到文件/章节/位置的，
    一律丢弃并记账。宁可少报，不可错报。
    """
    raw = obj.get("findings") or []
    if not isinstance(raw, list):
        return [], ["findings 不是数组"]
    kept, dropped = [], []
    body_norm = _norm_for_quote(body) if body else ""
    rank = {"error": 0, "warn": 1, "ok": 2}
    for it in raw:
        if not isinstance(it, dict):
            dropped.append("非对象条目")
            continue
        lvl = str(it.get("level") or "").strip().lower()
        if lvl not in _LEVELS:
            dropped.append(f"level 非法：{lvl!r}")
            continue
        title = str(it.get("title") or "").strip()
        ev = str(it.get("evidence") or "").strip()
        if not title or not ev:
            dropped.append("title/evidence 为空")
            continue
        if lvl != "ok" and not _ANCHOR.search(ev):
            dropped.append(f"证据无锚点：{title[:30]}")
            continue
        if lvl != "ok" and body_norm and not _quote_supported(ev, body_norm):
            dropped.append(f"引文在正文中找不到（疑似臆造引证）：{title[:30]}")
            continue
        chk = str(it.get("check") or "").strip().lower()
        item = {"level": lvl, "title": title[:120], "evidence": ev[:1200]}
        if chk in _CHECKS:
            item["check"] = chk
        else:
            item["tag"] = str(it.get("tag") or chk or "other")[:40]
        kept.append(item)
    kept.sort(key=lambda x: rank[x["level"]])
    if len(kept) > MAX_FINDINGS:
        dropped.append(f"超出上限，截掉 {len(kept) - MAX_FINDINGS} 条")
        kept = kept[:MAX_FINDINGS]
    return kept, dropped


_EMPTY_NOTE = ("本轮没有可用的模型审查，因此**不对工作质量下任何判断**。"
               "下面只列确定性预检能算出来的事实；未列出的事项等于没查，不等于没问题。")


def _facts_to_findings(facts: dict) -> list[dict]:
    out = []
    for c in facts.get("checks") or []:
        item = {"level": c.get("level", "warn"),
                "title": c.get("title", ""),
                "evidence": c.get("evidence", ""),
                "source": "deterministic"}
        if c.get("check"):
            item["check"] = c["check"]
        out.append(item)
    return out


def review(out_dir: str | Path, scope: str = "", use_llm: bool = True) -> dict:
    """审查一个产物目录，返回 review/v1 结构并落盘为 08_review.json。"""
    out = Path(out_dir)
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    facts = collect_facts(out)
    det = _facts_to_findings(facts)

    findings: list[dict] = []
    note = ""
    llm_used, llm_err, dropped = False, "", []
    loaded_skills: list[str] = []

    paper_p = out / "06_paper" / "paper_full.md"
    body = ""
    if paper_p.exists():
        body, _, _ = _split_paper(paper_p.read_text(encoding="utf-8"))

    if use_llm and body:
        from engine import llm_client as LLM
        if LLM.available():
            sys_p = system_prompt()
            _, loaded_skills = load_skills()
            fact_lines = ["## 确定性预检已经算出来的事实", ""]
            fact_lines.append("指标：" + json.dumps(facts["metrics"], ensure_ascii=False))
            if det:
                fact_lines.append("")
                fact_lines.append("已确认的问题（可直接采用，也可复核后修正）：")
                for d in det:
                    fact_lines.append(f"- [{d['level']}] {d['title']}｜{d['evidence']}")
            else:
                fact_lines.append("预检没有发现结构性问题——这不等于没有问题。")
            user = (
                "## 审查范围\n" + (scope or "本次产出的全部内容（正文、图表、实验记录）") + "\n\n"
                + "\n".join(fact_lines)
                + "\n\n## 正文里的关键断言（含数字、引用、统计说法的句子）\n\n"
                + _salient(body)
                + "\n\n请按你的检查清单审查，输出契约块。"
            )
            try:
                txt = LLM.chat_text(user, system=sys_p, temperature=0.1,
                                    max_tokens=16384, timeout=300)
                obj, perr = _parse_review_block(txt)
                if obj:
                    findings, dropped = _validate(obj, body)
                    note = str(obj.get("note") or "").strip()
                    llm_used = True
                else:
                    llm_err = perr
            except Exception as e:  # noqa: BLE001
                llm_err = f"{type(e).__name__}: {e}"
        else:
            llm_err = "模型通道不可用"

    # 预检结论合并进来：模型没提到的，我们也不替它藏
    have = {(f["level"], f["title"][:30]) for f in findings}
    for d in det:
        if (d["level"], d["title"][:30]) not in have:
            findings.append(d)

    rank = {"error": 0, "warn": 1, "ok": 2}
    findings.sort(key=lambda x: rank.get(x["level"], 3))
    findings = findings[:MAX_FINDINGS]

    if not llm_used:
        note = _EMPTY_NOTE + (f"（未调用模型的原因：{llm_err}）" if llm_err else "")

    # note 的硬约束：不许声称无错
    if re.search(r"(没有(任何)?(问题|错误)|完全正确|无懈可击)", note):
        note = _EMPTY_NOTE

    errs = sum(1 for f in findings if f["level"] == "error")
    warns = sum(1 for f in findings if f["level"] == "warn")
    if not llm_used:
        # 没有模型参与就不给「没问题」这种话，最多说「预检没抓到结构性问题」
        verdict = ("预检发现阻断性问题" if errs else
                   ("预检发现待判定的疑点" if warns else "预检未抓到结构性问题（未做内容审查）"))
    else:
        verdict = ("存在阻断性问题" if errs else
                   ("有需要人判断的疑点" if warns else "本轮未发现可指证的问题"))

    rec = {
        "schema": SCHEMA,
        "out_dir": str(out),
        "generated_at": _now(),
        "llm_reviewed": llm_used,
        "llm_error": llm_err,
        "skills_loaded": loaded_skills,
        "counts": {"error": errs, "warn": warns, "ok": sum(1 for f in findings if f["level"] == "ok")},
        "verdict": verdict,
        "findings": findings,
        "note": note or _EMPTY_NOTE,
        "dropped": dropped[:10],
        "facts": facts["metrics"],
    }
    (out / "08_review.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    return rec


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("用法: reviewer.py <out_dir> [--facts-only]")
        return 2
    use_llm = "--facts-only" not in argv
    args = [a for a in argv if not a.startswith("--")]
    rec = review(args[0], use_llm=use_llm)
    print(json.dumps({k: rec[k] for k in
                      ("verdict", "counts", "llm_reviewed", "llm_error", "note")},
                     ensure_ascii=False, indent=2))
    for f in rec["findings"]:
        print(f"\n[{f['level']}] {f.get('check') or f.get('tag') or '-'} · {f['title']}")
        print("   " + f["evidence"].replace("\n", "\n   ")[:400])
    return 0


if __name__ == "__main__":
    sys.exit(main())
