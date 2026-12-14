#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""协作式科研助理会话引擎——「先聊清楚，批准了再干」。

借鉴 Apevon 科研助理（多轮盘清需求→人批准才开始）与 ZCODE 计划门
（计划即编辑边界：执行阶段只能做计划里写的事）。

会话状态机：
  collecting  —— 多轮聊需求；助理追问，直到信息够（或用户说「开始」）
  planning    —— 生成可审批计划（目标/数据/方法/指标/边界/验证）
  awaiting    —— 等人对计划表态：批准 / 要求修改 / 放弃
  running     —— 批准后交给已有流水线执行（本模块不自己跑实验）
  done        —— 执行完毕，结果进入质量判据卡环节

设计约束：
- 判断由 LLM 做（聊需求、写计划是语义任务），代码只管状态、落盘、校验；
- 计划是编辑边界：approved 计划落盘后带哈希，执行时若计划被改会校验出来；
- 无 LLM 时明确降级：给出「待补充信息清单」，绝不假装聊过。

产物（每个会话一个目录 out/_sessions/<sid>/）：
  dialog.json      对话记录
  plan.md          可审批计划（人可编辑）
  plan.json        机器版计划 + 哈希
  state.json       会话状态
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

SESSION_ROOT = ROOT / "out" / "_sessions"
SCHEMA = "assistant-session/v1"

STATES = ("collecting", "planning", "awaiting", "running", "done")

# 追问预算。模型每轮只问一个细节（先问数据、再问正类、再问折数），
# 实测能连问三轮还停在 collecting，build_plan 一直报「当前状态是 collecting」——
# 用户永远看不到计划，交互空间在第一步就堵死。所以轮数必须有上限。
MAX_CLARIFY_ROUNDS = 3

# 用户显式要求收口的说法。命中就不再追问，哪怕模型还想问。
_FORCE_RE = re.compile(
    r"开始|就这么办|就这样|出计划|别问了|不用问了|不要问了|你决定|按默认"
    r"|够了|可以了|先这样|动手吧|开跑"
)

# 追问用尽时的确定性兜底词表：模型不可用或不肯收口时，至少能拼出一份可审的计划，
# 而不是把人卡在对话里。
_METHOD_WORDS = (
    ("逻辑回归", ("逻辑回归", "logistic")),
    ("随机森林", ("随机森林", "random forest", "rf")),
    ("支持向量机", ("支持向量机", "svm", "支持向量")),
    ("K 近邻", ("knn", "k 近邻", "k近邻", "近邻")),
    ("决策树", ("决策树", "decision tree")),
    ("梯度提升", ("梯度提升", "gradient boosting", "xgboost", "lightgbm")),
    ("朴素贝叶斯", ("朴素贝叶斯", "naive bayes")),
    ("KMeans 聚类", ("kmeans", "k-means")),
    ("多层感知机", ("神经网络", "mlp", "多层感知")),
    ("线性回归", ("线性回归", "linear regression")),
)
_METRIC_WORDS = (
    ("F1", ("f1",)),
    ("AUC", ("auc", "roc")),
    ("召回率", ("召回", "recall")),
    ("准确率", ("准确率", "accuracy", "精确率")),
    ("R²", ("r2", "r²", "决定系数")),
)

# 数据集别名表：计划里的「数据来源」是人话（"sklearn 内置 iris 数据集（150 样本）"），
# 但执行端要的是能被 datasets.load_* 认出来的精确键。不规范化的话，
# approve 会把整句中文当数据集名传给流水线，实验加载必然失败。
_DATASET_ALIASES = (
    ("breast_cancer", ("breast_cancer", "breast cancer", "乳腺癌", "威斯康辛")),
    ("diabetes", ("diabetes", "糖尿病")),
    ("linnerud", ("linnerud",)),
    ("digits", ("digits", "手写数字", "数字识别")),
    ("wine", ("wine", "葡萄酒", "红酒")),
    ("iris", ("iris", "鸢尾")),
)
_FILE_RE = re.compile(r"[\w\-/\\:.]+\.(?:csv|parquet|xlsx?|json)(?:\?[^\s，。）]*)", re.I)


def normalize_dataset(text: str) -> str:
    """把计划里自然语言的数据来源收敛成可执行的键。

    认得 sklearn 内置名的中英文别名，认得 csv/parquet 文件路径；
    认不出来就原样返回——让别人自己报错，好过悄悄换一个数据集。
    """
    s = str(text or "").strip()
    if not s:
        return ""
    low = s.lower()
    m = _FILE_RE.search(s)
    if m:
        return m.group(0)
    for key, aliases in _DATASET_ALIASES:
        if any(a in low for a in aliases):
            return key
    return s

CHAT_SYSTEM = """你是科研助理，帮用户把一个模糊的研究想法聊成一份明确、可执行的论文计划。
像同行讨论一样自然追问，但不要挤牙膏：把当前还缺的所有关键信息合并成不超过 3 条一次问完，
不要每轮只抛一个问题让用户来回跑。

你需要盘清五件事：
1. 研究目标：到底要回答什么问题（mechanism 层面的，不是「研究一下 X」）
2. 数据：用什么数据（内置数据集名/自带 CSV/公开网址）
3. 方法：打算比较或验证哪些方法
4. 指标：怎么算「好」（accuracy / F1 / R2 等）
5. 边界：不做什么（避免范围膨胀）

不重要的细节（随机种子、正类定义、折数这类）不要纠缠：按该领域通行默认值处理，
在计划里写明即可，让人在批准时看到并有机会改。只有「换一个答案就完全变了」的
选择才值得停下来问。

当用户信息基本齐全、或用户明确说「开始/就这么办/生成计划」时，输出一个 JSON：
{"ready": true, "summary": "一段话复述确认的需求", "plan": {
  "objective": "研究问题", "data": "数据来源", "methods": ["方法1","方法2"],
  "metric": "主指标", "scope": "不做什么", "verification": "怎么验证结论可信"}}
信息不够时输出：
{"ready": false, "question": "把还缺的几项合并成一句话问出来"}

只输出 JSON，不要解释、不要 markdown 代码块。
中文回答。绝不编造数据集或方法——不确定的就追问用户，但不要为同一个问题反复问。"""

PLAN_SYSTEM = """把给定的需求整理成一份可执行的论文计划，输出严格 JSON：
{"objective":"...","data":"...","methods":["..."],"metric":"...",
 "scope":"本次不做什么","verification":"如何验证结论可信","steps":["步骤1","步骤2","步骤3"]}
只输出 JSON。中文。每个字段都要具体，不要「适当」「合理」这类空话。"""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _load_llm():
    from engine import llm_client as LLM
    return LLM


def _chat(system: str, user: str, max_tokens: int = 2000) -> tuple[dict, str]:
    """调 LLM 拿 JSON。返回 (obj, err)：obj 可用时为 dict，否则 {}；err 说明为什么没拿到。

    早先这里是 `except Exception: return {}`，把「模型没答」和「模型答坏了」都压成
    同一个空字典，上层只能猜，最后猜成「无模型可用」并盖上 deterministic 的戳——
    模型明明写了计划，却对外声称是规则拼的。现在把原因带出来，让上层说实话。
    """
    LLM = _load_llm()
    if not LLM.available():
        return {}, "LLM 不可用（缺 Key/依赖/熔断开路）"
    try:
        obj = LLM.chat_json(user, system=system, temperature=0.3,
                            max_tokens=max_tokens, strict=True)
    except Exception as e:  # noqa: BLE001
        return {}, f"{type(e).__name__}: {e}"
    if not isinstance(obj, dict) or not obj:
        return {}, "模型返回内容不是可用 JSON（可能被截断或结构不符）"
    return obj, ""


def _dir(sid: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_-]", "", sid)[:40]
    if not safe:
        raise ValueError("会话 id 不合法")
    return SESSION_ROOT / safe


def _read(p: Path, default):
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def create(topic: str = "") -> dict:
    """新建一个协作会话。"""
    sid = "s" + hashlib.sha1((topic + _now()).encode("utf-8")).hexdigest()[:10]
    d = _dir(sid)
    d.mkdir(parents=True, exist_ok=True)
    st = {"id": sid, "state": "collecting", "created": _now(), "updated": _now(),
          "topic": topic, "dialog": [], "plan_hash": "", "out_dir": ""}
    _write(d / "state.json", st)
    _write(d / "dialog.json", {"messages": []})
    return {"id": sid, "state": "collecting",
            "greeting": "说下你想研究什么方向？我会先跟你把问题、数据、方法聊清楚，"
                        "再给你一份计划——你批准了我才开跑。"}


def _fallback_question(state: dict, messages: list | None = None) -> dict:
    """无 LLM 时的确定性降级：列出还缺什么，不假装聊过。

    messages 由调用方传入本轮内存对话（含刚发的消息）；不传才回读磁盘。
    之前只读磁盘会在「append 后、写盘前」看到旧对话，误报缺信息。
    """
    dialog = messages if messages is not None else (
        _read(_dir(state["id"]) / "dialog.json", {}).get("messages") or [])
    user_said = " ".join(str(m.get("content") or "") for m in dialog
                         if m.get("role") == "user")
    missing = []
    if not user_said.strip():
        missing = ["研究目标", "数据来源"]
    else:
        if not re.search(r"\d|csv|数据集|iris|wine|breast|digits|load_|fetch_", user_said, re.I):
            missing.append("数据来源（内置数据集名，或自带 CSV）")
        if not re.search(r"准确|accuracy|f1|r2|指标|召回|AUC", user_said, re.I):
            missing.append("用什么指标判断好坏")
        if not re.search(r"比较|对比|回归|分类|聚类|模型|方法|KNN|逻辑回归|随机森林", user_said, re.I):
            missing.append("打算用哪些方法")
    return {"ready": False, "llm_available": False,
            "question": "（当前模型通道不可用，以下是根据你已说的确定性检查）"
                        + ("还缺：" + "、".join(missing) if missing
                           else "信息看起来够了，但模型不可用，无法生成计划——请配置 API 后重试。")}


def _asked_rounds(messages: list) -> int:
    """已经问过几轮。只数「没收敛」的助理回复，数完才知道预算还剩多少。"""
    n = 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        try:
            obj = json.loads(m.get("content") or "{}")
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict) and not obj.get("ready"):
            n += 1
    return n


_KNOWN_DATASETS = {key for key, _ in _DATASET_ALIASES}


def _guess_from_text(text: str, topic: str = "") -> dict:
    """从人话里确定性地抠出计划要素。只认得出确切的东西，认不出就留空——
    把整段话当数据集名，和瞎编一个名字一样糟。"""
    raw = str(text or "")
    low = raw.lower()
    out: dict = {}
    if topic.strip():
        out["objective"] = topic.strip()
    data = normalize_dataset(raw)
    if data and (data in _KNOWN_DATASETS or _FILE_RE.fullmatch(data)):
        out["data"] = data
    methods = [name for name, keys in _METHOD_WORDS if any(k in low for k in keys)]
    if methods:
        out["methods"] = methods
    for name, keys in _METRIC_WORDS:
        if any(k in low for k in keys):
            out["metric"] = name
            break
    return out


_FORCE_PLAN_SYSTEM = """用户已经要求立即出计划，不再接受任何追问。请依据下面的对话给出计划。
对话里没提到的部分，按该领域最通行的默认做法填上，不要留空、不要写「待确认」。
同时把「哪些项是默认值而不是用户明确说的」列进 notes，供审批时核对。输出严格 JSON：
{"objective":"...","data":"...","methods":["..."],"metric":"...",
 "scope":"本次不做什么","verification":"如何验证结论可信",
 "notes":["data 按默认取 ...","metric 按默认取 ..."]}
只输出 JSON。中文。"""

_PLAN_LABELS = {"objective": "研究问题", "data": "数据来源", "methods": "方法",
                "metric": "主指标", "scope": "边界", "verification": "验证方式"}


def _force_draft(st: dict, messages: list) -> tuple[dict, list]:
    """把已经聊到的内容强行收敛成一份计划草稿，返回 (draft, 未确认项)。

    两条路：先让模型据对话拍板；模型也不肯给就用确定性词表拼。
    无论哪条路，凡不是用户明确说过的字段都要记账——审批的人要看得见。
    """
    said = "\n".join(f"用户：{m.get('content')}" for m in messages if m.get("role") == "user")
    obj, _err = _chat(_FORCE_PLAN_SYSTEM, "对话如下：\n" + said, max_tokens=4096)

    draft: dict = {}
    notes: list[str] = []
    if isinstance(obj, dict):
        for k in ("objective", "data", "methods", "metric", "scope", "verification"):
            if obj.get(k):
                draft[k] = obj[k]
        notes = [str(x) for x in (obj.get("notes") or []) if str(x).strip()]

    filled: list[str] = []          # 由兜底填进去的字段
    guess = _guess_from_text(said + " " + str(st.get("topic") or ""), str(st.get("topic") or ""))
    for k, v in guess.items():
        if not draft.get(k):
            draft[k] = v
            filled.append(k)

    if not draft.get("scope"):
        draft["scope"] = "不扩题，不做计划外的方法与数据集"
        filled.append("scope")
    if not draft.get("verification"):
        draft["verification"] = "结论必须能对上真实实验数字；差异要给出稳定性证据"
        filled.append("verification")

    unresolved = list(notes)
    for k in filled:
        label = _PLAN_LABELS.get(k, k)
        if not any(label in n for n in unresolved):
            unresolved.append(label)
    return draft, unresolved


def send(sid: str, message: str) -> dict:
    """用户在 collecting 阶段发一条消息，返回助理回复。"""
    d = _dir(sid)
    st = _read(d / "state.json", None)
    if not st:
        return {"error": "会话不存在"}
    if st["state"] != "collecting":
        return {"error": f"当前状态是 {st['state']}，不能再聊需求；请先看计划或重开会话"}

    dialog = _read(d / "dialog.json", {"messages": []})
    dialog["messages"].append({"role": "user", "content": message, "ts": _now()})
    _write(d / "dialog.json", dialog)  # 切页时也能回看已提交的消息

    asked = _asked_rounds(dialog["messages"])       # 本轮之前已经问过几轮
    wants_plan = bool(_FORCE_RE.search(message))
    must_converge = wants_plan or asked >= MAX_CLARIFY_ROUNDS

    history = "\n".join(f"{'用户' if m['role']=='user' else '助理'}：{m['content']}"
                        for m in dialog["messages"][-12:])
    obj, err = _chat(CHAT_SYSTEM, "以下是目前的对话：\n" + history + "\n\n请给出下一步 JSON。")

    if obj and obj.get("ready"):
        st["state"] = "planning"
        st["confirmed"] = obj.get("summary") or ""
        st["draft"] = obj.get("plan") or {}
        # 记下这份草稿是模型聊出来的：后面出计划时若再调模型失败，
        # 来源要标成 model-draft 而不是 deterministic，否则等于否认模型已经做的判断。
        st["draft_source"] = "model" if st["draft"] else "rule"
        st["unresolved"] = []
        reply = {"ready": True, "summary": obj.get("summary") or "",
                 "llm_available": True, "note": "我整理好了，正在生成可审批计划…"}
    elif must_converge:
        # 模型还想问，但预算用尽或用户要求收口：不再问，直接拍一份能审的草稿，
        # 并把「哪些是默认值」摊开给人看——收敛不等于假装都聊定了。
        draft, unresolved = _force_draft(st, dialog["messages"])
        st["state"] = "planning"
        st["confirmed"] = ""
        st["draft"] = draft
        st["draft_source"] = "model" if obj else "rule"
        st["unresolved"] = unresolved
        st["converged_by"] = "user" if wants_plan else "budget"
        why = "你要求直接出计划" if wants_plan else f"已经聊了 {asked} 轮"
        reply = {"ready": True, "forced": True, "unresolved": unresolved,
                 "converged_by": st["converged_by"],
                 "summary": "；".join(
                     f"{_PLAN_LABELS.get(k, k)}：{('、'.join(map(str, v)) if isinstance(v, list) else v)}"
                     for k, v in draft.items() if k in _PLAN_LABELS),
                 "llm_available": bool(obj),
                 "note": f"{why}，我不再追问了，按现有信息成稿；"
                         f"标为未确认的地方请在批准前核对。"}
    elif not obj:
        reply = _fallback_question(st, dialog["messages"])
        reply["llm_available"] = False
        reply["llm_error"] = err
        st["draft_source"] = "rule"
        reply["remaining_rounds"] = max(0, MAX_CLARIFY_ROUNDS - asked - 1)
    else:
        reply = {"ready": False, "question": str(obj.get("question") or "能再具体说说吗？"),
                 "llm_available": True,
                 "asked_rounds": asked + 1,
                 "remaining_rounds": max(0, MAX_CLARIFY_ROUNDS - asked - 1)}

    dialog["messages"].append({"role": "assistant", "content": json.dumps(reply, ensure_ascii=False),
                               "ts": _now()})
    st["updated"] = _now()
    _write(d / "dialog.json", dialog)
    _write(d / "state.json", st)
    return reply


def build_plan(sid: str) -> dict:
    """planning → awaiting：生成计划并落盘，等人批准。"""
    d = _dir(sid)
    st = _read(d / "state.json", None)
    if not st:
        return {"error": "会话不存在"}
    if st["state"] != "planning":
        return {"error": f"当前状态是 {st['state']}，不能生成计划"}

    draft = st.get("draft") or {}
    # 对话阶段模型已经吐过六段（目标/数据/方法/指标/边界/验证）时，直接采用。
    # 再让模型「整理」一遍纯属多花一次调用，还平白多一次被截断的机会——
    # 中转站单次输出有硬上限，思考又要先吃掉一半预算，第二次问往往问不出东西。
    required = ("objective", "data", "methods", "metric")
    complete = all(str(draft.get(k) or "").strip() for k in required)

    obj, err = ({}, "")
    if not complete:
        obj, err = _chat(PLAN_SYSTEM, "需求如下：\n" + json.dumps(draft, ensure_ascii=False),
                         max_tokens=12288)

    if obj and obj.get("objective"):
        plan = {k: obj.get(k) for k in
                ("objective", "data", "methods", "metric", "scope", "verification", "steps")
                if k in obj}
        plan.setdefault("steps", ["解析需求", "检索文献", "跑实验", "成文", "质量判据卡评测"])
        provenance, filled_by = "model", "plan-pass"
    elif draft:
        plan = {
            "objective": str(draft.get("objective") or st.get("topic") or ""),
            "data": str(draft.get("data") or "待确认"),
            "methods": draft.get("methods") or ["待确认"],
            "metric": str(draft.get("metric") or "待确认"),
            "scope": str(draft.get("scope") or "不扩题，不做计划外的方法"),
            "verification": str(draft.get("verification") or "结论必须能对上真实实验数字"),
            "steps": ["解析需求", "检索文献", "跑实验", "成文", "质量判据卡评测"],
        }
        # complete 为真 → 六段都来自模型对话，来源就是 model；
        # 缺字段又没补上 → model-draft（模型谈了一部分），而不是 deterministic。
        # 把模型做的事说成规则兜底，等于对着审批人撒谎。
        if complete:
            provenance = "model"
        elif st.get("draft_source") == "model":
            provenance = "model-draft"
        else:
            provenance = "deterministic-draft"
        filled_by = "draft"
    else:
        # 完全没有模型参与：照实说，并点名缺什么
        plan = {
            "objective": str(st.get("topic") or ""),
            "data": "待确认",
            "methods": ["待确认"],
            "metric": "待确认",
            "scope": "不扩题，不做计划外的方法",
            "verification": "结论必须能对上真实实验数字",
            "steps": ["解析需求", "检索文献", "跑实验", "成文", "质量判据卡评测"],
        }
        provenance, filled_by = "deterministic-draft", ""

    # 数据集规范化：把「sklearn 内置 iris 数据集（150 样本）」收敛成 iris。
    # 这一步必须在算哈希之前，否则批准的计划和执行用的数据集不是同一个东西。
    plan["dataset_key"] = normalize_dataset(plan.get("data") or draft.get("data") or "")

    blob = json.dumps(plan, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    unresolved = st.get("unresolved") or []
    _write(d / "plan.json", {"plan": plan, "sha256": digest, "provenance": provenance,
                             "filled_by": filled_by, "llm_error": err, "created": _now(),
                             "unresolved": unresolved})
    (d / "plan.md").write_text(
        _render_plan(plan, provenance, digest, err, filled_by, unresolved),
        encoding="utf-8")
    st["state"] = "awaiting"
    st["plan_hash"] = digest
    st["updated"] = _now()
    _write(d / "state.json", st)
    return {"state": "awaiting", "plan": plan, "sha256": digest,
            "provenance": provenance, "filled_by": filled_by, "llm_error": err,
            "unresolved": unresolved, "md_path": str(d / "plan.md")}


def _render_plan(plan: dict, provenance: str, digest: str, llm_error: str = "",
                 filled_by: str = "", unresolved: list | None = None) -> str:
    _pv = {"model": "模型生成", "model-draft": "模型对话草稿 · 规划阶段未能整理完整",
           "deterministic-draft": "规则兜底 · 本轮没有模型参与"}
    _by = {"draft": "（六段在对话中谈定，计划直接采用）",
           "plan-pass": "（规划阶段由模型整理）"}
    L = ["# 研究计划（待批准）", "",
         f"- 生成来源：{_pv.get(provenance, provenance)}{_by.get(filled_by, '')}",
         f"- 计划编号：{digest[:12]}", ""]
    if unresolved:
        # 追问用尽或用户要求直接出计划时，这些字段是按默认值填的，不是聊定的。
        # 不说清楚，批准的人会以为每一项都经过确认。
        L += [f"> **未确认项**（按通用默认填写）：{'、'.join(str(x) for x in unresolved)}。",
              "> 批准前请核对；要改直接改下面字段，改完重新提交审批。", ""]
    if llm_error:
        L += [f"> 规划阶段的模型调用未成功：`{llm_error}`", ""]
    labels = {"objective": "研究问题", "data": "数据来源", "methods": "方法",
              "metric": "主指标", "scope": "本次不做（边界）",
              "verification": "怎么验证结论", "steps": "执行步骤"}
    for k, label in labels.items():
        v = plan.get(k)
        if isinstance(v, list):
            v = "、".join(str(x) for x in v)
        L += [f"## {label}", "", str(v or "（待补充）"), ""]
        if k == "data" and plan.get("dataset_key") and plan["dataset_key"] != v:
            L += [f"> 执行时实际加载：`{plan['dataset_key']}`", ""]
    L += ["---", "", "批准后才开始执行；计划是编辑边界，执行阶段不得做计划外的事。",
          "若要改计划，直接编辑本文件后重新提交审批。"]
    return "\n".join(L)


def approve(sid: str, note: str = "") -> dict:
    """awaiting → running：人批准计划，校验计划未被私下改动。"""
    d = _dir(sid)
    st = _read(d / "state.json", None)
    if not st:
        return {"error": "会话不存在"}
    if st["state"] != "awaiting":
        return {"error": f"当前状态是 {st['state']}，没有待批准的 plan"}
    rec = _read(d / "plan.json", {})
    plan = rec.get("plan") or {}
    digest = hashlib.sha256(json.dumps(plan, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if digest != st.get("plan_hash"):
        return {"error": "计划已被改动，请重新生成审批（防止执行了未经批准的版本）"}
    st["state"] = "running"
    st["approved_at"] = _now()
    st["approval_note"] = note[:300]
    st["updated"] = _now()
    _write(d / "state.json", st)
    return {"state": "running", "plan": plan, "approval_note": note,
            "message": "计划已批准，可以交给流水线执行。执行期间不得超出计划边界。"}


def revise(sid: str, instruction: str) -> dict:
    """awaiting → planning：人要求改计划，带着意见回到规划阶段。"""
    d = _dir(sid)
    st = _read(d / "state.json", None)
    if not st or st["state"] != "awaiting":
        return {"error": "没有待修改的计划"}
    obj, err = _chat(PLAN_SYSTEM, "原计划：\n" + json.dumps(st.get("draft") or {}, ensure_ascii=False)
                     + "\n\n用户修改意见：" + instruction + "\n\n输出修订后的计划 JSON。",
                     max_tokens=12288)
    if obj:
        st["draft"] = obj
        st["draft_source"] = "model"
    else:
        st.setdefault("revisions", []).append(instruction[:300])
    st["state"] = "planning"
    st["updated"] = _now()
    _write(d / "state.json", st)
    return {"state": "planning", "applied": bool(obj), "llm_error": err,
            "note": ("已按你的意见回到规划阶段，马上给你新版计划" if obj else
                     "没能让模型重写计划（" + err + "），意见已记下；你可以直接改 plan.md 后重新提交。")}


def finish_run(sid: str, state: str, out_dir: str, error: str = "") -> None:
    d = _dir(sid)
    st = _read(d / "state.json", None)
    if st and st.get("state") == "running":
        st.update(state=state, out_dir=out_dir, run_error=error, updated=_now())
        _write(d / "state.json", st)


def status(sid: str) -> dict:
    d = _dir(sid)
    st = _read(d / "state.json", None)
    if not st:
        return {"error": "会话不存在"}
    dialog = _read(d / "dialog.json", {}).get("messages") or []
    rec = _read(d / "plan.json", {})
    # 有计划文件就以落盘版本为准；state.draft 只是规划阶段的中间草稿。
    plan = (rec.get("plan") if rec else None) or (st.get("draft") or {})
    return {"id": sid, "state": st["state"], "updated": st.get("updated"),
            "topic": st.get("topic", ""), "messages": dialog,
            "n_messages": len(dialog), "plan": plan,
            "provenance": rec.get("provenance", ""),
            "plan_sha256": rec.get("sha256", ""),
            "plan_llm_error": rec.get("llm_error", ""),
            # 未确认项与收敛原因要能传到界面：否则审批的人不知道哪些字段是默认值
            "unresolved": rec.get("unresolved") or st.get("unresolved") or [],
            "converged_by": st.get("converged_by", ""),
            "out_dir": st.get("out_dir", "")}


def list_sessions() -> list[dict]:
    if not SESSION_ROOT.exists():
        return []
    out = []
    for d in sorted(SESSION_ROOT.glob("s*")):
        st = _read(d / "state.json", None)
        if st:
            out.append({"id": st["id"], "state": st["state"],
                        "topic": st.get("topic", ""), "updated": st.get("updated", "")})
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("用法: assistant.py new [主题] / send <sid> <消息> / plan <sid> / "
              "approve <sid> / revise <sid> <意见> / status <sid> / list")
        return 2
    cmd = argv[0]
    if cmd == "new":
        print(json.dumps(create(argv[1] if len(argv) > 1 else ""), ensure_ascii=False, indent=2))
    elif cmd == "send" and len(argv) >= 3:
        print(json.dumps(send(argv[1], argv[2]), ensure_ascii=False, indent=2))
    elif cmd == "plan" and len(argv) >= 2:
        print(json.dumps(build_plan(argv[1]), ensure_ascii=False, indent=2))
    elif cmd == "approve" and len(argv) >= 2:
        print(json.dumps(approve(argv[1], argv[2] if len(argv) > 2 else ""),
                         ensure_ascii=False, indent=2))
    elif cmd == "revise" and len(argv) >= 3:
        print(json.dumps(revise(argv[1], argv[2]), ensure_ascii=False, indent=2))
    elif cmd == "status" and len(argv) >= 2:
        print(json.dumps(status(argv[1]), ensure_ascii=False, indent=2))
    elif cmd == "list":
        print(json.dumps(list_sessions(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
