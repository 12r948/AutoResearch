"""Chris 文献助手。独立运行：python web/lit_chat.py（仅标准库 HTTP 服务）。

项目原有 agent 延迟导入；缺少项目依赖时，导入/编辑/界面仍然可用。
所有写作修改先在产物目录的 .chris 工作副本中预览，用户应用后才替换产物。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
TOKEN = secrets.token_urlsafe(32)
WEB_PORT = os.environ.get("PORT") or os.environ.get("WEB_PORT") or "5000"
ALLOWED_ORIGINS = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
                   for port in {"5000", "5078", WEB_PORT}}
JOBS: dict[str, dict] = {}
GUARD = threading.RLock()
REVIEW_LOCK = threading.RLock()
BUSY: set[str] = set()
ARTIFACTS = ["task_spec.json", "01_literature.json", "02_hypotheses.json",
             "03_experiment.json", "04_review.json", "04_literature_review.json",
             "06_paper/paper_full.md", "07_eval_verdict.json",
             "06_paper/07_eval_verdict.json", "06_paper/REVIEW_ROUNDS.json",
             "06_paper/DELIVERY_STATUS.json"]
FIELDS = ("title", "authors", "venue", "year", "url", "abstract", "id")
HYP_KEYS = ("sub_hypotheses", "hypothesis_statement", "research_question")
SOURCE_DIRS = {"web", "agents", "engine", "paper", "memory", "data", "docs",
               "tests", "scripts", "examples", "extras", "corpus"}


class UserError(Exception):
    pass


def load(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else default


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    temp = path.with_name(path.name + ".chris-tmp")
    temp.write_text(content, encoding="utf-8")
    os.replace(temp, path)


def output_dir(value: str) -> Path:
    p = Path(value or "out_chris")
    p = ROOT / p if not p.is_absolute() else p
    # Check the lexical route before resolve() hides a directory alias.
    try:
        route = p.absolute().relative_to(ROOT)
    except ValueError:
        raise UserError("产物目录必须位于 AutoResearch 项目内。") from None
    cursor = ROOT
    for part in route.parts:
        cursor = cursor / part
        if cursor.is_symlink() or (hasattr(cursor, "is_junction") and cursor.is_junction()):
            raise UserError("产物目录不能经过符号链接或目录联接。")
    p = p.resolve()
    try:
        rel = p.relative_to(ROOT)
    except ValueError:
        raise UserError("产物目录必须位于 AutoResearch 项目内。") from None
    if not rel.parts or any(s.startswith(".") for s in rel.parts) or rel.parts[0] in SOURCE_DIRS:
        raise UserError("请选择独立的产物目录（例如 out_chris），不能使用源码目录。")
    if not rel.parts[0].startswith("out_") and not (p / "task_spec.json").is_file():
        raise UserError("新目录名称请以 out_ 开头；已有任务目录需含 task_spec.json。")
    files(p)
    state = p / ".chris"
    if state.exists():
        if state.is_symlink() or (hasattr(state, "is_junction") and state.is_junction()):
            raise UserError("Chris 状态目录不能是链接。")
        files(state)
    return p


def files(folder: Path) -> dict[str, Path]:
    result = {}
    if not folder.exists():
        return result
    for current, dirs, names in os.walk(folder, followlinks=False):
        parent = Path(current)
        dirs[:] = [d for d in dirs if d != ".chris"]
        for child in [parent / d for d in dirs] + [parent / n for n in names]:
            if child.is_symlink() or (hasattr(child, "is_junction") and child.is_junction()):
                raise UserError("产物含符号链接或目录联接，请先移除链接。")
        for name in names:
            p = parent / name
            result[p.relative_to(folder).as_posix()] = p
    return result


def fingerprint(folder: Path) -> dict[str, str]:
    return {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in files(folder).items()}


def tree_copy(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for name, p in files(src).items():
        target = dst / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)


def normal(p: dict, source="manual") -> dict:
    if not isinstance(p, dict):
        raise UserError("每篇文献应为字段对象。")
    row = {str(k): v for k, v in p.items() if not str(k).startswith("_")}
    for k in FIELDS:
        v = row.get(k, "")
        row[k] = ", ".join(map(str, v)) if isinstance(v, list) else str(v or "").strip()
    row.setdefault("source", source)
    row["id"] = row["id"] or row["url"] or "manual:" + hashlib.sha256(
        (row["title"] + row["authors"] + row["year"]).encode()).hexdigest()[:20]
    return row


def dedupe(rows: list[dict]) -> list[dict]:
    seen, result = set(), []
    for row in rows:
        p = normal(row)
        doi = re.search(r"10\.\d{4,9}/[^\s]+", str(p.get("doi") or p["url"]), re.I)
        ax = arxiv_id(p["id"]) or arxiv_id(p["url"])
        key = ("doi:" + doi[0].lower().rstrip("./") if doi else
               "arxiv:" + re.sub(r"v\d+$", "", ax) if ax else
               "title:" + re.sub(r"\W", "", p["title"]).lower() if p["title"] else p["id"])
        if key not in seen:
            seen.add(key)
            result.append(p)
    return result


def arxiv_id(text: str) -> str:
    m = re.fullmatch(r"(?:arxiv:\s*|(?:https?://)?(?:export\.)?arxiv\.org/(?:abs|pdf)/)?(\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)(?:\.pdf)?(?:[?#].*)?", text.strip(), re.I)
    return m[1] if m else ""


def remote(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "AutoResearch-Chris/1.0"})
    with urllib.request.urlopen(req, timeout=18) as response:
        data = response.read(4_000_001)
    if len(data) > 4_000_000:
        raise UserError("元数据响应过大。")
    return data


def parse_line(line: str, online=True) -> dict:
    raw = line.strip()
    ax = arxiv_id(raw)
    doi = re.search(r"10\.\d{4,9}/[^\s]+", raw, re.I)
    p = {k: "" for k in FIELDS}
    p["raw_input"] = raw
    if ax:
        p.update(id="https://arxiv.org/abs/" + ax, url="https://arxiv.org/abs/" + ax)
        if online:
            try:
                import literature
                rows = literature._parse_entries(remote("https://export.arxiv.org/api/query?" +
                    urllib.parse.urlencode({"id_list": ax})).decode("utf-8"))
                if rows and rows[0].get("title", "").lower() != "error":
                    p.update(rows[0])
                else:
                    p["metadata_warning"] = "arXiv 未返回该编号，原信息已保留。"
            except Exception:
                p["metadata_warning"] = "arXiv 元数据暂不可用，编号已保留，可手动编辑。"
    elif doi:
        value = doi[0].rstrip(".,;，。")
        p.update(doi=value, id="https://doi.org/" + value, url="https://doi.org/" + value)
        if online:
            try:
                msg = json.loads(remote("https://api.crossref.org/works/" +
                    urllib.parse.quote(value, safe="")))["message"]
                dates = msg.get("published", msg.get("issued", {})).get("date-parts", [[]])
                p.update(title=(msg.get("title") or [""])[0],
                         authors=", ".join(" ".join(filter(None, [a.get("given"), a.get("family")]))
                                           for a in msg.get("author", [])),
                         venue=(msg.get("container-title") or [""])[0],
                         year=str(dates[0][0]) if dates and dates[0] else "",
                         abstract=html.unescape(re.sub(r"<[^>]+>", "", msg.get("abstract", ""))))
            except Exception:
                p["metadata_warning"] = "Crossref 元数据暂不可用，DOI 已保留，可手动编辑。"
    else:
        parts = [s.strip() for s in re.split(r"[,，]", raw)]
        if len(parts) >= 3 and re.fullmatch(r"\d{4}", parts[-1]):
            p.update(authors=parts[0], title=", ".join(parts[1:-1]), year=parts[-1])
        else:
            p["title"] = raw
    return normal(p)


def parse_bib(text: str) -> list[dict]:
    """Balanced braces, quoted values, comments, strings and # concatenation; no deps."""
    text = re.sub(r"(?m)(?<!\\)%[^\n]*", "", text)
    pos, rows, macros = 0, [], {}

    def skip(i):
        while i < len(text) and (text[i].isspace() or text[i] == ","):
            i += 1
        return i

    def value(i):
        i = skip(i)
        if i >= len(text):
            raise UserError("BibTeX 字段未结束。")
        if text[i] in '{"':
            opening, start = text[i], i + 1
            depth, i = 1, i + 1
            while i < len(text):
                if text[i] == "\\":
                    i += 2
                    continue
                if opening == '"' and text[i] == '"' and depth == 1:
                    return text[start:i], i + 1
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if opening == "{" and depth == 0:
                        return text[start:i], i + 1
                i += 1
            raise UserError("BibTeX 花括号或引号未闭合。")
        m = re.match(r"[^\s,}()#]+", text[i:])
        if not m:
            raise UserError("BibTeX 字段值无效。")
        return macros.get(m[0].lower(), m[0]), i + len(m[0])

    while True:
        match = re.search(r"@(\w+)\s*([{(])", text[pos:])
        if not match:
            break
        kind = match[1].lower()
        end = "}" if match[2] == "{" else ")"
        pos += match.end()
        if kind in {"comment", "preamble"}:
            # Skip balanced contents, including nested @ text inside comments.
            depth = 1
            while pos < len(text) and depth:
                if text[pos] == match[2]:
                    depth += 1
                elif text[pos] == end:
                    depth -= 1
                pos += 1
            continue
        key = ""
        if kind != "string":
            comma = text.find(",", pos)
            if comma < 0:
                raise UserError("BibTeX 条目缺少引用键或逗号。")
            key, pos = text[pos:comma].strip(), comma + 1
        fields = {}
        while True:
            pos = skip(pos)
            if pos >= len(text):
                raise UserError("BibTeX 条目未闭合。")
            if text[pos] == end:
                pos += 1
                break
            m = re.match(r"([\w-]+)\s*=\s*", text[pos:])
            if not m:
                raise UserError("BibTeX 字段格式错误。")
            name = m[1].lower()
            pos += m.end()
            item, pos = value(pos)
            while True:
                nxt = pos
                while nxt < len(text) and text[nxt].isspace():
                    nxt += 1
                if nxt >= len(text) or text[nxt] != "#":
                    break
                more, pos = value(nxt + 1)
                item += more
            fields[name] = re.sub(r"[{}]", "", item).replace(r"\&", "&")
        if kind == "string":
            macros.update(fields)
        elif kind in {"article", "inproceedings", "misc"}:
            doi = fields.get("doi", "")
            rows.append(normal({"title": fields.get("title", ""),
                "authors": re.sub(r"\s+and\s+", ", ", fields.get("author", "")),
                "venue": fields.get("journal") or fields.get("booktitle", ""),
                "year": fields.get("year", ""), "doi": doi,
                "url": fields.get("url") or ("https://doi.org/" + doi if doi else ""),
                "abstract": fields.get("abstract", ""), "bibtex_key": key}, "bibtex"))
    return dedupe(rows)


def llm_json(prompt: str, max_tokens=4000) -> dict:
    from engine import llm_client as llm
    try:
        result = llm.chat_json(prompt, system=llm.FACT_FIRST_SYSTEM,
                               temperature=0.2, max_tokens=max_tokens, timeout=60)
    except Exception:
        raise UserError("LLM 不可用：请检查项目 .env 的 Key、接口地址、模型及 openai 依赖；未应用任何修改。") from None
    if not result:
        raise UserError("LLM 没有返回有效 JSON，请重试或检查模型配置。")
    return result


def event(job: dict, message: str, papers=None):
    with GUARD:
        job["events"].append({"message": message, "time": time.strftime("%H:%M:%S")})
        if papers:
            job["papers"] = dedupe(job["papers"] + papers)


def submit(action, data: dict, mutating=False) -> dict:
    out = output_dir(data.get("out_dir", ""))
    ident = secrets.token_hex(12)
    with GUARD:
        if mutating and str(out) in BUSY:
            raise UserError("Chris 正在处理这个目录，请等当前任务完成。")
        if mutating:
            BUSY.add(str(out))
        job = {"id": ident, "status": "running", "events": [], "papers": [], "out_dir": str(out)}
        JOBS[ident] = job

    def runner():
        try:
            result = action(job, out, data)
            with GUARD:
                job["result"] = result or {}
                job["status"] = "done"
        except Exception as exc:
            message = str(exc) if isinstance(exc, UserError) else "任务失败：" + type(exc).__name__ + "。请检查项目依赖及产物格式。"
            event(job, message)
            with GUARD:
                job["error"], job["status"] = message, "failed"
        finally:
            with GUARD:
                if mutating:
                    BUSY.discard(str(out))
    threading.Thread(target=runner, daemon=True).start()
    return {"job_id": ident}


def search_job(job, out, data):
    query = str(data.get("query", "")).strip()
    if not query:
        raise UserError("请输入检索主题。")
    limit = max(1, min(40, int(data.get("max_results", 8))))
    event(job, "Chris 正在把需求拆成英文 arXiv 检索词；arXiv 是预印本库，不保证期刊等级。")
    try:
        response = llm_json("将以下文献需求拆成 1–3 条英文 arXiv 关键词。只输出 {\"queries\":[\"English keywords\"]}。\n" + query)
        queries = response.get("queries")
        if not isinstance(queries, list):
            queries = []
        queries = [q.strip() for q in queries if isinstance(q, str) and q.strip() and not re.search(r"[\u4e00-\u9fff]", q)][:3]
        if not queries:
            raise UserError("未能得到英文检索词，请直接输入英文关键词。")
    except UserError as exc:
        if re.search(r"[\u4e00-\u9fff]", query):
            raise UserError(str(exc) + " 中文需求须先翻译，请配置 LLM 或改用英文关键词。") from None
        queries = [query]
        event(job, str(exc) + " 本次直接使用输入的英文检索词。")
    import literature
    with tempfile.TemporaryDirectory(prefix="chris-search-") as temp:
        for index, q in enumerate(queries):
            event(job, "检索中：" + q)
            try:
                rows = literature.build_literature(q, Path(temp) / f"{index}.json", max_results=limit)
                # Publish each completed response immediately, before the next query.
                for p in rows:
                    event(job, "抓到：" + p.get("title", "（无标题）"), [p])
            except Exception:
                event(job, "arXiv 暂不可用；可重试，或用手动粘贴 / BibTeX 继续。")
    return {"message": f"检索完成，返回 {len(job['papers'])} 篇；请勾选并确认。", "queries": queries}


def import_job(job, out, data):
    if data.get("kind") == "bibtex":
        rows = parse_bib(str(data.get("text", "")))
        for p in rows:
            event(job, "已导入：" + (p["title"] or p.get("bibtex_key", "")), [p])
    else:
        lines = [s.strip() for s in str(data.get("text", "")).splitlines() if s.strip()]
        if len(lines) > 300:
            raise UserError("单次最多导入 300 行。")
        for line in lines:
            p = parse_line(line)
            event(job, p.get("metadata_warning") or "已导入：" + (p["title"] or p["id"]), [p])
    return {"message": f"导入完成，共 {len(job['papers'])} 篇；尚未写入正式文献文件。"}


def workspace(job: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    state = out / ".chris"
    if state.is_symlink() or (hasattr(state, "is_junction") and state.is_junction()):
        raise UserError("Chris 状态目录不能是链接。")
    base = out / ".chris" / "proposals" / job["id"]
    work = base / "work"
    before = fingerprint(out)
    tree_copy(out, work)
    if before != fingerprint(out):
        raise UserError("外部流水线正在改写产物，请暂停后再创建预览。")
    write(base / "base.json", before)
    return base, work


def invalidate(work: Path, stage: str):
    targets = []
    if stage == "spec":
        targets += ["02_hypotheses.json", "03_experiment.json", "04_review.json", "04_literature_review.json"]
    elif stage == "hypotheses":
        targets += ["03_experiment.json", "04_review.json"]
    elif stage == "experiment":
        targets += ["03_experiment.json", "04_review.json"]
    elif stage == "literature":
        targets += ["04_review.json", "04_literature_review.json"]
    targets += ["07_gate_report.json", "07_gate_approvals.json", "05_lit_feedback.json"]
    if stage != "paper":
        targets += ["06_paper", "07_eval_verdict.json", "GATES.json", "gates.json"]
        if stage in {"spec", "hypotheses", "experiment"}:
            targets += ["results", "plots"]
    else:
        targets += ["07_eval_verdict.json", "04_review.json", "GATES.json", "gates.json"]
        for name in files(work):
            if name.startswith("06_paper/") and Path(name).suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg", ".gif"} and name not in {"06_paper/paper_full.md", "06_paper/WRITE_STATUS.json"}:
                targets.append(name)
    for name in targets:
        p = work / name
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()


def preview(job, out, base, work, message, location=""):
    # Agents embed their output directory in JSON/Markdown. Rebase new paths to
    # the eventual destination before review so applied results never point at a draft.
    def rebase(value):
        if isinstance(value, str):
            return value.replace(str(work), str(out)).replace(work.as_posix(), out.as_posix())
        if isinstance(value, list):
            return [rebase(v) for v in value]
        if isinstance(value, dict):
            return {k: rebase(v) for k, v in value.items()}
        return value

    for name, p in files(work).items():
        if p.suffix == ".json":
            value = load(p)
            updated = rebase(value)
            if updated != value:
                write(p, updated)
        elif p.suffix == ".md":
            original = p.read_bytes().decode("utf-8")
            updated = rebase(original)
            if updated != original:
                p.write_bytes(updated.encode("utf-8"))
    old = load(base / "base.json", {})
    new = fingerprint(work)
    changes = []
    for name in sorted(old.keys() | new.keys()):
        if old.get(name) == new.get(name):
            continue
        entry = {"file": name, "change": "新增" if name not in old else "失效/移除" if name not in new else "修改"}
        if Path(name).suffix in {".json", ".md"}:
            before = (out / name).read_text(encoding="utf-8-sig") if name in old else ""
            after = (work / name).read_text(encoding="utf-8-sig") if name in new else ""
            entry["before"], entry["after"] = before[:16000], after[:16000]
            if len(before) > 16000 or len(after) > 16000:
                entry["truncated"] = True
                entry["total_chars"] = {"before": len(before), "after": len(after)}
        changes.append(entry)
    result = {"proposal_id": job["id"], "message": message, "location": location,
              "changes": changes, "next": "应用后可点「继续缺失阶段」；也可撤销最近一次应用。"}
    write(base / "proposal.json", result)
    write(base / "ready.json", fingerprint(work))
    event(job, "预览已生成，正式产物尚未更改。")
    return result


def confirm_job(job, out, data):
    rows = dedupe(data.get("papers") or [])
    if not rows:
        raise UserError("请至少选择一篇文献。")
    if len(rows) > 300:
        raise UserError("单次最多确认 300 篇文献。")
    base, work = workspace(job, out)
    topic = str(data.get("topic") or load(work / "task_spec.json", {}).get("title") or "")
    from agents import literature_gather_agent as gather
    from agents import literature_agent as la
    from agents import literature_review_agent as review
    from engine import llm_client as llm
    available = llm.available()
    if available:
        event(job, "复用 GatherAgent 逐篇阅读摘要并补字段。")
        cache = work / "0x_screen_cache.json"
        if cache.exists():
            cache.unlink()  # Edited metadata must never inherit an obsolete reading.
        screen = gather._lm_read_screen(topic, rows, work, max_papers=len(rows),
                   max_calls=(len(rows) + 11) // 12, deadline=time.time() + 240)
        read_count = gather._apply_screen(rows, screen)
        gather._add_gists(topic, rows, max_papers=len(rows))
        event(job, f"已完成 {read_count}/{len(rows)} 篇摘要阅读。未读条目保留并标明。")
    else:
        event(job, "LLM Key 未配置、无效或项目 openai 依赖不可用；保留元数据，未读字段留空，不伪造阅读结果。")
    # Reuse the project's field enrichment, preserving the user's entire selection.
    la.select_by_role(rows, topic, max_total=len(rows))
    for p in rows:
        p.setdefault("gist_cn", "")
        p.setdefault("llm_usable_in", "")
        p.setdefault("confidence", "keyword_only")
    invalidate(work, "literature")
    write(work / "01_literature.json", {"papers": rows})
    write(work / "04_literature_review.json", review.run(topic, rows))
    return preview(job, out, base, work, f"已整理 {len(rows)} 篇文献；应用后保存至 01_literature.json。")


def run_step(job, work, name):
    """Run existing agents with task-local memory, without main-run overwrite effects."""
    from memory.store import MemoryStore
    store = MemoryStore(work / ".chris" / "runstate")
    event(job, "运行现有阶段：" + name)
    if name == "experiment":
        from agents import experiment_agent
        result = experiment_agent.run(load(work / "task_spec.json", {}), work / "03_experiment.json", store=store)
        if result.get("error"):
            raise UserError("实验运行失败：" + str(result["error"])[:350])
    elif name == "write":
        from agents import writing_agent
        result = writing_agent.run(work, work / "task_spec.json", store=store, timeout=1800)
        if result["returncode"]:
            raise UserError("论文生成失败：" + str(result.get("stderr", ""))[-500:])
        import auto_research
        auto_research.mark_delivery(work, result.get("llm_written"))
    elif name == "eval":
        from agents import eval_agent
        result = eval_agent.run(work / "06_paper/paper_full.md",
            lit_candidates=load(work / "01_literature.json", {}).get("papers", []), store=store,
            out_path=work / "06_paper/07_eval_verdict.json")
        if not result:
            raise UserError("论文评审未生成评分结果。")
    elif name == "review":
        from agents import paper_review_agent
        import engine.feedback as feedback
        import engine.selection_ledger as ledger
        with REVIEW_LOCK:
            old_ledger, old_cases, old_preferences = feedback.LEDGER, feedback.CASES, ledger.PREF_PATH
            local = work / ".chris" / "runstate" / "project-review"
            try:
                feedback.LEDGER, feedback.CASES = local / "feedback.jsonl", local / "regression_cases.json"
                ledger.PREF_PATH = local / "lit_preferences.json"
                result = paper_review_agent.run(work / "06_paper/paper_full.md", work / "06_paper",
                                                load(work / "06_paper/07_eval_verdict.json", {}))
                write(work / "04_review.json", result)
            finally:
                feedback.LEDGER, feedback.CASES, ledger.PREF_PATH = old_ledger, old_cases, old_preferences
    else:
        raise UserError("未知流水线阶段。")


def continue_job(job, out, data):
    base, work = workspace(job, out)
    spec = load(work / "task_spec.json", {})
    if not spec:
        topic = str(data.get("topic", "")).strip()
        if not topic:
            raise UserError("目录缺少 task_spec.json，请填写研究主题或加载已有任务目录。")
        event(job, "复用现有题目解析器生成任务规格。")
        from engine.topic_parser import assemble_title_spec
        spec = assemble_title_spec(topic)
        write(work / "task_spec.json", spec)
    if not (work / "01_literature.json").exists():
        raise UserError("请先检索 / 导入文献，勾选并应用文献预览。")
    if not (work / "02_hypotheses.json").exists():
        write(work / "02_hypotheses.json", {k: spec.get(k, [] if k == "sub_hypotheses" else "") for k in HYP_KEYS})
        event(job, "已按任务规格生成假设产物。")
    else:
        hyp = load(work / "02_hypotheses.json", {})
        spec.update({k: hyp[k] for k in HYP_KEYS if k in hyp})
        write(work / "task_spec.json", spec)
    if not (work / "03_experiment.json").exists():
        from paper.thesis_template import is_experimental
        if is_experimental(spec.get("paper_type", "method_comparison")):
            run_step(job, work, "experiment")
        else:
            write(work / "03_experiment.json", {"paper_type": spec.get("paper_type"),
                "task_type": spec.get("paper_type"), "metrics": [], "best_method": None,
                "analysis": {"seed_variance": {}}, "note": "非实验论文，按现有类型注册表跳过实验。"})
    if not (work / "04_literature_review.json").exists():
        from agents import literature_review_agent
        write(work / "04_literature_review.json", literature_review_agent.run(
            spec.get("title", ""), load(work / "01_literature.json", {}).get("papers", [])))
    if not (work / "06_paper/paper_full.md").exists():
        run_step(job, work, "write")
    if not (work / "06_paper/paper_full.docx").exists():
        event(job, "复用论文生成器导出已修改的 Markdown，不重写正文。")
        from paper.generate_paper import md_to_docx
        md = work / "06_paper/paper_full.md"
        md_to_docx(md.read_text(encoding="utf-8"), md.with_suffix(".docx"), md.parent)
    if not (work / "06_paper/07_eval_verdict.json").exists():
        run_step(job, work, "eval")
    if not (work / "04_review.json").exists():
        run_step(job, work, "review")
    import auto_research
    from engine import gates
    auto_research.mark_delivery(work)
    gates.refresh(work)
    return preview(job, out, base, work, "缺失阶段已在工作副本执行完成；请查看结果后应用。")


def locate(text: str, section: str, paragraph: int = 0, exact: str = "") -> tuple[int, int]:
    if exact:
        if text.count(exact) != 1:
            raise UserError("选中的原文需在文件中唯一出现；请扩大选中范围。")
        start = text.index(exact)
        return start, start + len(exact)
    if not section:
        raise UserError("请填写章节标题或粘贴需要修改的原文，避免误改整篇论文。")
    heads = list(re.finditer(r"(?m)^(#{1,6})\s+(.+?)\s*$", text))
    matches = [(i, m) for i, m in enumerate(heads) if section in m[2]]
    if len(matches) != 1:
        raise UserError("章节未找到或不唯一，请填写更完整的章节标题，或粘贴原文。")
    index, m = matches[0]
    start, end = m.end(), len(text)
    for other in heads[index + 1:]:
        if len(other[1]) <= len(m[1]):
            end = other.start()
            break
    if paragraph:
        chunks = list(re.finditer(r"\S[^\r\n]*(?:\r?\n(?![ \t\r]*\n)[^\r\n]+)*", text[start:end]))
        chunks = [c for c in chunks if not c[0].lstrip().startswith(("#", "|", "![", "```"))]
        if paragraph < 1 or paragraph > len(chunks):
            raise UserError(f"该节可定位的正文段落有 {len(chunks)} 段，段号超出范围。")
        c = chunks[paragraph - 1]
        return start + c.start(), start + c.end()
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def edit_job(job, out, data):
    request = str(data.get("request", "")).strip()
    if not request:
        raise UserError("请输入修改要求。")
    stage = data.get("stage", "auto")
    section, paragraph = str(data.get("section", "")), int(data.get("paragraph") or 0)
    if stage == "auto":
        route = llm_json("识别用户要修改的阶段和位置。stage 只能 spec / hypotheses / experiment / review / literature / paper。"
            "paper 时 section 是用户点名的章节关键词，paragraph 是段号（0=整节）。"
            '只输出 {"stage":"paper","section":"引言","paragraph":0}。\n用户：' + request)
        stage = route.get("stage")
        section = section or str(route.get("section") or "")
        paragraph = paragraph or int(route.get("paragraph") or 0)
    if stage not in {"spec", "hypotheses", "experiment", "review", "literature", "paper"}:
        raise UserError("无法确定修改阶段，请在界面选择阶段。")
    if stage == "literature":
        raise UserError("文献请在「文献清单」中编辑、勾选，再点「确认选中文献」。")
    base, work = workspace(job, out)
    if stage == "paper":
        p = work / "06_paper/paper_full.md"
        if not p.exists():
            raise UserError("还没有 paper_full.md，请先生成论文。")
        original = p.read_bytes().decode("utf-8")
        start, end = locate(original, section, paragraph, str(data.get("exact", "")))
        fragment = original[start:end]
        facts = load(work / "03_experiment.json", {})
        if "核对" in request or "校验" in request:
            event(job, "将当前实验 JSON 作为数字真相源核对选中片段。")
        answer = llm_json("仅修改给定论文片段，保留事实、引用编号、数据与 Markdown 结构；禁止生成范围外内容。"
            "仅按实验真相源校验数字。若要求变更实验事实，请返回 error 提示重跑实验。"
            '返回 {"replacement":"修改后的片段","explanation":"说明"} 或 {"error":"原因"}。\n'
            + json.dumps({"request": request, "fragment": fragment, "experiment": facts}, ensure_ascii=False), 7000)
        if answer.get("error"):
            raise UserError(str(answer["error"]))
        replacement = answer.get("replacement")
        if not isinstance(replacement, str) or not replacement.strip():
            raise UserError("模型未给出有效片段，未修改。")
        allowed = set(re.findall(r"\d+(?:\.\d+)?", fragment + json.dumps(facts, ensure_ascii=False)))
        if not set(re.findall(r"\d+(?:\.\d+)?", replacement)) <= allowed:
            raise UserError("改写包含素材之外的数字，已拒绝；请先核对真实实验数据。")
        old_cites = set(re.findall(r"\[\d+(?:[-,，]\d+)*\]", fragment))
        if not set(re.findall(r"\[\d+(?:[-,，]\d+)*\]", replacement)) <= old_cites:
            raise UserError("改写新增了片段之外的引用编号，已拒绝。")
        # Preserve every byte outside the selected range, including CRLF.
        p.write_bytes((original[:start] + replacement + original[end:]).encode("utf-8"))
        invalidate(work, "paper")
        result = preview(job, out, base, work, str(answer.get("explanation") or "局部改写已完成；导出与评审产物需重新生成。"),
                         section + (f" 第 {paragraph} 段" if paragraph else "") + f"（字符 {start}–{end}）")
        result["fragment"] = {"before": fragment, "after": replacement}
        write(base / "proposal.json", result)
        return result
    path = {"spec": "task_spec.json", "hypotheses": "02_hypotheses.json",
            "experiment": "task_spec.json", "review": "04_review.json"}[stage]
    if stage == "review" and ("文献" in request or "04_literature_review" in request):
        path = "04_literature_review.json"
    current = load(work / path, {})
    if not current:
        raise UserError("找不到 " + path + "，请先生成该阶段。")
    if stage == "experiment":
        keys = ("candidate_methods", "proposed_method", "seeds", "n_splits", "test_size")
        editable = {k: current[k] for k in keys if k in current}
        instruction = "只调整现有方法的保留/排序/参数和实验划分，不得添加新 estimator 路径，不得输出实验结果或指标。"
    elif stage == "hypotheses":
        editable = {k: current.get(k) for k in HYP_KEYS}
        instruction = "只修改假设和研究问题；保留 sub_hypotheses 的对象结构。"
    else:
        editable, instruction = current, "保持现有数据结构，不得编造事实。"
    answer = llm_json(instruction + '返回 {"updated":{完整更新对象},"explanation":"改动说明"}。\n'
        + json.dumps({"request": request, "current": editable}, ensure_ascii=False), 7000)
    updated = answer.get("updated")
    if not isinstance(updated, dict) or not updated:
        raise UserError("模型未返回合法更新对象。")
    if stage == "experiment":
        if set(updated) - set(keys):
            raise UserError("实验更新包含不允许的字段。")
        methods = updated.get("candidate_methods")
        if not isinstance(methods, list) or not methods or any(not isinstance(m, dict) for m in methods):
            raise UserError("至少保留一个合法方法。")
        allowed = {m.get("estimator") for m in current.get("candidate_methods", []) if isinstance(m, dict)}
        if any(m.get("estimator") not in allowed for m in methods):
            raise UserError("只能调整已有实验方法，不能通过聊天注入新的 estimator。")
        current.update(updated)
        proposed = current.get("proposed_method")
        names = {m.get("name") or m.get("estimator") for m in methods}
        if proposed and not set(proposed.get("base", [])) <= names:
            current.pop("proposed_method", None)
        invalidate(work, "experiment")
        write(work / path, current)
        from paper.thesis_template import is_experimental
        if not is_experimental(current.get("paper_type", "method_comparison")):
            raise UserError("此论文类型无需实验；请修改任务规格中的素材。")
        run_step(job, work, "experiment")
    elif stage == "hypotheses":
        if set(updated) - set(HYP_KEYS) or not isinstance(updated.get("sub_hypotheses"), list):
            raise UserError("假设字段结构无效。")
        invalidate(work, "hypotheses")
        write(work / path, updated)
        spec = load(work / "task_spec.json", {})
        spec.update(updated)
        write(work / "task_spec.json", spec)
    elif stage == "spec":
        if not isinstance(updated.get("candidate_methods"), list):
            raise UserError("任务规格缺少 candidate_methods。")
        invalidate(work, "spec")
        write(work / path, updated)
    else:
        invalidate(work, "literature")
        write(work / path, updated)
    return preview(job, out, base, work, str(answer.get("explanation") or "阶段修改完成；后续相关产物已在副本中标记失效。"), path)


def checked_id(value):
    if not re.fullmatch(r"[0-9a-f]{24}", str(value)):
        raise UserError("无效的预览编号。")
    return str(value)


def sync_changes(source: Path, out: Path, names: list[str]):
    for name in names:
        target, src = out / name, source / name
        if src.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".chris-tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, target)
        elif target.is_file():
            target.unlink()


def apply_proposal(out: Path, ident: str):
    base = out / ".chris" / "proposals" / checked_id(ident)
    record = load(base / "proposal.json")
    if not record:
        raise UserError("预览不存在或尚未完成。")
    if (base / "applied.json").exists():
        raise UserError("此预览已经应用。")
    original = load(base / "base.json", {})
    if fingerprint(out) != original:
        raise UserError("产物已被其他任务修改；请重新生成预览，避免覆盖新结果。")
    if fingerprint(base / "work") != load(base / "ready.json"):
        raise UserError("工作副本已改变，请重新生成预览。")
    names = [c["file"] for c in record["changes"]]
    if not names:
        return {"message": "没有需要应用的变更。"}
    backup = out / ".chris" / "history" / ident
    for name in names:
        p = out / name
        if p.exists():
            dest = backup / "before" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    write(backup / "record.json", {"changes": names, "before": original})
    try:
        sync_changes(base / "work", out, names)
    except Exception:
        sync_changes(backup / "before", out, names)
        raise
    write(backup / "after.json", fingerprint(out))
    history = load(out / ".chris/history.json", [])
    history.append(ident)
    write(out / ".chris/history.json", history)
    write(base / "applied.json", {"applied": True})
    return {"message": f"已应用 {len(names)} 个产物变更；可继续缺失阶段或撤销。"}


def undo(out: Path):
    history = load(out / ".chris/history.json", [])
    if not history:
        raise UserError("当前目录没有可撤销的 Chris 修改。")
    base = out / ".chris/history" / checked_id(history[-1])
    if fingerprint(out) != load(base / "after.json"):
        raise UserError("应用后产物被其他任务修改；为保留新结果，不能直接撤销。")
    sync_changes(base / "before", out, load(base / "record.json")["changes"])
    write(out / ".chris/history.json", history[:-1])
    return {"message": "已回退最近一次应用，恢复原产物与失效前的下游文件。"}


def status(out: Path):
    entries = [{"file": name, "exists": (out / name).is_file(),
                "modified": (out / name).stat().st_mtime if (out / name).is_file() else None} for name in ARTIFACTS]
    missing = [r["file"] for r in entries[:7] if not r["exists"]]
    return {"out_dir": str(out.relative_to(ROOT)), "artifacts": entries,
            "current": "下一步：" + missing[0] if missing else "主要产物已齐备，可继续局部修改与评审。",
            "busy": str(out) in BUSY, "delivery": load(out / "06_paper/DELIVERY_STATUS.json", {}),
            "papers": load(out / "01_literature.json", {}).get("papers", []),
            "can_undo": bool(load(out / ".chris/history.json", []))}


class Handler(BaseHTTPRequestHandler):
    server_version = "Chris/1.0"

    def log_message(self, fmt, *args):
        pass  # Avoid request bodies, credentials or research text in access logs.

    def send(self, code, body, content_type="application/json; charset=utf-8"):
        data = json.dumps(body, ensure_ascii=False).encode() if not isinstance(body, bytes) else body
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(data)

    def local_request(self):
        host = self.headers.get("Host", "")
        return host in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

    def origin_allowed(self):
        origin = self.headers.get("Origin")
        return not origin or origin in ALLOWED_ORIGINS or origin == "http://" + self.headers.get("Host", "")

    def do_OPTIONS(self):
        if not self.local_request() or not self.origin_allowed():
            return self.send(403, {"error": "请求来源不匹配。"})
        self.send_response(204)
        origin = self.headers.get("Origin", "")
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Chris-Token")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        try:
            if not self.local_request() or not self.origin_allowed():
                return self.send(403, {"error": "仅允许本机访问。"})
            parsed = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            if parsed.path in {"/chris_mascot.js", "/chris_mascot.css"}:
                asset = WEB / parsed.path[1:]
                content = asset.read_text(encoding="utf-8")
                if asset.suffix == ".js":
                    content = content.replace("__CHRIS_TOKEN__", TOKEN)
                content_type = "text/javascript; charset=utf-8" if asset.suffix == ".js" else "text/css; charset=utf-8"
                return self.send(200, content.encode("utf-8"), content_type)
            if parsed.path in {"/", "/chris_mascot.html"}:
                page = (WEB / "chris_mascot.html").read_text(encoding="utf-8")
                return self.send(200, page.replace("__CHRIS_TOKEN__", TOKEN).encode(), "text/html; charset=utf-8")
            if parsed.path == "/api/status":
                return self.send(200, status(output_dir(query.get("out_dir", [""])[0])))
            if parsed.path == "/api/job":
                ident = checked_id(query.get("id", [""])[0])
                with GUARD:
                    job = copy.deepcopy(JOBS.get(ident))
                if job is None:
                    raise UserError("任务不存在，服务可能已重启。")
                return self.send(200, job)
            if parsed.path == "/mascot.png":
                img = WEB / "chris_mascot.png"
                if img.is_file():
                    return self.send(200, img.read_bytes(), "image/png")
                raise UserError("缺少 chris_mascot.png，请复制原始猫咪图片到 web 目录。")
            if parsed.path == "/api/artifact":
                out = output_dir(query.get("out_dir", [""])[0])
                name = query.get("file", [""])[0]
                if name not in ARTIFACTS:
                    raise UserError("仅可读取已登记的阶段产物。")
                files(out)  # Reject links before reading.
                p = out / name
                return self.send(200, {"file": name, "text": p.read_text(encoding="utf-8-sig") if p.is_file() else ""})
            return self.send(404, {"error": "地址不存在。"})
        except UserError as exc:
            self.send(400, {"error": str(exc)})
        except Exception:
            self.send(500, {"error": "无法读取请求，请检查产物 JSON 是否有效。"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4_000_000:
                raise UserError("请求内容为空或超过 4 MB。")
            # Consume the bounded body before rejecting authentication. Leaving an
            # unread POST body can turn a 403 into a TCP reset on Windows.
            raw = self.rfile.read(length)
            if not self.local_request() or not secrets.compare_digest(self.headers.get("X-Chris-Token", ""), TOKEN):
                return self.send(403, {"error": "页面会话无效，请刷新 Chris 页面。"})
            if not self.origin_allowed():
                return self.send(403, {"error": "请求来源不匹配。"})
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise UserError("请求必须为 JSON 对象。")
            path = urllib.parse.urlsplit(self.path).path
            actions = {"/api/search": (search_job, False), "/api/import": (import_job, False),
                       "/api/confirm": (confirm_job, True), "/api/edit": (edit_job, True),
                       "/api/continue": (continue_job, True)}
            if path in actions:
                action, mutating = actions[path]
                return self.send(202, submit(action, data, mutating))
            out = output_dir(data.get("out_dir", ""))
            with GUARD:
                if str(out) in BUSY:
                    raise UserError("当前目录任务未完成，请稍后再试。")
                if path == "/api/apply":
                    return self.send(200, apply_proposal(out, data.get("proposal_id", "")))
                if path == "/api/undo":
                    return self.send(200, undo(out))
            return self.send(404, {"error": "地址不存在。"})
        except UserError as exc:
            self.send(400, {"error": str(exc)})
        except (ValueError, TypeError):
            self.send(400, {"error": "请求 JSON 或字段格式不正确。"})
        except Exception:
            self.send(500, {"error": "操作失败；请检查目录权限和产物格式。"})


def main():
    parser = argparse.ArgumentParser(description="Chris 文献助手服务（为主页面提供原生组件和 API）")
    parser.add_argument("--port", type=int, default=5078)
    parser.add_argument("--web-origin", action="append", default=[],
                        help="允许的主网页来源，如 http://127.0.0.1:5000；默认允许本机 5000")
    args = parser.parse_args()
    for origin in args.web_origin:
        parsed = urllib.parse.urlsplit(origin)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.path not in {"", "/"}:
            parser.error("--web-origin 仅支持本机 HTTP 来源。")
        ALLOWED_ORIGINS.add(origin.rstrip("/"))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Chris 文献助手：http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
