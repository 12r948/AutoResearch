"""AutoResearch 网页界面（零外部依赖，仅用标准库）。

启动：  python web/app.py
访问：  http://127.0.0.1:5000

功能：
- 填研究主题 / 选数据集 / 选模式（plan 单次 / iterate 多轮），点运行，后台跑流水线；
- 实时显示运行日志；
- 运行结束展示：论文全文、六维评分卡片、文献候选、实验指标、图表；
- "打开已有结果目录"：直接加载本地已生成的产物（如 out_eval3/round_1），无需重跑（避开 API 限流）。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import urllib.parse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # AutoResearch/
sys.path.insert(0, str(ROOT))

from web.render import collect_result, find_paper_dir, verdict_to_html  # noqa: E402

# 发布到云端时由启动环境注入；默认 0.0.0.0 允许外部访问，本地调试可设 WEB_HOST=127.0.0.1
HOST = os.environ.get("WEB_HOST", "0.0.0.0")
# 发布沙箱注入标准 PORT 环境变量；本地调试可用 WEB_PORT，再回退 5000
PORT = int(os.environ.get("PORT") or os.environ.get("WEB_PORT") or "5000")

# 内存任务表：task_id -> {proc, log(list), status, out_dir, error}
TASKS: dict[str, dict] = {}
_lock = threading.Lock()

# 可选内置数据集（sklearn）
DATASETS = ["breast_cancer", "iris", "wine", "digits", "load_diabetes",
            "fetch_california_housing", "market_basket", "cora_graph", "mnist_image"]


def _next_id() -> str:
    return f"task_{uuid.uuid4().hex[:16]}"


def _session_task(sid: str):
    out = ROOT / "out" / "_sessions" / sid / "run"
    with _lock:
        for tid, task in reversed(list(TASKS.items())):
            if task.get("out_dir") == str(out):
                return tid, task.get("status"), out.relative_to(ROOT).as_posix()
    return None, None, out.relative_to(ROOT).as_posix()


def _session_view(row: dict):
    if row.get("state") not in ("running", "done", "failed"):
        return row
    tid, status, rel = _session_task(row["id"])
    return {**row, "state": status or ("interrupted" if row["state"] == "running" else row["state"]),
            "task_id": tid, "out_dir": rel if (ROOT / rel).is_dir() else ""}


def run_pipeline(task_id: str, mode: str, topic: str, dataset: str, rounds: int,
                 out_dir: Path, api_key: str | None = None,
                 data_path: str | None = None, data_url: str | None = None,
                 target: str = "", sep: str = "", paper_type: str = "method_comparison",
                 type_material: dict | None = None,
                 base_url: str | None = None, model: str | None = None,
                 extra_body: str | None = None, param_style: str | None = None):
    """在子线程里跑流水线，把 stdout/stderr 累积到 TASKS[task_id]['log']。

    api_key：网页填入的 Key，仅注入本次子进程环境变量，不落盘、不写日志。
    base_url / model / extra_body / param_style：网页选的供应商配置，同样只作用于
    本次子进程；留空则回退到服务端 .env。**不再**把地址和模型硬塞成学校网关，
    否则填了 GPT / Kimi / Gemini 的 Key 也会被发到旧端点上。
    data_path / data_url：用户自带 CSV 或公开数据集网址（二选一，覆盖内置 dataset）。
    """
    # -u：子进程无缓冲输出。否则 stdout 接管道时是块缓冲，网页上的「实时日志」
    # 要等缓冲区写满或进程退出才刷新，用户会误以为卡死。
    cmd = [sys.executable, "-u", "auto_research.py"]
    if mode == "iterate":
        # iterate 仅用于方法对比型扩宽数据集/方法，默认 method_comparison
        cmd += ["iterate", "--topic", topic, "--rounds", str(rounds), "--out", str(out_dir)]
    else:  # plan
        cmd += ["plan", "--topic", topic, "--out", str(out_dir)]
        if paper_type and paper_type != "method_comparison":
            cmd += ["--paper-type", paper_type]

    # 论文类型素材（empirical_spec / theory_spec）：写盘后由 --spec-extra 挂载
    if type_material and paper_type != "survey":
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            _extra = out_dir / "_spec_extra.json"
            _extra.write_text(
                json.dumps({"material": type_material}, ensure_ascii=False, indent=2),
                encoding="utf-8")
            cmd += ["--spec-extra", str(_extra)]
        except Exception as _e:  # noqa: BLE001
            print(f"[server] 类型素材写入失败，忽略：{_e}")

    # 数据集来源优先级：网址 > 上传文件 > 内置/自动
    if data_url:
        cmd += ["--url", data_url]
        if target:
            cmd += ["--target", target]
        if sep:
            cmd += ["--sep", sep]
    elif data_path:
        cmd += ["--data", str(data_path)]
        if target:
            cmd += ["--target", target]
        if sep:
            cmd += ["--sep", sep]
    elif dataset:
        if dataset == "market_basket":
            cmd += ["--data", str(ROOT / "data" / "market_basket.csv")]
        elif dataset == "fetch_california_housing":
            # sklearn 的 fetch_* 需联网下载（实测 403），改绑本地 CSV 快照。
            cmd += ["--catalog-key", "california_housing"]
        elif dataset == "cora_graph":
            # 图数据要 nodes + edges 两个文件，不能走 --data/--dataset 的单表入口。
            cmd += ["--catalog-key", "cora"]
        elif dataset == "mnist_image":
            # 图像是 IDX 张量目录，同样走目录绑定而不是单表入口。
            cmd += ["--catalog-key", "mnist"]
        else:
            cmd += ["--dataset", dataset]

    # 仅注入本次运行所需环境变量；各模块的 .env 加载一律用 setdefault，
    # 因此这里给的值优先于 .env，能干净地切到任意 OpenAI 兼容端点。
    env = os.environ.copy()
    # Windows pipe output otherwise uses the locale (often GBK), while the
    # parent decodes UTF-8. Keep this explicit even if the host overrides it.
    env["PYTHONIOENCODING"] = "utf-8"
    # Internal Python subprocess readers also use locale defaults. UTF-8 mode
    # keeps the entire process tree consistent, not only stdout at this layer.
    env["PYTHONUTF8"] = "1"
    if api_key:
        env["OPENAI_API_KEY"] = api_key
        if base_url:
            env["OPENAI_BASE_URL"] = base_url
        if model:
            env["OPENAI_MODEL"] = model
        if extra_body is not None:
            # 显式传 {} 也要覆盖 .env 里 DeepSeek 专属的 chat_template_kwargs，
            # 否则换到别家会因为「不认识的额外参数」被 400 拒绝。
            env["LLM_EXTRA_BODY"] = extra_body
        if param_style and param_style != "auto":
            env["LLM_PARAM_STYLE"] = param_style
        else:
            env.pop("LLM_PARAM_STYLE", None)

    proc = None
    try:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        )
        with _lock:
            TASKS[task_id]["proc"] = proc
        encoding_warning = False
        for line in proc.stdout:
            with _lock:
                if "\ufffd" in line and not encoding_warning:
                    TASKS[task_id]["log"].append("[server] 警告：子进程日志含非 UTF-8 字节，已用 � 标记；原始产物不受日志解码影响。")
                    encoding_warning = True
                TASKS[task_id]["log"].append(line.rstrip("\n"))
        proc.wait()
        with _lock:
            TASKS[task_id]["status"] = "done" if proc.returncode == 0 else "failed"
            TASKS[task_id]["returncode"] = proc.returncode
    except Exception as e:  # noqa: BLE001
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        with _lock:
            TASKS[task_id]["status"] = "failed"
            TASKS[task_id]["error"] = str(e)
            if proc is not None:
                TASKS[task_id]["returncode"] = proc.returncode
            TASKS[task_id]["log"].append(f"[server] 启动失败：{e}")
    finally:
        if proc is not None and callable(getattr(proc.stdout, "close", None)):
            proc.stdout.close()
        with _lock:
            task = TASKS.get(task_id, {})
            sid = task.get("session_id")
            state = task.get("status")
            error = str(task.get("error") or "")
        if sid and state in ("done", "failed"):
            from engine import assistant as AS
            AS.finish_run(sid, state, out_dir.relative_to(ROOT).as_posix(), error)


def build_result_payload(out_dir: Path) -> dict:
    res = collect_result(str(out_dir))
    res["verdict_html"] = verdict_to_html(res["verdict"]) if res["verdict"] else ""
    # 把 plot 绝对路径转成可被 /api/file 解析的相对工程根路径
    res["plots_rel"] = [Path(p).relative_to(ROOT).as_posix() for p in res["plots"]]
    res["plots"] = []  # 前端改用 plots_rel
    return res


def _recent_runs(limit: int = 9) -> list[dict]:
    """扫描工程根下的产物的最新动态，供网页「最近产物」一键打开。"""
    cands: list[tuple[float, Path, Path]] = []
    roots = [p for p in ROOT.glob("out_*") if p.is_dir() and p.name != "out_web"]
    roots += [p for p in (ROOT / "out_web").glob("task_*") if p.is_dir()]
    demo = ROOT / "demo_results"
    if demo.is_dir():
        roots += [p for p in demo.glob("*") if p.is_dir()]
    for d in roots:
        try:
            pd = find_paper_dir(d)
            if not pd:
                continue
            cands.append(((pd / "paper_full.md").stat().st_mtime, d, pd))
        except Exception:  # noqa: BLE001
            continue
    cands.sort(key=lambda x: x[0], reverse=True)

    rows = []
    for mtime, d, pd in cands[: max(1, limit)]:
        try:
            md = (pd / "paper_full.md").read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            continue
        title = ""
        for ln in md.split("\n"):
            if ln.startswith("# "):
                title = ln[2:].strip()
                break
        v = {}
        try:
            v = json.loads((pd / "07_eval_verdict.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
        wst = {}
        try:
            wst = json.loads((pd / "WRITE_STATUS.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
        rows.append({
            "dir": d.relative_to(ROOT).as_posix(),
            "name": d.name,
            "title": title or d.name,
            "paper_type": wst.get("paper_type") or "",
            "chars": len(re.findall(r"[\u4e00-\u9fff]", md)),
            "score": v.get("overall"),
            "passed": v.get("passed"),
            "gate": v.get("gate") or "",
            "mtime": mtime,
        })
    return rows


def _validate_topic(topic: str) -> None:
    """研究主题只该是一句话；整段 JSON 素材被粘进来不能当成标题写进论文。

    组员的聊天式界面把「题目 + 类型素材 JSON」一起当作 topic 提交，
    结果整段 JSON 原样印在封面和论文题目上，看起来像乱码。
    """
    if len(topic) > 200:
        raise ValueError("研究主题过长（>200 字）；类型素材请填到「类型素材」框，不要粘进主题")
    if "{" in topic and re.search(r'"[^"]{1,40}"\s*:', topic):
        raise ValueError("研究主题里混入了 JSON 素材；主题只填一句话，JSON 请填到「类型素材」框")
    if topic.lstrip().startswith("{"):
        raise ValueError("研究主题不能以 JSON 开头；请只填论文题目或研究方向")


def _provider_config(data: dict) -> tuple[str | None, str | None, str | None, str]:
    """校验网页传来的接口配置，返回可注入子进程的四元组。

    只校验格式，不设供应商白名单：GPT / Kimi / Gemini / 通义 / 智谱 /
    本地 Ollama / 任意中转，只要是 OpenAI 兼容端点都能填。
    """
    base = str(data.get("base_url") or "").strip()
    model = str(data.get("model") or "").strip()
    style = str(data.get("param_style") or "auto").strip().lower()
    if base and (len(base) > 300 or not re.match(r"^https?://[^\s]+$", base, re.I)):
        raise ValueError("接口地址不合法（需 http:// 或 https:// 开头，且不含空格）")
    if len(model) > 120 or any(ch in model for ch in "\r\n\t"):
        raise ValueError("模型名不合法")
    raw = data.get("extra_body")
    extra = None
    if raw not in (None, ""):
        if isinstance(raw, str) and len(raw) > 4000:
            raise ValueError("额外请求体过长")
        try:
            obj = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:  # noqa: BLE001
            raise ValueError("「额外请求体」不是合法 JSON") from None
        if not isinstance(obj, dict):
            raise ValueError("「额外请求体」必须是 JSON 对象")
        extra = json.dumps(obj, ensure_ascii=False)
    if style not in ("auto", "standard", "legacy", "completion_tokens", "reasoning"):
        style = "auto"
    return (base or None), (model or None), extra, style


class Handler(BaseHTTPRequestHandler):
    def _chris_proxy(self):
        def send(code, data, ctype):
            try:
                self._send(code, data, ctype, {'Cache-Control': 'no-store'})
            except ConnectionError:
                pass  # The browser may navigate away while Chris is connecting.

        parsed = urllib.parse.urlsplit(self.path)
        upstream = parsed.path
        if upstream.startswith('/api/chris/'):
            upstream = '/api/' + upstream[len('/api/chris/'):]
        if parsed.query:
            upstream += '?' + parsed.query
        headers = {k: self.headers[k] for k in ('Content-Type', 'X-Chris-Token') if k in self.headers}
        length = int(self.headers.get('Content-Length', '0'))
        body = self.rfile.read(length) if length else None
        conn = None
        try:
            conn = http.client.HTTPConnection('127.0.0.1', 5078, timeout=3)
            conn.request(self.command, upstream, body=body, headers=headers)
            response = conn.getresponse()
            data = response.read()
            send(response.status, data, response.getheader('Content-Type', 'application/octet-stream'))
        except (OSError, http.client.HTTPException):
            static = {'/chris_mascot.js': ('chris_mascot.js', 'application/javascript; charset=utf-8'),
                      '/chris_mascot.css': ('chris_mascot.css', 'text/css; charset=utf-8'),
                      '/mascot.png': ('chris_mascot.png', 'image/png')}
            if self.command == 'GET' and parsed.path in static:
                filename, ctype = static[parsed.path]
                send(200, (ROOT / 'web' / filename).read_bytes(), ctype)
            else:
                send(503, json.dumps({'error': 'Chris 未连接'}, ensure_ascii=False).encode('utf-8'),
                     'application/json; charset=utf-8')
        finally:
            if conn is not None:
                conn.close()

    def do_OPTIONS(self):
        path = urllib.parse.urlsplit(self.path).path
        if path in ('/chris_mascot.js', '/chris_mascot.css', '/mascot.png') or path.startswith('/api/chris/'):
            self._chris_proxy()
        else:
            self._send(404, b'not found', 'text/plain')

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8",
              extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _safe_dir(self, raw: str):
        """只允许访问工程根内的产物目录，避免任意路径读取。"""
        d = Path(raw)
        if not d.is_absolute():
            d = ROOT / d
        try:
            d = d.resolve()
            root = ROOT.resolve()
            if d != root and root not in d.parents:
                return None
        except Exception:
            return None
        return d if d.exists() else None

    def _get_lit_choices(self, raw_dir: str):
        d = self._safe_dir(raw_dir)
        if d is None:
            self._json({"found": False, "error": "目录不存在或不在工程内"}, 404)
            return
        try:
            from engine import selection_ledger as SL
            from engine import lit_plan as LP
            from paper.lit_material import normalize_gist as _ng
            lp = d / "01_literature.json"
            papers = json.loads(lp.read_text(encoding="utf-8")).get("papers") or [] if lp.exists() else []
            prefs = SL.load_prefs()
            drops = {x["key"] for x in prefs.get("paper_decisions", []) if x.get("action") == "drop"}
            keeps = {x["key"] for x in prefs.get("paper_decisions", []) if x.get("action") == "keep"}
            rows = []
            for i, p in enumerate(papers, 1):
                key = str(p.get("id") or p.get("title") or "")
                state = "drop" if SL._paper_hits(drops, p) else (
                    "keep" if SL._paper_hits(keeps, p) else "ai")
                rows.append({"num": i, "key": key, "title": p.get("title") or "",
                             "year": p.get("year"), "venue": p.get("venue"),
                             "gist": _ng(p.get("gist_cn")),
                             "human": state})
            plan = LP.load(d) or {}
            self._json({
                "found": True, "dir": str(d), "papers": rows,
                "plan_available": bool(plan),
                "plan": {"sources": (plan.get("strategy") or {}).get("sources") or [],
                         "query_groups": (plan.get("strategy") or {}).get("query_groups") or [],
                         "applied_feedback": plan.get("applied_feedback") or [],
                         "outcome": plan.get("outcome") or {}},
                "n_rules": len(prefs.get("rules") or []),
                "n_decisions": len(prefs.get("paper_decisions") or []),
            })
        except Exception as e:  # noqa: BLE001
            self._json({"found": False, "error": str(e)}, 500)

    def _post_lit_choices(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}
        d = self._safe_dir(str(data.get("dir") or ""))
        if d is None:
            self._json({"ok": False, "error": "目录不存在或不在工程内"}, 404)
            return
        try:
            from engine import selection_ledger as SL
            res = SL.apply_human_choices(
                d, data.get("keep") or [], data.get("drop") or [],
                str(data.get("note") or "")[:200])
            res["ok"] = True
            res["hint"] = "已写入记忆：下次抓取会按这些选择剔除/优先保留；本次选材台账已标注 by=human。"
            self._json(res)
        except Exception as e:  # noqa: BLE001
            self._json({"ok": False, "error": str(e)}, 500)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ('/chris_mascot.js', '/chris_mascot.css', '/mascot.png') or path.startswith('/api/chris/'):
            self._chris_proxy()
            return
        if path in ('/sidebar.js', '/sidebar.css'):
            ctype = 'application/javascript' if path.endswith('.js') else 'text/css'
            self._send(200, (ROOT / 'web' / path[1:]).read_bytes(), ctype + '; charset=utf-8')
            return

        if path == "/" or path == "/index.html":
            html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8",
                       {"Cache-Control": "no-store"})
            return

        if path == "/collab" or path == "/collab.html":
            html = (ROOT / "web" / "collab.html").read_text(encoding="utf-8")
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8",
                       {"Cache-Control": "no-store"})
            return

        if path == "/favicon.ico":
            self._send(204, b"")
            return

        if path == "/api/health":
            self._json({"ok": True, "root": str(ROOT), "tasks": len(TASKS)})
            return

        # 协作会话：查看状态 / 列出会话 / 读计划正文
        if path == "/api/session/list":
            from engine import assistant as AS
            rows = sorted(AS.list_sessions(), key=lambda row: row.get("updated", ""), reverse=True)
            self._json({"sessions": [_session_view(row) for row in rows]})
            return
        if path == "/api/session/status" and "id" in qs:
            from engine import assistant as AS
            sid = qs["id"][0]
            if not re.fullmatch(r"s[a-f0-9]{10}", sid):
                self._json({"error": "会话 ID 不合法"}, 400)
                return
            row = _session_view(AS.status(sid))
            self._json(row, 404 if row.get("error") else 200)
            return
        if path == "/api/session/plan" and "id" in qs:
            from engine import assistant as AS
            sid = qs["id"][0]
            p = AS._dir(sid) / "plan.md"
            if not p.exists():
                self._json({"error": "还没有计划"}, 404)
                return
            self._send(200, p.read_text(encoding="utf-8").encode("utf-8"),
                       "text/markdown; charset=utf-8")
            return

        if path == "/api/recent":
            try:
                n = int(qs.get("limit", ["9"])[0])
            except Exception:  # noqa: BLE001
                n = 9
            self._json({"runs": _recent_runs(max(1, min(30, n)))})
            return

        # 审查官：读已有结论（不重复调模型），没有结论时只跑确定性预检
        if path == "/api/review" and "dir" in qs:
            from engine import reviewer as RV
            d = self._safe_dir(qs["dir"][0])
            if d is None:
                self._json({"error": "目录不存在或不在工程内"}, 404)
                return
            cached = d / "08_review.json"
            if cached.exists():
                self._json(json.loads(cached.read_text(encoding="utf-8")))
            else:
                self._json(RV.review(d, use_llm=False))
            return

        # 目标：单个 / 列表
        if path == "/api/goal/list":
            from engine import goal as GL
            self._json({"goals": GL.list_goals()})
            return
        if path == "/api/goal" and "id" in qs:
            from engine import goal as GL
            g = GL.get(qs["id"][0])
            self._json(g if g else {"error": "目标不存在"}, 200 if g else 404)
            return

        # 产物清单：右侧面板用，只列文件名与大小，不读内容
        if path == "/api/artifacts" and "dir" in qs:
            d = self._safe_dir(qs["dir"][0])
            if d is None:
                self._json({"error": "目录不存在或不在工程内"}, 404)
                return
            items = []
            for f in sorted(d.rglob("*")):
                if not f.is_file() or "__pycache__" in str(f):
                    continue
                rel = f.relative_to(d).as_posix()
                if rel.count("/") > 1 and not rel.startswith("06_paper"):
                    continue
                items.append({"path": rel, "size": f.stat().st_size})
            self._json({"dir": d.name, "artifacts": items[:120]})
            return

        if path == "/api/lit-choices" and "dir" in qs:
            self._get_lit_choices(qs["dir"][0])
            return

        if path == "/api/datasets":
            self._json({"datasets": DATASETS})
            return

        if path == "/api/task/list":
            with _lock:
                rows = [{"id": tid, **{k: t.get(k) for k in ("status", "topic", "paper_type", "started_at")}}
                        for tid, t in reversed(list(TASKS.items())) if t.get("source") == "workbench"]
            self._json({"tasks": rows})
            return

        if path == "/api/task" and "id" in qs:
            tid = qs["id"][0]
            with _lock:
                t = TASKS.get(tid, {})
                log = t.get("log", [])[-200:]
                payload = {
                    "status": t.get("status"),
                    "started_at": t.get("started_at"),
                    "topic": t.get("topic"),
                    "paper_type": t.get("paper_type"),
                    "log": log,
                    "out_dir": t.get("out_dir"),
                    "error": t.get("error"),
                    # 退出码要带出来：先前只报 status=failed 却不说为什么，
                    # 排查时只能靠猜子进程到底死在哪一步。
                    "returncode": t.get("returncode"),
                }
            self._json(payload)
            return

        if path == "/api/result" and "id" in qs:
            tid = qs["id"][0]
            with _lock:
                out_dir = TASKS.get(tid, {}).get("out_dir")
            if not out_dir:
                self._json({"found": False, "error": "任务不存在"}, 404)
                return
            try:
                self._json(build_result_payload(Path(out_dir)))
            except Exception as e:  # noqa: BLE001
                self._json({"found": False, "error": str(e)}, 500)
            return

        if path == "/api/open" and "dir" in qs:
            d = self._safe_dir(qs["dir"][0])
            if d is None:
                self._json({"found": False, "error": "目录不存在或不在工程内"}, 404)
                return
            try:
                self._json(build_result_payload(d))
            except Exception as e:  # noqa: BLE001
                self._json({"found": False, "error": str(e)}, 500)
            return

        if path == "/api/file":
            rel = qs.get("path", [""])[0]
            fp = (ROOT / rel).resolve()
            root = ROOT.resolve()
            if fp != root and root not in fp.parents:
                self._send(403, b"forbidden")
                return
            if not fp.is_file():
                self._send(404, b"not found")
                return
            ctype = {
                ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".svg": "image/svg+xml", ".pdf": "application/pdf",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ".md": "text/markdown; charset=utf-8", ".json": "application/json; charset=utf-8",
                ".csv": "text/csv; charset=utf-8",
            }.get(fp.suffix.lower(), "application/octet-stream")
            extra = {"Cache-Control": "no-store"}
            if qs.get("download", [""])[0] in ("1", "true", "yes"):
                fn = urllib.parse.quote(fp.name)
                extra["Content-Disposition"] = (
                    f"attachment; filename=\"{fp.name.encode('ascii', 'ignore').decode() or 'download'}\"; "
                    f"filename*=UTF-8''{fn}")
            self._send(200, fp.read_bytes(), ctype, extra)
            return

        self._send(404, b"not found")

    def do_HEAD(self):
        """让 curl -I / 浏览器预检能拿到状态码与类型，不必先下整个文件。"""
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/file":
            rel = urllib.parse.parse_qs(parsed.query).get("path", [""])[0]
            fp = (ROOT / rel).resolve()
            root = ROOT.resolve()
            if fp != root and root not in fp.parents:
                self.send_response(403)
            elif not fp.is_file():
                self.send_response(404)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(fp.stat().st_size))
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()

    def _post_review_run(self):
        """跑一次完整审查（确定性预检 + 模型出证），结果落 08_review.json。"""
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}
        d = self._safe_dir(str(data.get("dir") or "").strip())
        if d is None:
            self._json({"error": "目录不存在或不在工程内"}, 404)
            return
        try:
            from engine import reviewer as RV
            rec = RV.review(d, scope=str(data.get("scope") or ""),
                            use_llm=bool(data.get("use_llm", True)))
            self._json(rec)
        except Exception as e:  # noqa: BLE001
            self._json({"error": f"审查失败：{type(e).__name__}: {e}"}, 500)

    def _post_goal_new(self):
        """为一个产物目录建目标：把「这版论文做到可交付」变成可跨轮追踪的对象。"""
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}
        d = self._safe_dir(str(data.get("dir") or "").strip())
        if d is None:
            self._json({"error": "目录不存在或不在工程内"}, 404)
            return
        from engine import goal as GL
        obj = str(data.get("objective") or "").strip() or \
            f"把 {d.name} 这版论文做到可交付：闸门无 fail、审查无 error、正文数字全部可追溯"
        g = GL.create(obj, session_id=str(data.get("session_id") or ""),
                      criteria=data.get("criteria") or [
                          "闸门报告判定可交付",
                          "审查官没有 error 级发现",
                          "正文每个小数都能在实验产物里找到",
                      ],
                      max_auto_turns=int(data.get("max_auto_turns") or 5))
        g["out_dir"] = str(d)
        GL._save(g)
        self._json({"goal": g, "summary": GL.summary(g)})

    def _post_session(self):
        """协作会话 API：new / send / plan / approve / revise。

        批准后才启动流水线——这是「计划即编辑边界」的落点。
        """
        from engine import assistant as AS

        action = self.path.rsplit("/", 1)[-1]
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}
        sid = str(data.get("id") or "").strip()

        if action == "new":
            self._json(AS.create(str(data.get("topic") or "").strip()))
            return
        if action == "send":
            msg = str(data.get("message") or "").strip()
            if not msg:
                self._json({"error": "消息不能为空"}, 400)
                return
            self._json(AS.send(sid, msg))
            return
        if action == "plan":
            self._json(AS.build_plan(sid))
            return
        if action == "revise":
            ins = str(data.get("instruction") or "").strip()
            if not ins:
                self._json({"error": "修改意见不能为空"}, 400)
                return
            self._json(AS.revise(sid, ins))
            return
        if action == "approve":
            r = AS.approve(sid, str(data.get("note") or ""))
            if r.get("error"):
                self._json(r, 400)
                return
            # 批准后真正启动流水线。用计划里的目标/数据/方法/指标拼成 topic，
            # 走现有 run_pipeline——执行逻辑完全复用，不另起炉灶。
            plan = r.get("plan") or {}
            bits = [str(plan.get("objective") or "").strip()]
            methods = plan.get("methods") or []
            if methods:
                bits.append("比较方法：" + "、".join(str(x) for x in methods))
            if plan.get("metric"):
                bits.append("主指标：" + str(plan["metric"]))
            topic = "；".join(b for b in bits if b)[:500] or "研究任务"
            tid = _next_id()
            out = ROOT / "out" / "_sessions" / sid / "run"
            with _lock:
                TASKS[tid] = {"status": "running", "log": [], "out_dir": str(out), "proc": None,
                              "started_at": time.time(), "source": "collab", "session_id": sid}
            # 会话目录不在 _safe_dir 白名单里，run_pipeline 直接收 Path，可绕过该校验
            provider = {}
            try:
                base, model, extra, style = _provider_config(data)
                provider = {"base_url": base, "model": model,
                            "extra_body": extra, "param_style": style}
            except ValueError as e:
                provider = {}
            # 数据集必须用规范化后的键（iris / wine / 文件路径），
            # 不能把计划里那句自然语言「sklearn 内置 iris 数据集（150 样本）」直接当数据集名。
            dataset_key = str(plan.get("dataset_key") or "").strip() \
                or AS.normalize_dataset(plan.get("data") or "")
            threading.Thread(
                target=run_pipeline,
                args=(tid, "plan", topic, dataset_key, 1, out,
                      str(data.get("api_key") or "").strip() or None,
                      None, None, "", "", "method_comparison", None,
                      provider.get("base_url"), provider.get("model"),
                      provider.get("extra_body"), provider.get("param_style")),
                daemon=True,
            ).start()
            self._json({"state": "running", "task_id": tid, "plan": plan,
                        "message": "计划已批准，流水线已启动"})
            return
        self._json({"error": f"未知会话操作：{action}"}, 404)

    def do_POST(self):
        if urllib.parse.urlsplit(self.path).path.startswith('/api/chris/'):
            self._chris_proxy()
            return
        # 协作会话：先聊需求 → 出计划 → 人批准 → 才跑流水线
        if self.path.startswith("/api/session/"):
            self._post_session()
            return
        # 审查官：跑一次带模型的完整审查（慢，要十几秒到一两分钟）
        if self.path == "/api/review/run":
            self._post_review_run()
            return
        if self.path == "/api/goal/new":
            self._post_goal_new()
            return
        if self.path == "/api/lit-choices":
            self._post_lit_choices()
            return
        if self.path != "/api/run":
            self._send(404, b"not found")
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}

        mode = data.get("mode", "plan")
        topic = (data.get("topic") or "").strip()
        dataset = (data.get("dataset") or "").strip()
        paper_type = (data.get("paper_type") or "method_comparison").strip()
        # 合法类型以论文类型注册表为准（新增类型不必改这里）
        try:
            from paper.thesis_template import paper_type_registry
            _valid_pt = set(paper_type_registry().keys())
        except Exception:  # noqa: BLE001
            _valid_pt = {"method_comparison", "survey", "theory"}
        if paper_type not in _valid_pt:
            self._json({"error": "论文类型只支持 method_comparison / survey / theory"}, 400)
            return
        # 论文类型素材：前端传 JSON 对象（或 JSON 字符串），原样转交 --spec-extra
        type_material = data.get("type_material")
        if isinstance(type_material, str):
            try:
                type_material = json.loads(type_material) if type_material.strip() else None
            except Exception:  # noqa: BLE001
                type_material = None
        if not isinstance(type_material, dict) or not type_material:
            type_material = None
        if paper_type == "survey":
            type_material = None
        rounds = int(data.get("rounds", 3))
        api_key = (data.get("api_key") or "").strip() or None
        try:
            base_url, model, extra_body, param_style = _provider_config(data)
        except ValueError as e:
            self._json({"error": str(e)}, 400)
            return
        target = (data.get("target") or "").strip()
        sep = (data.get("sep") or "").strip()
        data_url = (data.get("data_url") or "").strip() or None
        data_b64 = (data.get("data_b64") or "").strip()
        data_filename = (data.get("data_filename") or "upload.csv").strip()

        if mode == "open":  # 打开已有目录，不跑流水线
            d = self._safe_dir((data.get("dir") or "").strip())
            if d is None:
                self._json({"error": "目录不存在或不在工程内"}, 404)
                return
            tid = _next_id()
            with _lock:
                TASKS[tid] = {"status": "done", "log": [f"[open] 加载 {d}"],
                              "out_dir": str(d), "proc": None}
            self._json({"task_id": tid, "open": True})
            return

        if not topic:
            self._json({"error": "主题不能为空"}, 400)
            return
        try:
            _validate_topic(topic)
        except ValueError as e:
            self._json({"error": str(e)}, 400)
            return

        # 处理上传文件（base64 解码落盘）
        data_path = None
        if data_b64:
            import base64
            try:
                # 去掉 data:xxx;base64, 前缀
                if "," in data_b64:
                    data_b64 = data_b64.split(",", 1)[1]
                blob = base64.b64decode(data_b64)
                suffix = ".xlsx" if data_filename.lower().endswith((".xlsx", ".xls")) else ".csv"
                out_dir = ROOT / "out_web" / "_uploads"
                out_dir.mkdir(parents=True, exist_ok=True)
                fpath = out_dir / f"upload_{_next_id()}{suffix}"
                fpath.write_bytes(blob)
                data_path = str(fpath)
            except Exception as e:  # noqa: BLE001
                self._json({"error": f"文件解码失败：{e}"}, 400)
                return

        tid = _next_id()
        out_dir = ROOT / "out_web" / tid
        out_dir.mkdir(parents=True, exist_ok=True)
        log_head = f"[server] 启动流水线：mode={mode} topic={topic} paper_type={paper_type}"
        if base_url:
            # 只记域名和模型名，绝不把 Key 或带密钥的完整 URL 写进日志
            log_head += f" | 接口={urllib.parse.urlparse(base_url).netloc} 模型={model or '自动'}"
        if type_material:
            log_head += f" | 类型素材字段={len(type_material)}"
        if data_url:
            log_head += f" | 数据集网址={data_url}"
        elif data_path:
            log_head += f" | 上传文件={data_path}"
        else:
            log_head += f" | 数据集={dataset or '自动'}"
        with _lock:
            TASKS[tid] = {"status": "running", "log": [log_head],
                          "out_dir": str(out_dir), "proc": None, "source": "workbench",
                          "topic": topic, "paper_type": paper_type, "started_at": time.time()}
            # 只保留最近 60 个已结束任务，防止长驻进程内存无限增长
            if len(TASKS) > 60:
                for k in list(TASKS):
                    if len(TASKS) <= 60:
                        break
                    if TASKS[k].get("status") != "running":
                        TASKS.pop(k, None)
        threading.Thread(
            target=run_pipeline,
            args=(tid, mode, topic, dataset, rounds, out_dir, api_key, data_path, data_url,
                  target, sep, paper_type, type_material,
                  base_url, model, extra_body, param_style),
            daemon=True,
        ).start()
        self._json({"task_id": tid})

    def log_message(self, *args):  # 静默默认访问日志
        pass


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"AutoResearch 网页界面已启动： http://{HOST}:{PORT}")
    print(f"工程目录： {ROOT}")
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")


if __name__ == "__main__":
    main()
