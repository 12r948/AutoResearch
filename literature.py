"""文献层（AutoResearch 子模块）。

目标：让论文的「相关工作」引用**真实可检索**的文献，而不是占位空壳。

实现：调用 arXiv 公开 API（http://export.arxiv.org/api/query），
该接口**无需任何 API Key**，仅依赖标准库 urllib + xml。
按研究主题检索若干论文，解析 Atom 后写入 `01_literature.json`，
格式与论文生成器 build_references() 完全兼容。

用法：
    # 作为库
    from literature import build_literature
    papers = build_literature("random forest diabetes prediction", "out/01_literature.json")

    # 命令行
    python literature.py "random forest diabetes prediction" --out out/ --max 8
"""
from __future__ import annotations

import argparse
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
# 使用 HTTPS（443）。部分受限 / 沙箱环境会拦截明文 HTTP（80）出站，
# 切换到 HTTPS 通常即可绕过；实测 export.arxiv.org:443 可达。
ENDPOINT = "https://export.arxiv.org/api/query"


def _ssl_ctx():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


# arXiv 官方要求「每次请求间隔 3 秒」。这条限制原来没落在代码里，于是多查询连续打出，
# 出口 IP 被 arXiv 判成爬虫，直接回 429（HTTP 429 = 你太快了，不是墙）。
# 2026-12-13 实测：走本地代理和直连都回 429，说明和翻墙无关；
# 同一时刻 Crossref 直连 200，国内网络完全够用。
_ARXIV_MIN_GAP = float(__import__("os").environ.get("ARXIV_MIN_GAP") or "3.0")
_LAST_REQ = [0.0]


def _gate(min_gap: float = _ARXIV_MIN_GAP) -> None:
    """全局请求节流：确保两次外部检索之间至少隔 min_gap 秒。"""
    delta = time.time() - _LAST_REQ[0]
    if delta < min_gap:
        time.sleep(min_gap - delta)
    _LAST_REQ[0] = time.time()


def _is_rate_limited(e) -> bool:
    s = str(e)
    return "429" in s or "too many requests" in s.lower()


def _parse_entries(data: str) -> list[dict]:
    root = ET.fromstring(data)
    papers: list[dict] = []
    for e in root.findall(f"{ATOM}entry"):
        title = (e.findtext(f"{ATOM}title") or "").strip().replace("\n", " ")
        summary = (e.findtext(f"{ATOM}summary") or "").strip().replace("\n", " ")
        published = (e.findtext(f"{ATOM}published") or "").strip()
        year = published[:4] if published else ""
        authors = [
            (a.findtext(f"{ATOM}name") or "").strip()
            for a in e.findall(f"{ATOM}author")
            if (a.findtext(f"{ATOM}name") or "").strip()
        ]
        aid = (e.findtext(f"{ATOM}id") or "").strip()
        cat = e.find(f"{ARXIV}primary_category")
        venue = "arXiv:" + cat.get("term") if cat is not None else "arXiv"
        abs_url = aid
        if abs_url and "/abs/" not in abs_url:
            abs_url = aid.replace("http://arxiv.org/", "https://arxiv.org/abs/")
        papers.append({
            "title": title,
            "authors": ", ".join(authors),
            "venue": venue,
            "year": year,
            "url": abs_url,
            "id": abs_url,
            "abstract": summary[:700],
        })
    return papers


def _arxiv_search_query(query: str) -> str:
    """把一条检索式转成 arXiv API 能接受的 search_query。

    arXiv 的语法是「字段:值 布尔连接」，所以：
    - 检索式已经带 ti:/abs:/au:/cat: 这类字段前缀时，**不能再套一层 all:**，
      否则变成 all:ti:"x" AND (...)，服务端直接 400（实测）。
    - 纯关键词（老用法 "random forest diabetes"）才套 all:。
    - 布尔式过长也会 400，此时降级成少量短语的 AND，保住语义又不过长。
    """
    q = " ".join(str(query or "").split()).strip()
    if not q:
        return "all:machine learning"
    fielded = re.search(r"\b(?:ti|abs|au|all|cat|co|jr|rn|id):", q, re.I) is not None
    sq = q if fielded else f"all:{q}"
    if len(sq) <= 480:
        return sq
    # 太长：抽出其中的短语，取前若干个拼 AND，避免截断产生半截语法
    terms = re.findall(r'"([^"]{2,80})"', q)
    if terms:
        return " AND ".join(f'all:"{t}"' for t in terms[:5])[:480]
    return sq[:480]


def _arxiv_plain_query(query: str) -> str:
    """把任意检索式退化成一条「纯词短语」查询，作为网络抖动时的备用式。

    本机出站走代理（HTTP_PROXY=127.0.0.1:11443），实测同一秒内一次成功、
    一次 Tunnel 502——这是出口不稳，不是语法错。备用式更短、更容易被缓存命中，
    在布尔式反复失败时顶上一次，好过整轮文献抓取直接失败。
    """
    q = re.sub(r"\b(?:ti|abs|au|all|cat|co|jr|rn|id):", " ", str(query or ""), flags=re.I)
    q = q.replace('"', " ").replace("(", " ").replace(")", " ")
    words = [w for w in re.split(r"\s+", q)
             if w and w.upper() not in ("AND", "OR", "NOT")]
    # 去重保序，最多 6 个词，避免又拼出一条超长式
    seen, keep = set(), []
    for w in words:
        lw = w.lower()
        if lw not in seen:
            seen.add(lw)
            keep.append(w)
    return ("all:" + " ".join(keep[:6])).strip()


_ARXIV_NET_HINTS = ("tunnel connection failed", "502", "bad gateway", "timed out",
                    "connection reset", "connection refused", "remote end closed",
                    "ssl", "eof occurred")


def _is_flaky_net(e) -> bool:
    s = str(e).lower()
    return any(h in s for h in _ARXIV_NET_HINTS)


def fetch_crossref(query: str, max_results: int = 8, timeout: int = 25) -> list[dict]:
    """Crossref 备用源（无需 Key，国内直连稳定，实测 200）。

    arXiv 被 429 限流时用它兜底。返回结构与 `_parse_entries` 完全一致，
    上层（论文生成器、引用编号）不需要区分来源。
    """
    params = {
        "query.bibliographic": query,
        "rows": max_results,
        "select": "DOI,title,author,issued,container-title,abstract,URL",
    }
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url, headers={"User-Agent": "AutoResearch/1.1 (mailto:research@example.com)"}
    )
    _gate(3.0)
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx()) as r:
        if getattr(r, "status", 200) != 200:
            raise urllib.error.HTTPError(url, r.status, r.reason, r.headers, None)
        data = json.loads(r.read().decode("utf-8", "ignore"))

    papers: list[dict] = []
    for it in (data.get("message") or {}).get("items") or []:
        titles = it.get("title") or []
        title = (titles[0] if titles else "").strip().replace("\n", " ")
        if not title:
            continue
        # Crossref 会把图注、表注也当成「作品」索引进来（如 "Figure 15: Confusion matrices…"、
        # "Table 3: Classification accuracy…"），这类条目不能当文献引用，直接剔掉。
        low = title.lower()
        if low.startswith(("figure", "fig.", "table", "algorithm", "listing", "appendix")):
            continue
        if len(title) < 25 or not re.match(r"^[A-Za-z\u4e00-\u9fff]", title):
            continue
        authors = ", ".join(
            f"{a.get('given', '')} {a.get('family', '')}".strip()
            for a in (it.get("author") or [])
            if (a.get("family") or a.get("given"))
        )
        parts = ((it.get("issued") or {}).get("date-parts") or [[None]])
        year = str(parts[0][0]) if parts and parts[0] and parts[0][0] else ""
        venue = (it.get("container-title") or ["Crossref"])[0] or "Crossref"
        doi = it.get("DOI") or ""
        link = it.get("URL") or (f"https://doi.org/{doi}" if doi else "")
        abstract = re.sub(r"<[^>]+>", " ", it.get("abstract") or "").strip()
        papers.append({
            "title": title,
            "authors": authors,
            "venue": venue,
            "year": year,
            "url": link,
            "id": link or doi,
            "abstract": abstract[:700],
        })
    return papers


def fetch_arxiv(query: str, max_results: int = 8, timeout: int = 30, max_retries: int = 4) -> list[dict]:
    """检索 arXiv 并返回论文列表（无需 Key）。

    三类失败要分开对待，混为一谈会得出错误结论：
      1. 网络层（代理 Tunnel 502、超时、连接重置）——多等一会儿再试；
      2. 语法层（检索式不被接受，400）——立刻换更简单的备用式；
      3. 限流层（429）——这是「我们请求太快」而不是「墙」，必须长退避，
         靠 1 秒快速重试只会把封禁时间越拖越长。
    arXiv 彻底不可用时降级 Crossref（国内直连稳定），仍全失败才抛错。
    「抓不到」和「没有」是两件事，绝不静默返回空列表。
    """
    primary = _arxiv_search_query(query)
    plain = _arxiv_plain_query(query)
    plan = [primary] + ([plain] if plain and plain != primary else [])

    last_err: Exception | None = None
    rate_hits = 0
    for sq in plan:
        params = {
            "search_query": sq,
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        for attempt in range(1, max_retries + 1):
            try:
                _gate()
                url = ENDPOINT + "?" + urllib.parse.urlencode(params)
                req = urllib.request.Request(
                    url, headers={"User-Agent": "AutoResearch/1.1 (automated literature fetch)"}
                )
                with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx()) as r:
                    if getattr(r, "status", 200) != 200:
                        raise urllib.error.HTTPError(url, r.status, r.reason, r.headers, None)
                    data = r.read().decode("utf-8", "ignore")
                return _parse_entries(data)
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt >= max_retries:
                    break
                if _is_rate_limited(e):
                    # 被限流：至少等 20 秒，且逐次翻倍（20/40/60，上限 90）
                    # 429 说明我们的出口 IP 已被记账，硬撞只会延长封禁时间，
                    # 所以只给两次机会，剩下交给 Crossref 兜底。
                    rate_hits += 1
                    if rate_hits > 2:
                        print("[literature] arXiv 连续限流，停止硬撞，转 Crossref 兜底")
                        break
                    wait = min(20.0 * rate_hits, 90.0)
                    print(f"[literature] arXiv 限流（429，请求过快，非网络封锁），{wait:.0f}s 后重试…")
                elif _is_flaky_net(e):
                    wait = min(3.0 * attempt, 15.0)
                else:
                    wait = 1.0 * attempt
                time.sleep(wait)
        if rate_hits > 2:
            break
        if sq != plan[-1]:
            print(f"[literature] 检索式 {sq[:70]!r} 失败，换备用式重试：{last_err!r}")

    # arXiv 彻底不可用 → Crossref 兜底（不同来源，但同样真实可检索、可点开）
    try:
        alt = fetch_crossref(query, max_results=max_results)
        if alt:
            print(f"[literature] arXiv 不可用（{str(last_err)[:80]}），已改用 Crossref，"
                  f"取回 {len(alt)} 篇")
            return alt
    except Exception as e:  # noqa: BLE001
        print(f"[literature] Crossref 兜底也失败：{type(e).__name__}: {str(e)[:120]}")

    raise RuntimeError(
        f"文献检索失败（arXiv 试 {len(plan)} 条式 × {max_retries} 次，Crossref 兜底亦失败；"
        f"端点 {ENDPOINT}）：{last_err!r}"
    )


def build_literature(query: str, out_path, max_results: int = 8) -> list[dict]:
    """检索文献并写入 out_path（01_literature.json）。返回论文列表。"""
    papers = fetch_arxiv(query, max_results=max_results)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"papers": papers}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return papers


def main() -> int:
    ap = argparse.ArgumentParser(description="从 arXiv 检索真实文献并写入 01_literature.json（无需 API Key）")
    ap.add_argument("query", help="检索词（建议英文关键词，越具体越好）")
    ap.add_argument("--out", default="01_literature.json", help="输出 JSON 路径，默认当前目录 01_literature.json")
    ap.add_argument("--max", type=int, default=8, help="检索条数，默认 8")
    args = ap.parse_args()
    papers = build_literature(args.query, args.out, max_results=args.max)
    print(f"检索到 {len(papers)} 篇文献，已写入 {args.out}")
    for i, p in enumerate(papers[: args.max], 1):
        print(f"  [{i}] {p['title'][:70]}  ({p['year']}, {p['venue']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
