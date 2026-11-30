"""论文智能体：确定性编排的五步工作流。

    search  关键词 -> arXiv 候选列表
    load    挑选候选 -> 下载 PDF -> 全文分节 -> 写入论文库
    index   全库 chunk 向量化 -> 建索引
    ask     问题 -> 多样化检索 -> 多论文综合回答 + 证据表
    list    查看论文库 / 候选缓存

为什么是"确定性编排"而不是工具调用
----------------------------------
1.5B 参数的模型在 function calling 上不可靠（容易漏参数、死循环、把 JSON 写坏）。
把"该调哪个工具"交给代码、把"该说什么话"交给模型，稳定性高一个档次，
而且每一步都能单独计时与复现 —— 这对要交算力数据的课程实践更重要。
报告里会如实写作「工作流智能体（workflow agent）」。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_TARGET_TOKENS,
    DATA_DIR,
    GEN_DTYPE,
    GEN_MODEL,
    MIN_PAPERS,
    PER_PAPER_CAP,
    RESULTS_DIR,
    RETRIEVE_K,
)
from discovery import (
    format_candidate_list,
    latest_candidates,
    load_candidates,
    save_candidates,
    search_arxiv,
)
from embedder import build_embedder
from fetcher import add_local_pdf, extract_pages, load_from_candidate
from fulltext import parse_paper
from generator import build_citations, build_messages, fallback_prompt, format_citations
from library import Library
from retrieval import coverage, format_evidence_table, retrieve
from timing import Metrics
from vector_store import VectorStore

INDEX_CHUNKS = "chunks.jsonl"
INDEX_VECTORS = "vectors.npz"
INDEX_META = "meta.json"

# 全部取自 config，改 config.py 才真正生效（此前这里是硬编码常量，
# 导致改 RETRIEVE_K / MIN_PAPERS 完全无效，消融实验会记录错误结果）
DEFAULT_K = RETRIEVE_K
DEFAULT_PER_PAPER_CAP = PER_PAPER_CAP
DEFAULT_MIN_PAPERS = MIN_PAPERS


class AgentError(RuntimeError):
    """工作流前置条件不满足（库为空、索引缺失等）。"""


class PaperAgent:
    """论文智能体的编排核心。"""

    def __init__(
        self,
        data_dir: str | Path = DATA_DIR,
        embedder: str = "bert",
        dry_run: bool = False,
        gen_model: str = GEN_MODEL,
        dtype: str = GEN_DTYPE,
        device: str | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.library = Library(self.data_dir / "library")
        self.candidates_dir = self.data_dir / "candidates"
        self.index_dir = self.data_dir / "index"
        self.embedder_kind = embedder
        self.dry_run = dry_run
        self.gen_model = gen_model
        self.dtype = dtype
        self.device = device

        self._embedder = None
        self._generator = None
        self._chunks: list[dict] | None = None
        self._vectors: np.ndarray | None = None

    # ── 惰性资源 ────────────────────────────────────────────────────
    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = build_embedder(self.embedder_kind)
            self._embedder.load()
        return self._embedder

    @property
    def generator(self):
        if self.dry_run:
            raise AgentError("dry-run 模式下不加载生成模型")
        if self._generator is None:
            from generator import QwenGenerator

            self._generator = QwenGenerator(
                model_name=self.gen_model, dtype=self.dtype, device=self.device
            )
            self._generator.load()
        return self._generator

    # ── ① 发现 ──────────────────────────────────────────────────────
    def search(self, keywords: str, limit: int = 10, save: bool = True) -> dict:
        results = search_arxiv(keywords, limit=limit)
        path = save_candidates(results, self.candidates_dir, keywords) if save else None
        return {"query": keywords, "n_results": len(results), "results": results, "path": path}

    def last_candidates(self) -> dict | None:
        return latest_candidates(self.candidates_dir)

    # ── ② 入库 ──────────────────────────────────────────────────────
    def load(
        self,
        refs: list[str],
        candidate_file: str | Path | None = None,
        force: bool = False,
    ) -> list[dict]:
        """refs 可以是候选列表里的序号（"1"）或 arXiv ID（"2402.03216"）。

        force=True 时，对已入库的论文复用本地 PDF 重新解析（不重新下载），
        使入库步骤可以反复执行而不依赖网络。
        """
        payload = (
            load_candidates(candidate_file) if candidate_file else self.last_candidates()
        )
        if not payload:
            raise AgentError("没有候选缓存，请先运行 search")
        picked = _pick_candidates(payload.get("results", []), refs)
        if not picked:
            raise AgentError(f"没有匹配到候选：{refs}")

        known = {p.get("arxiv_id"): pid for pid, p in self.library.papers.items()}
        loaded: list[dict] = []
        for cand in picked:
            arxiv_id = cand.get("arxiv_id")
            existing = known.get(arxiv_id)

            # --force：复用已落盘的 PDF 重新解析，不重新下载。
            # 这样做有两个用处：① 调完清洗/分节规则后无需重下即可重放入库；
            # ② 同一条命令可以反复执行而不触发 arXiv 限流（便于调参后重放）
            if existing and force:
                pdf = self.library.pdf_path(existing)
                if pdf.exists():
                    try:
                        result = self._reparse_pdf(existing, pdf)
                        print(f"  ↻ {existing} 已用本地 PDF 重新解析（未下载）")
                        loaded.append(result)
                        continue
                    except Exception as exc:
                        print(f"  重新解析失败 {existing}: {exc}")
                else:
                    print(f"  {existing} 无本地 PDF，改为重新下载")

            if existing:
                print(f"  跳过 {arxiv_id}（已在库中；加 --force 可复用本地 PDF 重新解析）")
                continue

            try:
                result = load_from_candidate(self.library, cand)
            except Exception as exc:
                print(f"  失败 {arxiv_id}: {exc}")
                continue
            self.library.papers[result["record"]["paper_id"]]["arxiv_id"] = arxiv_id
            loaded.append(result)
        self.library.save()
        self._chunks = None
        self._vectors = None
        return loaded

    def _reparse_pdf(self, paper_id: str, pdf: Path) -> dict:
        """用当前清洗/分节规则重新解析已有的 PDF，并覆盖全文、章节与切片。"""
        record = self.library.get(paper_id) or {}
        pages = extract_pages(pdf)
        if not pages or not any(p.strip() for p in pages):
            raise AgentError(f"{paper_id} 抽取不到文本（可能是扫描版 PDF）")
        parsed = parse_paper(pages, paper_id=paper_id, title=record.get("title") or "")
        self.library.save_fulltext(paper_id, parsed["fulltext"])
        self.library.save_sections(paper_id, parsed["sections"])
        self.library.save_chunks(paper_id, parsed["chunks"])
        updated = self.library.add(
            paper_id,
            {
                "title": parsed["title"],
                "lang": record.get("lang") or parsed["lang"],
                "arxiv_id": record.get("arxiv_id"),
                "n_pages": parsed["stats"]["n_pages"],
                "n_sections": parsed["stats"]["n_sections"],
                "n_chunks": parsed["stats"]["n_chunks"],
            },
        )
        return {"record": updated, "stats": parsed["stats"], "sections": parsed["sections"]}

    def add_local(self, pdf_path: str | Path, paper_id: str | None = None) -> dict:
        result = add_local_pdf(self.library, pdf_path, paper_id=paper_id)
        self.library.save()
        self._chunks = None
        self._vectors = None
        return result

    def remove_paper(self, paper_id: str) -> bool:
        ok = self.library.remove(paper_id)
        if ok:
            self.library.save()
            self._chunks = None
            self._vectors = None
        return ok

    def list_papers(self) -> list[dict]:
        return [self.library.papers[pid] for pid in self.library.ids()]

    # ── ③ 建索引 ────────────────────────────────────────────────────
    def build_index(self) -> dict:
        chunks = self.library.load_chunks()
        if not chunks:
            raise AgentError("论文库为空或尚未抽取，请先 load 论文")

        # 先把模型加载完、再开始计时：否则冷启动（含首次 kernel 编译）会混进嵌入吞吐。
        # 实测误差极大 —— 云端把 120.7 chunks/s 误报成 3.6 chunks/s（33 倍）。
        load_started = time.perf_counter()
        embedder = self.embedder
        embed_load_s = time.perf_counter() - load_started

        started = time.perf_counter()
        vectors = embedder.encode([c["text"] for c in chunks], kind="passage")
        embed_s = time.perf_counter() - started

        self.index_dir.mkdir(parents=True, exist_ok=True)
        np.savez(str(self.index_dir / INDEX_VECTORS), vectors=vectors)
        with (self.index_dir / INDEX_CHUNKS).open("w", encoding="utf-8") as fh:
            for chunk in chunks:
                fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        store = VectorStore(vectors)
        meta = {
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "embedder": self.embedder_kind,
            "n_papers": len({c["paper_id"] for c in chunks}),
            "n_chunks": len(chunks),
            "dim": int(vectors.shape[1]),
            "backend": store.backend,
            "index_bytes": store.n_bytes,
            "embed_load_seconds": round(embed_load_s, 3),
            "embed_seconds": round(embed_s, 3),
            "chunks_per_second": round(len(chunks) / embed_s, 1) if embed_s > 0 else None,
            "chunks_including_load_per_second": (
                round(len(chunks) / (embed_s + embed_load_s), 1)
                if (embed_s + embed_load_s) > 0
                else None
            ),
        }
        (self.index_dir / INDEX_META).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._chunks, self._vectors = chunks, vectors

        # 指标落盘：此前 timing.Metrics 从未被调用，results/timing.csv 永远不生成
        try:
            metrics = Metrics()
            metrics.record("embed_load_seconds", meta["embed_load_seconds"])
            metrics.record("embed_seconds", meta["embed_seconds"])
            metrics.record("chunks_per_second", meta["chunks_per_second"] or 0, unit="chunk/s")
            metrics.record("n_chunks", len(chunks), unit="count")
            metrics.record("n_papers", meta["n_papers"], unit="count")
            metrics.record("index_bytes", meta["index_bytes"], unit="byte")
            metrics.to_csv(RESULTS_DIR / "timing.csv")
            metrics.to_json(RESULTS_DIR / "run_index.json")
        except Exception as exc:  # 指标落盘失败不应影响建库
            print(f"  [warn] 指标落盘失败：{exc}")
        return meta

    def _ensure_index(self) -> None:
        if self._chunks is not None and self._vectors is not None:
            return
        vectors_path = self.index_dir / INDEX_VECTORS
        chunks_path = self.index_dir / INDEX_CHUNKS
        if not vectors_path.exists() or not chunks_path.exists():
            self.build_index()
            return

        with chunks_path.open(encoding="utf-8") as fh:
            chunks = [json.loads(line) for line in fh if line.strip()]
        vectors = np.load(str(vectors_path))["vectors"]

        # 库发生变化后索引会过期。只比较 chunk 总数不够：同一 paper_id 重新 load
        # 且块数相同时会误判为"未变化"，于是拿旧向量配新引用 —— 静默错误。
        # 改用 chunk_id + 文本长度 的指纹做严格比对。
        current = self.library.load_chunks()
        if _chunks_fingerprint(chunks) != _chunks_fingerprint(current):
            self.build_index()
            return
        self._chunks, self._vectors = chunks, vectors

    # ── ④ 问答 ──────────────────────────────────────────────────────
    def ask(
        self,
        question: str,
        k: int = DEFAULT_K,
        per_paper_cap: int = DEFAULT_PER_PAPER_CAP,
        min_papers: int = DEFAULT_MIN_PAPERS,
    ) -> dict:
        self._ensure_index()

        # 嵌入模型加载也必须排除在检索计时之外（此前它被算进了 retrieve_seconds，
        # 云端因此把 4.99s 记成"检索耗时"，真实值只有几十毫秒）
        load_started = time.perf_counter()
        embedder = self.embedder
        embed_load_s = time.perf_counter() - load_started

        started = time.perf_counter()
        query_vec = embedder.encode([question], kind="query")
        hits = retrieve(
            self._chunks,
            self._vectors,
            query_vec,
            k=k,
            per_paper_cap=per_paper_cap,
            min_papers=min_papers,
        )
        retrieve_s = time.perf_counter() - started

        result = {
            "question": question,
            "n_hits": len(hits),
            "hits": hits,
            "coverage": coverage(hits),
            "embed_load_seconds": round(embed_load_s, 3),
            "retrieve_seconds": round(retrieve_s, 4),
            "citations": build_citations(hits),
            "evidence_table": format_evidence_table(hits),
            "answer": None,
        }

        if self.dry_run:
            # 不加载模型，但仍把发给模型的 prompt 打印出来，便于校验内容与长度
            messages = build_messages(question, hits)
            result["prompt_preview"] = fallback_prompt(messages)[:2000]
            result["prompt_chars"] = len(fallback_prompt(messages))
            return result

        gen_result = self.generator.answer(question, hits)
        result.update(gen_result)

        # 生成阶段的指标也落盘，供报告直接引用（此前 Metrics 是死代码）
        try:
            metrics = Metrics()
            metrics.record("embed_load_seconds", result["embed_load_seconds"], unit="s")
            metrics.record("retrieve_seconds", result["retrieve_seconds"], unit="s")
            metrics.record("n_hits", result["n_hits"], unit="count")
            metrics.record("coverage_papers", result["coverage"]["n_papers"], unit="count")
            for key, unit in (
                ("prompt_tokens", "tok"),
                ("out_tokens", "tok"),
                ("ttft_s", "s"),
                ("total_s", "s"),
                ("tok_per_s", "tok/s"),
            ):
                if result.get(key) is not None:
                    metrics.record(f"gen_{key}", result[key], unit=unit)
            metrics.to_csv(RESULTS_DIR / "timing.csv")
            metrics.to_json(RESULTS_DIR / "run_ask.json")
        except Exception as exc:
            print(f"  [warn] 指标落盘失败：{exc}")
        return result


def _chunks_fingerprint(chunks: list[dict]) -> str:
    """chunk 集的指纹，用于判断索引是否失效。

    只比数量不够：同一 paper_id 重新 load 后块数可能不变而内容已变，
    那会拿旧向量配新引用。这里把 chunk_id 与文本长度都纳入。
    """
    digest = hashlib.sha1()
    for chunk in chunks:
        digest.update(str(chunk.get("chunk_id", "")).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(len(chunk.get("text", ""))).encode("utf-8"))
        digest.update(b"\x01")
    return digest.hexdigest()


# ── 候选挑选 ────────────────────────────────────────────────────────
def _pick_candidates(results: list[dict], refs: list[str]) -> list[dict]:
    """支持用列表序号或 arXiv ID 指定要入库的论文。"""
    picked: list[dict] = []
    seen: set[str] = set()
    for ref in refs:
        ref = str(ref).strip()
        hit = None
        if ref.isdigit():
            idx = int(ref) - 1
            if 0 <= idx < len(results):
                hit = results[idx]
        if hit is None:
            for item in results:
                if item.get("arxiv_id") == ref:
                    hit = item
                    break
        if hit and hit.get("arxiv_id") not in seen:
            seen.add(hit.get("arxiv_id"))
            picked.append(hit)
    return picked


# ── 命令行 ──────────────────────────────────────────────────────────
def _print_papers(agent: PaperAgent) -> None:
    papers = agent.list_papers()
    if not papers:
        print("论文库为空。先运行： python src/agent.py search \"关键词\"")
        return
    print(f"{'ID':5s} {'年':5s} {'块':>4s} {'页':>4s} {'语':3s} 标题")
    print("-" * 78)
    for p in papers:
        print(
            f"{p['paper_id']:5s} {str(p.get('year') or '-'):5s} "
            f"{str(p.get('n_chunks') or '-'):>4s} {str(p.get('n_pages') or '-'):>4s} "
            f"{p.get('lang') or '-':3s} {(p.get('title') or '')[:44]}"
        )
    print("-" * 78)
    print(f"共 {len(papers)} 篇；" + str(agent.library.stats()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent", description="论文智能体：关键词检索 -> 选择性入库 -> 多论文综合问答"
    )
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="数据根目录")
    parser.add_argument("--embedder", default="bert", choices=["bert", "hashing"])
    parser.add_argument("--dry-run", action="store_true", help="不加载生成模型，只做检索与 prompt 预览")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="按关键词检索 arXiv")
    p_search.add_argument("keywords")
    p_search.add_argument("--limit", type=int, default=10)

    p_load = sub.add_parser("load", help="把候选论文下载入库")
    p_load.add_argument("refs", nargs="+", help="候选序号或 arXiv ID")
    p_load.add_argument("--from", dest="candidate_file", default=None)
    p_load.add_argument(
        "--force",
        action="store_true",
        help="已入库的论文复用本地 PDF 重新解析（不重新下载），便于反复执行",
    )

    sub.add_parser("list", help="查看论文库")
    sub.add_parser("candidates", help="查看最近一次检索结果")
    sub.add_parser("index", help="重建向量索引")

    p_add = sub.add_parser("add", help="手工添加本地 PDF")
    p_add.add_argument("pdf")
    p_add.add_argument("--id", dest="paper_id", default=None)

    p_rm = sub.add_parser("remove", help="从论文库删除")
    p_rm.add_argument("paper_id")

    p_ask = sub.add_parser("ask", help="提问")
    p_ask.add_argument("question")
    p_ask.add_argument("--k", type=int, default=DEFAULT_K)
    p_ask.add_argument(
        "--min-papers",
        type=int,
        default=DEFAULT_MIN_PAPERS,
        help="至少覆盖几篇论文；设为 1 可关闭『强制跨论文』（当问题只涉及一篇时避免引入无关证据）",
    )
    p_ask.add_argument(
        "--per-paper-cap", type=int, default=DEFAULT_PER_PAPER_CAP, help="单篇论文最多贡献几条证据"
    )

    args = parser.parse_args(argv)
    agent = PaperAgent(
        data_dir=args.data_dir, embedder=args.embedder, dry_run=args.dry_run
    )

    try:
        if args.cmd == "search":
            out = agent.search(args.keywords, limit=args.limit)
            print(format_candidate_list(out["results"]))
            print(f"\n候选已缓存：{out['path']}")
            print(f"入库示例： python src/agent.py load 1 3 5")

        elif args.cmd == "candidates":
            payload = agent.last_candidates()
            if not payload:
                print("还没有检索缓存")
            else:
                print(f"查询：{payload.get('query')}  时间：{payload.get('created_at')}")
                print(format_candidate_list(payload.get("results", [])))

        elif args.cmd == "load":
            loaded = agent.load(args.refs, args.candidate_file, force=args.force)
            for item in loaded:
                st = item["stats"]
                print(
                    f"  ✓ {item['record']['paper_id']}  "
                    f"{st['n_pages']} 页 / {st['n_sections']} 章 / {st['n_chunks']} 块  "
                    f"{item['record']['title'][:40]}"
                )
            if not loaded:
                print("没有新论文入库")

        elif args.cmd == "add":
            item = agent.add_local(args.pdf, args.paper_id)
            st = item["stats"]
            print(f"  ✓ {item['record']['paper_id']}  {st['n_pages']} 页 / {st['n_chunks']} 块")

        elif args.cmd == "remove":
            print("已删除" if agent.remove_paper(args.paper_id) else "未找到该论文")

        elif args.cmd == "list":
            _print_papers(agent)

        elif args.cmd == "index":
            meta = agent.build_index()
            print(json.dumps(meta, ensure_ascii=False, indent=2))

        elif args.cmd == "ask":
            result = agent.ask(
                args.question,
                k=args.k,
                per_paper_cap=args.per_paper_cap,
                min_papers=args.min_papers,
            )
            print(f"\n【问题】{result['question']}")
            print(f"\n检索：命中 {result['n_hits']} 条，覆盖 {result['coverage']['n_papers']} 篇论文"
                  f"（{result['retrieve_seconds']}s）\n")
            print(result["evidence_table"])
            if result.get("answer"):
                print(f"\n【回答】\n{result['answer']}")
                timing = {k: result.get(k) for k in ("prompt_tokens", "out_tokens", "ttft_s", "tok_per_s")}
                print(f"\n生成：{timing}")
            else:
                print("\n[dry-run] 未加载生成模型。发给模型的 prompt 长度："
                      f"{result.get('prompt_chars')} 字符")
                print("-" * 60)
                print(result.get("prompt_preview", ""))
            print(format_citations(result["citations"]))
        return 0
    except AgentError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[失败] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
