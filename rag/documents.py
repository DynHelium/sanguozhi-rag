"""文书阅读视图。只给启用 fold_documents 的 agent 工具用，不改检索块，叙事片段独立编号。"""
import hashlib
import json
from html import escape
from collections import defaultdict
from typing import TYPE_CHECKING

from rag.quotes import source_label

if TYPE_CHECKING:
    from rag.library import Library, Seen


def _label(doc: dict, preceding: str = "") -> str:
    people = doc["author"] + (f" → {doc['recipient']}" if doc["recipient"] else "")
    context = doc["context"]
    background = "" if preceding.rstrip().endswith(context) else f" 背景：{context}"
    return f"{doc['id']} {doc['title']}（{doc['kind']}，{people}）{background}"


def _cover(lib: "Library", sid: str, field: str, text: str, a: int, b: int) -> set[int]:
    """仅接受块拼接能唯一还原整段的情况，忽略切块时增减的排版空白。"""
    indices = lib.by_source[sid]
    pieces = ["".join(lib.chunks[i][field].split()) for i in indices]
    src, joined = "".join(text.split()), "".join(pieces)
    start = joined.find(src)
    if not src or start < 0 or start != joined.rfind(src):
        raise ValueError(f"源段与切块不匹配：{sid} {field}")
    left = start + len("".join(text[:a].split()))
    right = start + len("".join(text[:b].split()))
    out, pos = set(), 0
    for i, part in zip(indices, pieces):
        if pos < right and pos + len(part) > left:
            out.add(i)
        pos += len(part)
    if not out or left >= right:
        raise ValueError(f"无有效文书内容：{sid} {field}")
    return out


class DocumentView:
    """在完整源段上折叠。切块时白话按句对齐或近似切分，不能用块内偏移猜文书边界。"""

    @classmethod
    def load(cls, lib: "Library") -> "DocumentView":
        from rag import config

        processed = config.DATA_DIR / "processed"
        with (processed / "documents.jsonl").open(encoding="utf-8") as f:
            docs = [json.loads(line) for line in f]
        pack = processed / "document-sources.json"
        if pack.exists():
            data = json.loads(pack.read_text(encoding="utf-8"))
            return cls(lib, docs, data["originals"], data["translations"])
        originals, translations = cls.sources()
        return cls(lib, docs, originals, translations)

    @staticmethod
    def sources():
        from ingest.trans_chunks import PROCESSED, clean, load_translations

        with (PROCESSED / "sanguozhi.jsonl").open(encoding="utf-8") as f:
            originals = {}
            for p in map(json.loads, f):
                originals[p["id"]] = p["text"]
                for i, note in enumerate(p["notes"]):
                    originals[f"{p['id']}n{i}"] = note["text"]
        trans = load_translations()
        return originals, {k: clean(v) for k, v in trans.items()}

    def __init__(self, lib: "Library", docs: list[dict], originals: dict[str, str], trans: dict[str, str]):
        self.by_id: dict[str, list[int]] = {}
        self.by_source: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
        self.chunk_ids: dict[str, set[str]] = {}
        self.by_chunk: dict[str, list[dict]] = defaultdict(list)
        self.first = {s: lib.chunks[indices[0]]["id"] for s, indices in lib.by_source.items()}
        self.trans = trans
        # 独立作品及分节作品用精确的双语切片，不能把同一块里的其他信件登记为已读。
        self.excerpts: dict[str, list[dict]] = defaultdict(list)
        self.sections: dict[tuple[str, int], dict] = {}
        self.section_blocks: dict[str, set[str]] = {}
        self.catalog = {doc["id"]: doc for doc in docs}
        for doc in docs:
            did = doc["id"]
            if not did or did in self.by_id or did in lib.pos or did in lib.by_source or not doc["spans"]:
                raise ValueError(f"文书编号重复、冲突或无区间：{did}")
            indices = set()
            sections = ["section" in span for span in doc["spans"]]
            if any(sections) and not all(sections):
                raise ValueError(f"分节不完整：{did}")
            for span in doc["spans"]:
                covered = set()
                sid = span["source"]
                for text, prefix, digest in ((originals[sid], "", "source_sha256"),
                                             (trans[sid], "trans_", "trans_sha256")):
                    a, b = span[prefix + "start"], span[prefix + "end"]
                    if not (0 <= a < b <= len(text)) or hashlib.sha256(text.encode()).hexdigest() != span[digest]:
                        raise ValueError(f"文书区间或版本不匹配：{did} {sid}")
                    covered.update(_cover(lib, sid, "trans" if prefix else "text", text, a, b))
                indices.update(covered)
                self.by_source[sid].append((span, doc))
                group = doc.get("collection_id")
                if group or "section" in span:
                    number = span.get("section")
                    if "section" in span and (type(number) is not int or number < 0
                            or not span.get("heading") or (did, number) in self.sections):
                        raise ValueError(f"分节无效：{did}")
                    key = did if number is None else f"{did}#{number}"
                    if key in self.excerpts or key in lib.pos or key in lib.by_source or group in self.catalog:
                        raise ValueError(f"阅读号冲突：{key}")
                    raw = originals[sid][span["start"]:span["end"]]
                    modern = trans[sid][span["trans_start"]:span["trans_end"]]
                    item = dict(lib.chunks[min(covered)], id=key, sources=[sid], text=raw,
                                trans=modern, search=modern, doc_id=did)
                    item["headings"] = [*(item.get("headings") or []), doc["title"], sid]
                    if number is not None:
                        item["headings"].append(span["heading"])
                    self.excerpts[did].append(item)
                    if group:
                        self.excerpts[group].append(item)
                    if number is not None:
                        self.sections[did, number] = item
                        self.excerpts[key].append(item)
                        self.section_blocks[key] = {lib.chunks[i]["id"] for i in covered}
                        item["section"] = number
                        item["heading"] = span["heading"]
            self.by_id[did] = sorted(indices)
            self.chunk_ids[did] = {lib.chunks[i]["id"] for i in indices}
            for i in indices:
                self.by_chunk[lib.chunks[i]["id"]].append(doc)
        for sid, parts in self.by_source.items():
            parts.sort(key=lambda pair: pair[0]["start"])
            for (a, _), (b, _) in zip(parts, parts[1:]):
                if a["end"] > b["start"] or a["trans_end"] > b["trans_start"]:
                    raise ValueError(f"文书重叠或顺序不一致：{sid}")

        # 双语各按自身坐标取文书区间的补集。文书两侧不可拼成一段可引用文字。
        self.narratives: dict[str, dict] = {}
        self.by_narrative_source: dict[str, list[str]] = defaultdict(list)
        for sid in sorted({sid for key in self.by_chunk for sid in lib.chunks[lib.pos[key]]["sources"]}):
            a = b = 0
            end = {"start": len(originals[sid]), "trans_start": len(trans[sid])}
            for part in [v for v, _ in self.by_source.get(sid, ())] + [end]:
                raw = originals[sid][a:part["start"]]
                modern = trans[sid][b:part["trans_start"]]
                if bool(raw.strip()) != bool(modern.strip()):
                    raise ValueError(f"叙事区间缺少双语对照：{sid}")
                if modern.strip():
                    key = f"N-{sid}-{a}"
                    base = lib.chunks[lib.by_source[sid][0]]
                    self.narratives[key] = dict(base, id=key, sources=[sid], text=raw,
                                                trans=modern, search=modern)
                    self.by_narrative_source[sid].append(key)
                if part is not end:
                    a, b = part["end"], part["trans_end"]

    def _state(self, did: str, seen: "Seen") -> str:
        if did in seen.num:
            return "已读"
        if did in self.section_blocks:
            ids = self.section_blocks[did]
        else:
            ids = self.chunk_ids[did]
            if did in self.excerpts and self.excerpts[did][0].get("section") is not None:
                states = {self._state(item["id"], seen) for item in self.excerpts[did]}
                return next(iter(states)) if len(states) == 1 else "部分未读"
        read = ids.intersection(seen.num)
        return "已读" if read == ids else "部分未读" if read else "未读"

    def _reference(self, sid: str, seen: "Seen") -> str:
        # 同一源段可能含多篇文书。只复用预览，阅读状态随主动 read 更新。
        parts = self.by_source.get(sid, ())
        if len(parts) == 1 and "section" in parts[0][0]:
            span, doc = parts[0]
            key = f"{doc['id']}#{span['section']}"
            return f"【{sid} 预览见前文；{doc['id']} section={span['section']} {self._state(key, seen)}】"
        ids = dict.fromkeys(doc["id"] for _, doc in parts)
        states = "，".join(f"{did} {self._state(did, seen)}" for did in ids)
        return f"【{sid} 预览见前文" + (f"；{states}" if states else "") + "】"

    def _preview(self, sid: str, seen: "Seen", log: dict) -> str:
        out = []
        shown = set()
        start = 0

        def narrative(offset: int) -> None:
            item = self.narratives.get(f"N-{sid}-{offset}")
            if item is None:
                return
            # 事实可引用白话。只有 read 该叙事后才允许逐字核对原文。
            num = seen.register(dict(item, text="", translation_only=True))
            log.setdefault("narratives", []).append(item["id"])
            out.append(f"[{num}] ({item['id']}) 白话：{item['trans']}")

        for span, doc in self.by_source.get(sid, ()):
            narrative(start)
            start = span["end"]
            did = doc["id"]
            if did in shown:
                continue
            shown.add(did)
            attrs = dict(id=did, title=doc["title"], author=doc["author"], kind=doc["kind"])
            if doc.get("recipient"):
                attrs["to"] = doc["recipient"]
            if doc.get("collection_id"):
                attrs["collection"] = doc["collection_id"]
            key = did
            if "section" in span:
                parts = [v for v in doc["spans"] if v["source"] == sid]
                if len(parts) == 1:
                    attrs.update(section=span["section"], heading=span["heading"])
                    key = f"{did}#{span['section']}"
                else:
                    attrs["sections"] = f"{parts[0]['section']}–{parts[-1]['section']}"
            elif len(doc["spans"]) > 1:
                attrs["boundary"] = "结束" if span is doc["spans"][-1] else "跨段续"
            attrs["status"] = self._state(key, seen)
            out.append("<doc " + " ".join(f'{k}="{escape(str(v))}"' for k, v in attrs.items()) + "/>")
        narrative(start)
        return "\n".join(out)

    def render(self, seen: "Seen", got: list[dict], log: dict) -> str:
        """叙事、文书和原块分别登记，导航标签不作为证据。"""
        search = log["tool"] == "search"
        target = None if search else log["args"].get("doc_id", log["args"].get("chunk_id"))
        if not search and target in self.excerpts:
            log["chunks"] = [c["id"] for c in got]
            doc = self.catalog[got[0]["doc_id"]]
            title = doc["collection"] if target == doc.get("collection_id") else doc["title"]
            if len(got) == 1 and "section" in got[0]:
                title += f" section={got[0]['section']} {got[0]['heading']}"
            kind = "组文" if target == doc.get("collection_id") else doc["kind"]
            header = f"【{title}，{doc['author']}，{kind}。背景仅供定位：{doc['context']}】"
            return header + "\n" + seen.add(got, deduplicate=False)
        full, previews, headers = [], [], {}
        for c in got:
            sources = c["sources"]
            docs = self.by_chunk.get(c["id"])
            direct = target in self.by_id or target == c["id"] or target in sources
            if not docs or direct or c["id"] in seen.num:
                full.append(c)
                if docs and not search:
                    for doc in docs:
                        headers[doc["id"]] = "【所读块涉及文书，背景仅供定位】" + _label(doc)
                continue
            log.setdefault("folded", []).append(c["id"])
            previews.append(c)
        log["chunks"] = [c["id"] for c in full]
        # 同次 read 可能读到文书开头、折叠后续块。先登记本次完整块，再计算预览的已读状态。
        body = seen.add(full, deduplicate=search, preview=search) if full else ""
        folded, shown = [], set()
        for c in previews:
            label = source_label(c)
            # 同源段多封信或多条谏议时，指出本块实际覆盖的候选，避免只列整组目录。
            hits = []
            for doc in self.by_chunk[c["id"]]:
                did = doc["id"]
                if doc.get("collection"):
                    hits.append(did)
                elif did in self.excerpts and len(doc["spans"]) > 1:
                    nums = [str(v["section"]) for v in self.excerpts[did]
                            if c["id"] in self.section_blocks[v["id"]]]
                    if len(nums) < len(self.excerpts[did]) and len({v["source"] for v in doc["spans"]}) == 1:
                        hits.append(f"{did} section=" + ",".join(nums))
            folded.append(label + (" 涉及 " + "、".join(hits) if hits else ""))
            for sid in c["sources"]:
                if sid not in shown:
                    if search and sid in seen.previewed_sources:
                        refs = "".join(f"[{seen.num[k]}]" for k in self.by_narrative_source.get(sid, ()))
                        folded.append(self._reference(sid, seen) + refs)
                    else:
                        folded.append(self._preview(sid, seen, log))
                        seen.previewed_sources.add(sid)
                    shown.add(sid)
        output = folded + list(headers.values())
        if body:
            output.append(body)
        return "\n".join(output) or "(没有结果)"
