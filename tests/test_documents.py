"""文书阅读视图。使用假检索器，不建索引，不调模型。"""
import hashlib
import json
from copy import deepcopy

from rag import agent
from rag.documents import DocumentView
from rag.quotes import check_cites, verify_quotes
from tests._run import Skip
from tests.test_library import CHUNKS


def _fixture():
    def chunk(i, text, trans):
        return dict(CHUNKS[0], id=f"01-0001.{i}", text=text, trans=trans, search=trans)

    chunks = [chunk(0, "先。甲", "以前。甲译"), chunk(1, "乙。后。", "乙译。后来。"),
              chunk(2, "又。", "接着。"), dict(CHUNKS[1], trans="旁段。")]
    orig, trans = "先。甲乙。后。又。", "以前。甲译乙译。后来。接着。"
    span = dict(source="01-0001", start=2, end=5, trans_start=3, trans_end=8,
                source_sha256=hashlib.sha256(orig.encode()).hexdigest(),
                trans_sha256=hashlib.sha256(trans.encode()).hexdigest())
    doc = dict(id="D-01-0001-01", title="例", kind="伪作", author="某甲", recipient="", context="假托某乙", spans=[span])
    lib = agent.Library(chunks, lambda q, k: [chunks[1], chunks[3]], {})
    return lib, [doc], {"01-0001": orig}, {"01-0001": trans}


def test_document_read_instructions():
    from types import SimpleNamespace

    lib, *data = _fixture()
    original = deepcopy(agent.TOOLS)
    for enabled, system in ((False, None), (True, None), (True, agent.system_short(agent.TOOLS)), (False, None)):
        lib.documents = DocumentView(lib, *data) if enabled else None
        requests = []

        def complete(messages, **kwargs):
            requests.append((messages[0]["content"], kwargs.get("tools")))
            msg = SimpleNamespace(content="答", tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])

        agent.run_agent("问题", lib, complete=complete, tools=agent.TOOLS, system=system, review=False)
        prompt, tools = requests[0]
        read = next(t["function"] for t in tools if t["function"]["name"] == "read")
        assert (agent.DOCUMENT_READ_RULE in prompt) == enabled
        assert (agent.DOCUMENT_READ_RULE in read["description"]) == enabled
        assert (agent.BLOCK_READ_RULE in prompt) != enabled
        assert ("section" in read["parameters"]["properties"]) == enabled
        if enabled:
            assert "读它前后各" not in read["description"]
        assert agent.TOOLS == original


def test_preview_and_read():
    lib, *data = _fixture()
    before = deepcopy(lib.chunks)
    normal = agent.Seen()
    assert "乙译" in agent.run_tool(lib, normal, "search", '{"query":"甲"}')[0]
    assert normal.chunks == [lib.chunks[1], lib.chunks[3]]
    lib.documents = DocumentView(lib, *data)
    seen = agent.Seen(compact=True)
    text, log = agent.run_tool(lib, seen, "search", '{"query":"甲"}')
    assert all(s in text for s in ("以前。", "后来。", '<doc id="D-01-0001-01"', 'kind="伪作"', 'status="未读"', "[1]", "旁段。"))
    assert "甲译" not in text and "乙译" not in text and "→" not in text
    assert log["chunks"] == ["01-0002"] and log["folded"] == ["01-0001.1"]
    assert "不可引用" not in text and "假托某乙" not in text
    assert [c["trans"] for c in seen.chunks[1:]] == ["以前。", "后来。接着。"]
    assert log["narratives"] == ["N-01-0001-0", "N-01-0001-5"]
    assert verify_quotes(["甲"], seen.chunks) == [("甲", None)]
    for key in log["narratives"]:
        agent.run_tool(lib, seen, "read", json.dumps(dict(chunk_id=key)))
    assert [c["text"] for c in seen.chunks[1:]] == ["先。", "后。又。"]
    assert all(hit is None for _, hit in verify_quotes(["先后", "甲乙", "假托某乙"], seen.chunks))
    text, log = agent.run_tool(lib, seen, "read", '{"chunk_id":"D-01-0001-01"}')
    assert all(s in text for s in ("伪作", "假托某乙", "甲译", "乙译", "[4]", "[5]"))
    assert log["chunks"] == ["01-0001.0", "01-0001.1"]
    assert verify_quotes(["甲"], seen.chunks) == [("甲", "01-0001.0")]
    assert "未读" not in agent.run_tool(lib, seen, "search", '{"query":"甲"}')[0]
    assert len(seen.chunks) == 5 and lib.chunks == before


def test_repeat_search_preview():
    lib, *data = _fixture()
    lib.documents = DocumentView(lib, *data)
    seen = agent.Seen()
    def search(state, query):
        return agent.run_tool(lib, state, "search", json.dumps({"query": query}))

    first, _ = search(seen, "甲")
    again, log = search(seen, "乙")
    assert "后来。" in first and "后来。" not in again and "假托某乙" not in again
    assert "预览见前文" in again and "D-01-0001-01 未读" in again
    assert log["folded"] == ["01-0001.1"] and log["chunks"] == ["01-0002"]
    assert "[2][3]" in again and len(seen.chunks) == 3
    assert seen.chunks[0] == lib.chunks[3] and verify_quotes(["乙"], seen.chunks) == [("乙", None)]
    assert search(agent.Seen(), "甲")[0] == first
    text, _ = agent.run_tool(lib, seen, "read", '{"chunk_id":"01-0001.0"}')
    assert "甲译" in text and "部分未读" in search(seen, "乙")[0]
    text, _ = agent.run_tool(lib, seen, "read", '{"chunk_id":"D-01-0001-01"}')
    assert "乙译" in text and "预览见前文" not in search(seen, "乙")[0]
    assert verify_quotes(["乙"], seen.chunks) == [("乙", "01-0001.1")]


def test_read_window():
    lib, *data = _fixture()
    lib.documents = DocumentView(lib, *data)
    seen = agent.Seen()
    text, log = agent.run_tool(lib, seen, "read", '{"chunk_id":"01-0001.2","before":1}')
    assert "接着。" in text and "乙译" not in text and log["chunks"] == ["01-0001.2"]
    text, _ = agent.run_tool(lib, seen, "read", '{"chunk_id":"01-0001.0","after":1}')
    assert "甲译" in text and "乙译" not in text and "部分未读" in text
    assert "部分未读" in agent.run_tool(lib, seen, "search", '{"query":"甲"}')[0]
    assert agent.run_tool(lib, seen, "read", '{"chunk_id":"D-missing"}')[1]["error"]


def test_bad_data():
    for bad in ("hash", "range", "overlap", "chunks"):
        lib, docs, orig, trans = _fixture()
        span = docs[0]["spans"][0]
        if bad == "hash":
            span["source_sha256"] = ""
        elif bad == "range":
            span["trans_end"] = 999
        elif bad == "overlap":
            docs.append(dict(docs[0], id="D-01-0001-02"))
        else:
            lib.chunks[0]["trans"] = "旧版本"
        try:
            DocumentView(lib, docs, orig, trans)
        except ValueError:
            continue
        raise AssertionError(bad)


def require_corpus(processed):
    assert (processed / "documents.jsonl").is_file(), "缺文书目录"
    if not (processed / "sanguozhi.jsonl").is_file():
        raise Skip("尚未下载固定版本原文，先运行 ingest.use_wikisource 和 ingest.trans_chunks")
    assert (processed / "chunks-trans.jsonl").is_file(), "请先运行 ingest.trans_chunks"


def test_catalog():
    from ingest.trans_chunks import PROCESSED
    from rag.retrieve import load_chunks

    require_corpus(PROCESSED)
    chunks = load_chunks("trans")
    lib = agent.Library(chunks, lambda q, k: [chunks[lib.pos[q]]], {})
    lib.documents = DocumentView.load(lib)
    for did, indices in lib.documents.by_id.items():
        seen = agent.Seen()
        for i in indices:
            text, log = agent.run_tool(lib, seen, "search", json.dumps(dict(query=chunks[i]["id"])))
            assert did in text and not log["chunks"], did
            assert all(c["translation_only"] and not c["text"] for c in seen.chunks)
        prior = len(seen.chunks)
        text, log = agent.run_tool(lib, seen, "read", json.dumps(dict(chunk_id=did)))
        exposed = seen.chunks[prior:]
        if did in lib.documents.excerpts:
            doc = lib.documents.catalog[did]
            assert len(exposed) == len(doc["spans"]) and not log.get("error"), did
            for c, part in zip(exposed, doc["spans"]):
                assert c["sources"] == [part["source"]] and c["doc_id"] == did
                assert len(c["text"]) == part["end"] - part["start"]
                assert len(c["trans"]) == part["trans_end"] - part["trans_start"]
                assert c["text"] in text and c["trans"] in text
            continue
        assert did in text and exposed == [chunks[i] for i in indices], did
        assert all(c["text"] in text and c["trans"] in text for c in exposed), did
    seen = agent.Seen()
    text, _ = agent.run_tool(lib, seen, "search", '{"query":"47-0018.2"}')
    assert "黄初二年" in text and "这一年，刘备" in text and "现在封你为吴王" not in text
    assert text.count("孙权派使者称藩") == 1 and "N-47-0018-0" in text
    assert "N-47-0018-0" in seen.num and "47-0018.2" not in seen.num
    text, _ = agent.run_tool(lib, seen, "search", '{"query":"38-0014.1"}')
    assert "D-38-0014-01" in text and "D-38-0014-02" in text
    assert "37-0005.3" not in lib.documents.by_chunk
    assert lib.documents.chunk_ids["D-35-0008-01"] == {"35-0008.0", "35-0008.1", "35-0010"}


def test_mixed_narrative_citations():
    from ingest.trans_chunks import PROCESSED
    from rag.retrieve import load_chunks
    require_corpus(PROCESSED)
    chunks = load_chunks("trans")
    lib = agent.Library(chunks, lambda q, k: [chunks[lib.pos[q]]], {})
    lib.documents = DocumentView.load(lib)
    seen = agent.Seen()
    key, doc = "N-33-0037-0", "D-33-0040-01"
    quote, hidden = "追諡故將軍關羽", "輿櫬在近，不復縷陳"
    text, log = agent.run_tool(lib, seen, "search", '{"query":"33-0036"}')
    n = seen.num[key]
    assert f"[{n}] ({key}) 白话：景耀三年秋九月" in text
    assert "不可引用" not in text and hidden not in text and f'<doc id="{doc}"' in text
    assert "33-0036" not in seen.num and key in log["narratives"]
    def status(q):
        return check_cites(f"「{q}」[{n}]", seen.chunks)[0]["status"]
    assert status(quote) == status(hidden) == "missing"
    text, log = agent.run_tool(lib, seen, "read", json.dumps(dict(chunk_id=key)))
    assert log["chunks"] == [key] and quote in text and hidden not in text
    assert seen.num[key] == n and status(quote) == "ok" and status(hidden) == "missing"
    assert lib.documents._state(doc, seen) == "未读"
    again, _ = agent.run_tool(lib, seen, "search", '{"query":"33-0036"}')
    assert f"[{n}]" in again and "景耀三年" not in again and status(quote) == "ok"
    text, _ = agent.run_tool(lib, seen, "read", json.dumps(dict(doc_id=doc)))
    assert hidden in text and status(hidden) == "wrong"
    assert check_cites(f"「{hidden}」[{seen.num['33-0036']}]", seen.chunks)[0]["status"] == "ok"


def test_collections_and_sections():
    from ingest.trans_chunks import PROCESSED
    from rag.retrieve import load_chunks
    require_corpus(PROCESSED)
    chunks = load_chunks("trans")
    lib = agent.Library(chunks, lambda q, k: [chunks[lib.pos[q]]], {})
    view = lib.documents = DocumentView.load(lib)
    def read(seen, **args):
        return agent.run_tool(lib, seen, "read", json.dumps(args))

    original = deepcopy(agent.TOOLS)
    schema = agent.document_tools(agent.TOOLS)
    assert original == agent.TOOLS and "doc_id" in str(schema)
    for group, n in [("D-60-0027-01", 7), ("D-62-0010-01", 3), ("D-19-0009-01", 3)]:
        seen = agent.Seen()
        items = lib.read(group)
        assert len(items) == n
        for i, item in enumerate(items, 1):
            did = f"{group}.{i}"
            assert item["id"] == did and lib.read(did) == [item]
            text, log = read(seen, doc_id=did)
            assert log["chunks"] == [did] and item["text"] in text
            assert all(c["text"] not in text for c in items if c != item)
            assert all(c["id"] not in seen.num for c in items[i:])
        assert read(seen, chunk_id=group)[1]["chunks"] == [c["id"] for c in items]
        assert len(seen.chunks) == n
    for did, numbers in [("D-45-0015-01", range(33)), ("D-61-0013-01", range(1, 21))]:
        seen = agent.Seen()
        for i in numbers:
            text, log = read(seen, doc_id=did, section=i)
            assert log["chunks"] == [f"{did}#{i}"] and f"section={i} " in text
            assert seen.chunks[-1]["section"] == i
            if i == numbers.start:
                assert view._state(did, seen) == "部分未读"
        assert view._state(did, seen) == "已读"
        assert len(seen.chunks) == len(numbers)
        assert read(seen, doc_id=did)[1]["chunks"] == [c["id"] for c in seen.chunks]
    seen = agent.Seen()
    text, log = read(seen, doc_id="D-45-0015-01", section=4)
    assert "關張赳赳" in text and "驃騎奮起" not in text
    assert verify_quotes(["關張赳赳", "驃騎奮起"], seen.chunks) == [
        ("關張赳赳", "D-45-0015-01#4"), ("驃騎奮起", None)]
    for args in (dict(section=0), dict(section=True), dict(section=-1), dict(section=21),
                 dict(section=2, after=1), dict(chunk_id="61-0013")):
        assert read(seen, doc_id="D-61-0013-01", **args)[1]["error"]
    assert len(seen.chunks) == 1


if __name__ == "__main__":
    from tests._run import run
    run(globals())
