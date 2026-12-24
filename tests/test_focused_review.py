"""只使用脚本和模拟材料，覆盖网页入口。"""
import json
from unittest.mock import patch

from app import chat
from rag import agent, skills
from rag.focused_review import PROMPT, repair
from tests.test_agent import CHUNKS, LIB, Script, resp, tc

DRAFT = "他在八年到浚仪，随后进军官渡。七年春正月的行军记录见[1]。"
EDIT = dict(old="八年", new="七年", evidence=[[1, "七年春正月"]])


def test_local_web():
    script = Script(resp(calls=[tc("a", "search", query="浚儀"), tc("b", "search", query="官渡")]),
                    resp(DRAFT), resp(json.dumps([EDIT])))
    with patch.object(agent, "REVIEW", True), patch.object(chat, "trace"), patch.object(skills, "trace"):
        answer = chat.make_respond(LIB, complete_factory=lambda: script, compact=True, local_review=True)
        final = list(answer("何时到浚仪？", []))[-1]
    assert any(m["content"] == DRAFT.replace("八年", "七年") for m in final), final
    assert len(script.seen) == 3 and PROMPT in script.seen[-1]["messages"][-1]["content"]


def test_reject_invalid_or_unverified():
    for bad in [dict(EDIT, evidence=[[0, "七年春正月"]]), dict(EDIT, evidence=[[1, "八年春正月"]]),
                dict(EDIT, evidence=[]), dict(EDIT, new="七年[2]"), dict(EDIT, old=DRAFT),
                dict(EDIT, old="年"), dict(EDIT, old="不存在"), dict(EDIT, new="七年\n改写")]:
        assert repair(DRAFT, json.dumps([bad]), CHUNKS[1:])[0] == DRAFT
    for raw in ["[]", "全文改写", "[", "null", json.dumps([EDIT, EDIT])]:
        assert repair(DRAFT, raw, CHUNKS[1:])[0] == DRAFT


def test_single_json_block_only():
    block = "```json\n" + json.dumps([EDIT]) + "\n```"
    assert repair(DRAFT, block, CHUNKS[1:]) == (DRAFT.replace("八年", "七年"), "applied")
    for raw in [block[:-1], block + block, "说明" + block, block + "额外输出"]:
        assert repair(DRAFT, raw, CHUNKS[1:]) == (DRAFT, "invalid")


def test_overlapping_edits_are_atomic():
    conflict = dict(EDIT, old="八年到", new="七年到")
    assert repair(DRAFT, json.dumps([EDIT, conflict]), CHUNKS[1:]) == (DRAFT, "overlap")


def test_truncated_review_preserves_draft():
    clipped = resp(json.dumps([EDIT]))
    clipped.choices[0].finish_reason = "length"
    script = Script(resp(calls=[tc("a", "search", query="浚儀"), tc("b", "search", query="官渡")]),
                    resp(DRAFT), clipped)
    result = agent.run_agent("何时到浚仪？", LIB, complete=script, review=True, local_review=True)
    assert result["reply"] == DRAFT and result["rounds"][-1]["args"]["status"] == "incomplete"


if __name__ == "__main__":
    from tests._run import run
    run(globals())
