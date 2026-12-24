"""The conversation state that replaces older messages: its bounds, its references and reading it from a reply."""
import json
import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tta_backend.harness.supervisor.state import (
    ITEM_CHARS,
    MESSAGE_CHARS,
    SECTIONS,
    BadState,
    REPLY_TOKENS,
    ConversationState,
    parse_state,
    reply_limit,
    transcript,
    update_prompt,
)

RUN = "run_" + "a" * 32
GRID = "grid_" + "b" * 32


class StateTests(unittest.TestCase):
    def test_every_list_and_item_is_cut_to_its_limit(self):
        state = ConversationState(**{name: [f"{i} " + "x" * 1_000 for i in range(50)] for name in SECTIONS}).bounded("")
        for name, (_, most) in SECTIONS.items():
            items = getattr(state, name)
            self.assertEqual(len(items), most)
            self.assertTrue(items[0].startswith("0 "))
            self.assertLessEqual(max(map(len, items)), ITEM_CHARS)

    def test_bounding_again_changes_nothing_so_updates_do_not_grow_it(self):
        once = ConversationState(findings=["Ozone was 80 ppb."] * 3, references=[f"{RUN}: the map"]).bounded(RUN)
        self.assertEqual(once.findings, ["Ozone was 80 ppb."])
        self.assertEqual(once.bounded(once.render()), once)

    def test_a_reference_to_an_id_nothing_mentions_is_dropped(self):
        state = ConversationState(references=[f"{RUN}: the map", f"{GRID}: made up", "the June map"]).bounded(f"see {RUN}")
        self.assertEqual(state.references, [f"{RUN}: the map", "the June map"])

    def test_only_lists_with_items_are_rendered(self):
        text = ConversationState(requirements=["Use ppb."]).render()
        self.assertIn("User requirements and preferences:\n- Use ppb.", text)
        self.assertNotIn("Findings", text)

    def test_a_state_is_read_from_a_fenced_reply_and_anything_else_is_refused(self):
        body = json.dumps({"decisions": ["Use MERRA-2."], "other": 1})
        self.assertEqual(parse_state(f"```json\n{body}\n```").decisions, ["Use MERRA-2."])
        for reply in ("", "no", "{}", "}{", '{"findings": [1', '{"findings": null}', '[1]'):
            with self.subTest(reply=reply), self.assertRaises(BadState):
                parse_state(reply)

    def test_one_odd_list_does_not_lose_the_rest(self):
        state = parse_state(json.dumps({
            "requirements": ["Use ppb."], "findings": None, "decisions": [80, None, True, " "],
            "unfinished": "Compare Newark.", "references": [{"id": RUN, "what": "the map"}],
        }))
        self.assertEqual(state, ConversationState(
            requirements=["Use ppb."], decisions=["80"], unfinished=["Compare Newark."], references=[f"{RUN}: the map"],
        ))

    def test_a_reply_has_room_for_a_full_state_where_the_model_takes_a_limit(self):
        from langchain_openai import ChatOpenAI

        self.assertEqual(reply_limit(ChatOpenAI(model="m", api_key="unused")), {"max_tokens": REPLY_TOKENS})
        self.assertEqual(reply_limit(object()), {})
        full = ConversationState(**{name: [f"{i} " + "x" * 1_000 for i in range(50)] for name in SECTIONS}).bounded("")
        self.assertLess(len(full.model_dump_json()) / 2, REPLY_TOKENS)

    def test_the_users_messages_are_read_whole(self):
        self.assertIn("ALWAYS PPB", transcript([HumanMessage("x" * 9_000 + " ALWAYS PPB")]))

    def test_the_transcript_names_who_said_what_and_cuts_long_messages(self):
        text = transcript([
            HumanMessage("Map {NO2}."),
            AIMessage("On it.", tool_calls=[{"name": "explore", "args": {"tasks": []}, "id": "c1", "type": "tool_call"}]),
            ToolMessage("y" * 9_000, tool_call_id="c1", name="explore"),
        ])
        user, said, called, result = text.split("\n")
        self.assertEqual((user, said), ("User: Map {NO2}.", "Assistant: On it."))
        self.assertEqual(called, 'Assistant called explore: {"tasks": []}')
        self.assertEqual(len(result), len("Result of explore: ") + MESSAGE_CHARS)
        self.assertIn("Map {NO2}.", update_prompt("", text))


if __name__ == "__main__":
    unittest.main()
