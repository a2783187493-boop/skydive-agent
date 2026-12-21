#!/usr/bin/env python3
"""Unit tests for the OSWorld planner fix (run with the osworld_eval venv).

Covers:
  * action parsing from content / fenced JSON / reasoning_content-only / last-JSON fallback
  * _chat_planner falling back from {"enable_thinking": False} to no extra field on HTTP errors
  * AX tree parsing, linearisation and click(target) resolution
  * note_result() result injection into the next turn's history
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SCRATCH, "agent_eval"))
sys.path.insert(0, HERE)

import skydive_agent as SA  # noqa: E402


S = "https://accessibility.ubuntu.example.org/ns/state"
C = "https://accessibility.ubuntu.example.org/ns/component"
TREE = f'''<desktop-frame name="desktop">
  <frame name="Trash">
    <push-button name="Restore" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" st:visible="true" st:enabled="true" cp:screencoord="(100, 200)" cp:size="80, 30">Restore</push-button>
    <push-button name="Empty Trash" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" st:visible="true" st:enabled="true" cp:screencoord="(200, 200)" cp:size="100, 30"/>
    <label name="poster_party_night" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" st:visible="true" cp:screencoord="(50, 100)" cp:size="150, 20">poster_party_night.webp</label>
  </frame>
</desktop-frame>'''


class StubLLM:
    """Returns a scripted list of responses; records extra_payload per call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, **kw):
        self.calls.append({"messages": messages, **kw})
        if not self.responses:
            return {"content": None, "reasoning": None, "error": "stub exhausted", "finish_reason": None}
        return self.responses.pop(0)


def make_agent(llm=None, observation="ax"):
    ag = SA.SkydiveOSWorldAgent(observation=observation, use_grounder=False, max_tokens=1500)
    if llm is not None:
        ag.llm = llm
    return ag


class TestParseReply(unittest.TestCase):
    def test_content_plain(self):
        act, err = SA._parse_reply('{"action":"click","x":10,"y":20}', "")
        self.assertEqual(act, {"action": "click", "x": 10.0, "y": 20.0})
        self.assertIsNone(err)

    def test_content_fenced(self):
        act, err = SA._parse_reply('```json\n{"action":"done","summary":"ok"}\n```', "")
        self.assertEqual(act["action"], "done")

    def test_reasoning_only(self):
        act, err = SA._parse_reply("", 'thinking... final {"action":"key","keys":"ctrl+a"}')
        self.assertEqual(act["action"], "key")
        self.assertEqual(act["keys"], "ctrl+a")

    def test_empty_both(self):
        act, err = SA._parse_reply("", "")
        self.assertIsNone(act)
        self.assertIn("no JSON", err)

    def test_prose_only(self):
        act, err = SA._parse_reply("I will click the button now.", "")
        self.assertIsNone(act)


class TestChatFallback(unittest.TestCase):
    def test_enable_thinking_rejected_then_plain(self):
        # First call (with enable_thinking) -> HTTP 400 error; second (no extra) -> valid content.
        llm = StubLLM([
            {"content": None, "reasoning": None, "error": "HTTP 400: unknown field", "finish_reason": None},
            {"content": '{"action":"wait"}', "reasoning": None, "error": None, "finish_reason": "stop"},
        ])
        ag = make_agent(llm)
        resp = ag._chat_planner([{"role": "user", "content": "hi"}], 1500)
        self.assertIsNone(resp["error"])
        self.assertEqual(resp["content"], '{"action":"wait"}')
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(llm.calls[0]["extra_payload"], {"enable_thinking": False})
        self.assertIsNone(llm.calls[1]["extra_payload"])
        # The working variant is cached: next call goes straight to no-extra.
        self.assertEqual(ag._extra_variants, [None])
        llm.responses = [{"content": '{"action":"wait"}', "reasoning": None, "error": None, "finish_reason": "stop"}]
        ag._chat_planner([{"role": "user", "content": "again"}], 1500)
        self.assertEqual(len(llm.calls), 3)
        self.assertIsNone(llm.calls[2]["extra_payload"])

    def test_enable_thinking_accepted(self):
        llm = StubLLM([{"content": '{"action":"wait"}', "reasoning": None, "error": None, "finish_reason": "stop"}])
        ag = make_agent(llm)
        ag._chat_planner([{"role": "user", "content": "hi"}], 1500)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0]["extra_payload"], {"enable_thinking": False})
        self.assertEqual(ag._extra_variants[0], {"enable_thinking": False})


class TestAX(unittest.TestCase):
    def test_parse_and_render(self):
        nodes = SA.parse_a11y_tree(TREE)
        self.assertEqual(len(nodes), 3)
        txt = SA.render_a11y_tree(nodes)
        self.assertIn('push-button "Restore" @(140,215) size 80x30', txt)
        self.assertIn("poster_party_night.webp", txt)

    def test_resolver(self):
        r = SA.AXResolver(SA.parse_a11y_tree(TREE))
        hit = r.resolve("Restore")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["x"], hit["y"]), (140, 215))
        self.assertIsNone(r.resolve("nonexistent control"))
        acts, note = SA.to_pyautogui({"action": "click", "target": "Restore"}, resolver=r)
        self.assertEqual(acts, ["pyautogui.click(140, 215)"])
        self.assertIn("ax-resolved", note)

    def test_unresolved_target_waits(self):
        r = SA.AXResolver(SA.parse_a11y_tree(TREE))
        acts, note = SA.to_pyautogui({"action": "click", "target": "nonexistent control"}, resolver=r)
        self.assertEqual(acts, ["WAIT"])
        self.assertIn("could not resolve", note)


class TestPredictHistory(unittest.TestCase):
    def test_note_result_injected_and_reasoning_parsed(self):
        llm = StubLLM([
            {"content": "", "reasoning": 'I should finish: {"action":"done","summary":"all done"}',
             "error": None, "finish_reason": "stop"},
        ])
        ag = make_agent(llm)
        ag.reset()
        obs = {"screenshot": b"", "accessibility_tree": TREE}
        content, actions = ag.predict("recover the poster", obs)
        self.assertEqual(actions, ["DONE"])
        self.assertEqual(ag.history[-1]["action"]["action"], "done")
        ag.note_result(reward=0.0, done=True, info={"x": 1})
        ag.step_idx = 1  # simulate next turn
        ag._pending_result = ag._pending_result or ""
        # next predict should attach the pending result to the previous history line
        llm.responses = [{"content": '{"action":"wait"}', "reasoning": None, "error": None, "finish_reason": "stop"}]
        ag.predict("recover the poster", obs)
        self.assertIn("result: reward=0.0", ag._render_history())

    def test_ax_prompt_contains_tree_and_no_image(self):
        llm = StubLLM([{"content": '{"action":"click","target":"Restore"}', "reasoning": None,
                        "error": None, "finish_reason": "stop"}])
        ag = make_agent(llm)
        ag.reset()
        ag.predict("restore the poster", {"screenshot": b"", "accessibility_tree": TREE})
        msgs = llm.calls[0]["messages"]
        self.assertEqual(lp := len(msgs), 2)
        self.assertIsInstance(msgs[1]["content"], str)
        self.assertIn("Restore", msgs[1]["content"])


def _cell_xml(cells, extra=""):
    """cells: list of (name, cx, cy, w, h) -> AT-SPI XML like OSWorld's Ubuntu tree."""
    parts = []
    for name, cx, cy, w, h in cells:
        x0, y0 = cx - w // 2, cy - h // 2
        parts.append(
            f'<table-cell name="{name}" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" '
            f'st:visible="true" st:enabled="true" cp:screencoord="({x0}, {y0})" cp:size="({w}, {h})"/>')
    return (f'<desktop-frame name="desktop"><frame name="Sheet1" xmlns:st="{S}" xmlns:cp="{C}" '
            f'st:showing="true" st:visible="true" cp:screencoord="(0, 0)" cp:size="(1920, 1080)">'
            + "".join(parts) + extra + "</frame></desktop-frame>")


class TestSpreadsheetGridSnap(unittest.TestCase):
    """2026-12-21 357ef137 evidence: AT-SPI reported E3 at (475,336) = row 2's band; a raw click
    at (475,361) selected E3.  The grid fit must snap E3 back to row 3's centre (475,360)."""

    COLS = {"A": 151, "B": 232, "C": 313, "D": 394, "E": 475, "F": 556}
    ROWS = {1: 316, 2: 338, 3: 360, 4: 382, 5: 404, 6: 426, 7: 448}

    def _sheet(self, anomaly=None, extra=""):
        cells = []
        for r, y in self.ROWS.items():
            for c, x in self.COLS.items():
                name = f"{c}{r}"
                if anomaly and name in anomaly:
                    cells.append((name, x, anomaly[name], 80, 22))
                else:
                    cells.append((name, x, y, 80, 22))
        return _cell_xml(cells, extra=extra)

    def test_single_cell_anomaly_like_357ef137(self):
        # E3 reported at 336 (row 2 band), E2 at 339 (its real value)
        xml = self._sheet(anomaly={"E3": 336, "E2": 339})
        nodes = SA.parse_a11y_tree(xml)
        byname = {n["name"]: n for n in nodes if n["role"] == "table-cell"}
        self.assertEqual((byname["E3"]["cx"], byname["E3"]["cy"]), (475, 360))
        self.assertTrue(byname["E3"].get("snapped"))
        self.assertEqual((byname["E2"]["cx"], byname["E2"]["cy"]), (475, 339))
        self.assertFalse(byname["E2"].get("snapped"))
        # resolver + action translation both get the corrected coordinate
        r = SA.AXResolver(nodes)
        hit = r.resolve("E3")
        self.assertEqual((hit["x"], hit["y"]), (475, 360))
        acts, note = SA.to_pyautogui({"action": "click", "target": "E3"}, resolver=r)
        self.assertEqual(acts, ["pyautogui.click(475, 360)"])
        self.assertIn("grid-snapped", note)
        # the rendered AX tree shown to the planner also carries the corrected centre
        self.assertIn('"E3" @(475,360)', SA.render_a11y_tree(nodes))

    def test_whole_row_shifted_to_previous_row(self):
        # all of row 3 mis-reported at row 2's band
        anomaly = {f"{c}3": 338 for c in self.COLS}
        nodes = SA.parse_a11y_tree(self._sheet(anomaly=anomaly))
        byname = {n["name"]: n for n in nodes if n["role"] == "table-cell"}
        self.assertEqual(byname["E3"]["cy"], 360)
        self.assertEqual(byname["A3"]["cy"], 360)
        self.assertEqual(byname["E2"]["cy"], 338)  # unchanged
        self.assertEqual(byname["D3"]["cy"], 360)

    def test_normal_sheet_is_not_modified(self):
        nodes = SA.parse_a11y_tree(self._sheet())
        byname = {n["name"]: n for n in nodes if n["role"] == "table-cell"}
        self.assertFalse(any(n.get("snapped") for n in nodes))
        self.assertEqual((byname["D2"]["cx"], byname["D2"]["cy"]), (394, 338))
        self.assertEqual((byname["F7"]["cx"], byname["F7"]["cy"]), (556, 448))

    def test_two_row_sheet_falls_back_to_row_median(self):
        # only 2 rows -> no line fit; 5 cells in row 3, one outlier
        cells = [("A2", 151, 338, 80, 22), ("B2", 232, 338, 80, 22), ("C2", 313, 338, 80, 22),
                 ("D2", 394, 338, 80, 22), ("E2", 475, 338, 80, 22),
                 ("A3", 151, 360, 80, 22), ("B3", 232, 360, 80, 22), ("D3", 394, 360, 80, 22),
                 ("E3", 475, 336, 80, 22), ("F3", 556, 360, 80, 22)]
        nodes = SA.parse_a11y_tree(_cell_xml(cells))
        byname = {n["name"]: n for n in nodes if n["role"] == "table-cell"}
        self.assertEqual(byname["E3"]["cy"], 360)
        self.assertTrue(byname["E3"].get("snapped"))

    def test_non_address_cells_untouched(self):
        cells = [("Revenue", 151, 338, 80, 22), ("Revenue", 232, 338, 80, 22),
                 ("Total", 313, 338, 80, 22), ("Total", 394, 338, 80, 22),
                 ("Q1", 151, 360, 80, 22), ("Q2", 232, 360, 80, 22)]
        nodes = SA.parse_a11y_tree(_cell_xml(cells))
        self.assertFalse(any(n.get("snapped") for n in nodes))

    def test_clipped_degenerate_box_not_snapped(self):
        # same anomaly but with a degenerate height -> conservative guard leaves it alone
        cells = []
        for r, y in self.ROWS.items():
            for c, x in self.COLS.items():
                name = f"{c}{r}"
                if name == "E3":
                    cells.append((name, x, 336, 80, 3))
                else:
                    cells.append((name, x, y, 80, 22))
        nodes = SA.parse_a11y_tree(_cell_xml(cells))
        e3 = [n for n in nodes if n["name"] == "E3"][0]
        self.assertEqual(e3["cy"], 336)
        self.assertFalse(e3.get("snapped"))

    def test_non_cell_nodes_untouched(self):
        extra = (f'<push-button name="OK" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" '
                 f'st:visible="true" cp:screencoord="(900, 500)" cp:size="(80, 30)"/>')
        nodes = SA.parse_a11y_tree(self._sheet(extra=extra))
        ok = [n for n in nodes if n["name"] == "OK"][0]
        self.assertEqual((ok["cx"], ok["cy"]), (940, 515))
        self.assertFalse(ok.get("snapped"))


class TestResolverRenderedTargets(unittest.TestCase):
    """Targets the planner copies from the rendered AX lines (2026-12-21 vtglm54/fix2 failures)."""

    def _tree(self):
        def node(role, name, x, y, w=80, h=24):
            return (f'<{role} name="{name}" xmlns:st="{S}" xmlns:cp="{C}" st:showing="true" '
                    f'st:visible="true" st:enabled="true" cp:screencoord="({x}, {y})" cp:size="({w}, {h})"/>')
        return (f'<desktop-frame name="desktop"><frame name="Calc" xmlns:st="{S}" xmlns:cp="{C}" '
                f'st:showing="true" st:visible="true" cp:screencoord="(0, 0)" cp:size="(1920, 1080)">'
                + node("menu", "Sheet", 400, 64)
                + node("menu", "Format", 480, 64)
                + node("page-tab", "Sheet", 300, 1040)
                + node("page-tab", "Sheet1", 340, 1040)
                + node("icon", "Picture 2", 643, 541, 60, 40)
                + node("push-button", "Save", 900, 64, 50, 30)
                + node("table-cell", "Desktop", 200, 300)
                + "</frame></desktop-frame>")

    def test_rendered_coordinate_copy(self):
        r = SA.AXResolver(SA.parse_a11y_tree(self._tree()))
        # exact string observed in the 5d901039 Impress trajectory
        hit = r.resolve('image "Picture 2" @(673,561)')
        self.assertIsNotNone(hit)
        self.assertEqual((hit["x"], hit["y"]), (673, 561))
        acts, note = SA.to_pyautogui({"action": "click", "target": 'image "Picture 2" @(673,561)'}, resolver=r)
        self.assertEqual(acts, ["pyautogui.click(673, 561)"])

    def test_role_prefixed_quoted_name(self):
        r = SA.AXResolver(SA.parse_a11y_tree(self._tree()))
        hit = r.resolve('table-cell "Desktop"')
        self.assertIsNotNone(hit)
        self.assertEqual((hit["x"], hit["y"]), (240, 312))
        # same name on a menu and a page-tab: the quoted role disambiguates
        hit_m = r.resolve('menu "Sheet"')
        self.assertEqual((hit_m["x"], hit_m["y"]), (440, 76))
        hit_t = r.resolve('page-tab "Sheet"')
        self.assertEqual((hit_t["x"], hit_t["y"]), (340, 1052))

    def test_menu_word_target(self):
        r = SA.AXResolver(SA.parse_a11y_tree(self._tree()))
        hit = r.resolve("Sheet menu")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["x"], hit["y"]), (440, 76))
        hit2 = r.resolve("Format menu")
        self.assertEqual((hit2["x"], hit2["y"]), (520, 76))


if __name__ == "__main__":
    unittest.main(verbosity=2)