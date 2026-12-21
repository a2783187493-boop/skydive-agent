"""Unit tests for the 2026-12-21 calc_verify guard fix (agent.calc_seq_verdict).

Root cause found from MockOS-Hard rounds 1-2 (187/192 = 97.4%; ALL 5 failures were h5/h6
`max_steps_exceeded` where the planner cleared a correct intermediate/final display):
  1. feedback regex `Display: (\\S+)` captured the trailing period ("71."), so equality with
     expected ("71") was always False -> "display does NOT match!" even on the right answer;
  2. pressing '=' mid-chain (e.g. 96÷8=12 inside 96÷8+13×3−4) compared an intermediate
     display against the FINAL expected value -> told the planner to click C and restart.

Run: .venv/bin/python test_calc_guard_fix.py
"""
import re
import sys

import agent as ag

FB_RE = re.compile(r"Pressed (.+?)\. Display: (\S+)")


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))
    return cond


def main():
    h5 = ag.extract_calc_plan(
        "Use the Calculator to compute 96 ÷ 8, then add 13 to that result, then multiply by 3, "
        "then subtract 4 from that result, and stop with the final result on the display.")
    h6 = ag.extract_calc_plan(
        "Use the Calculator to compute 12.5 × 4, then subtract 8 from that result, then divide "
        "that result by 3, and stop with the final result on the display.")
    h4 = ag.extract_calc_plan(
        "Use the Calculator to compute 36 + 14, then multiply that result by 5, then subtract 65 "
        "from that result, and stop with the final result on the display.")
    ok = True

    # regex: trailing period must be stripped before comparing
    m = FB_RE.search("Pressed =. Display: 71.")
    ok &= check("regex strips trailing period", m and m.group(2).rstrip(".") == "71", repr(m.group(2) if m else None))
    m = FB_RE.search("Pressed 9. Display: 9.")
    ok &= check("regex digit ok", m and m.group(1) == "9" and m.group(2).rstrip(".") == "9")
    m = FB_RE.search("Pressed ÷. Display: 12.")
    ok &= check("regex op ok", m and m.group(1) == "÷" and m.group(2).rstrip(".") == "12")

    # h5 = 96÷8+13×3−4 = 71
    ok &= check("h5 plan expected 71", h5["expected"] == "71", str(h5))
    s, rem = ag.calc_seq_verdict(h5, ["9", "6", "÷", "8"], "12.")
    ok &= check("h5 mid 12 -> intermediate", s == "intermediate" and rem == ["+", "1", "3", "×", "3", "−", "4"], f"{s} {rem}")
    s, rem = ag.calc_seq_verdict(h5, ["9", "6", "÷", "8", "=", "+", "1", "3"], "25.")
    ok &= check("h5 mid after '=' 25 -> intermediate", s == "intermediate" and rem == ["×", "3", "−", "4"], f"{s} {rem}")
    s, rem = ag.calc_seq_verdict(h5, ["9", "6", "÷", "8", "=", "+", "1", "3", "=", "×", "3", "="], "75.")
    ok &= check("h5 mid 75 -> intermediate (remaining − 4)", s == "intermediate" and rem == ["−", "4"], f"{s} {rem}")
    s, rem = ag.calc_seq_verdict(h5, ["9", "6", "÷", "8", "=", "+", "1", "3", "×", "3", "−", "4", "="], "71.")
    ok &= check("h5 final 71. -> match", s == "match", s)
    s, rem = ag.calc_seq_verdict(h5, h5["buttons"], "71")
    ok &= check("h5 final no-period -> match", s == "match", s)
    s, rem = ag.calc_seq_verdict(h5, h5["buttons"], "75.")
    ok &= check("h5 full seq wrong display -> mismatch", s == "mismatch", s)
    s, rem = ag.calc_seq_verdict(h5, ["9", "6", "÷", "3", "="], "32.")
    ok &= check("h5 deviated seq -> mismatch", s == "mismatch", s)

    # h6 = 12.5×4−8÷3 = 14
    ok &= check("h6 plan expected 14", h6["expected"] == "14", str(h6))
    s, rem = ag.calc_seq_verdict(h6, ["1", "2", ".", "5", "×", "4"], "50.")
    ok &= check("h6 mid 50 -> intermediate", s == "intermediate" and rem == ["−", "8", "÷", "3"], f"{s} {rem}")
    s, rem = ag.calc_seq_verdict(h6, ["1", "2", ".", "5", "×", "4", "=", "−", "8", "÷", "3"], "14.")
    ok &= check("h6 final 14 -> intermediate? no: prefix complete", s == "match", f"{s} {rem}")
    s, rem = ag.calc_seq_verdict(h6, h6["buttons"], "14.")
    ok &= check("h6 full -> match", s == "match", s)

    # h4 = 36+14×5−65 = 185
    s, rem = ag.calc_seq_verdict(h4, ["3", "6", "+", "1", "4", "="], "50.")
    ok &= check("h4 mid 50 -> intermediate", s == "intermediate" and rem == ["×", "5", "−", "6", "5"], f"{s} {rem}")

    # error / unknown
    s, rem = ag.calc_seq_verdict(h5, h5["buttons"], "Error.")
    ok &= check("Error -> mismatch", s == "mismatch", s)
    s, rem = ag.calc_seq_verdict(None, ["1"], "1.")
    ok &= check("no plan -> unknown", s == "unknown", s)

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())