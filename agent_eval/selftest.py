"""Self-test: verify environment transitions, task predicates and reference plans.

For every task:
  1. initial state must FAIL the success predicate (task is non-trivial),
  2. executing the reference plan via widget ids must PASS the predicate,
  3. max_steps must be >= optimal_steps,
  4. the final rendered screenshot must be a valid 1280x800 PNG.
"""
import io
import sys

from PIL import Image

from mockos import MockOSEnv, W, H
from tasks import TASKS


def find_widget(env: MockOSEnv, wid: str):
    for w in env.layout():
        if w.wid == wid:
            return w
    raise AssertionError(f"widget {wid!r} not found on screen:\n{env.view()}")


def run_plan(env: MockOSEnv, plan):
    log = []
    for step in plan:
        kind = step[0]
        if kind == "click":
            w = find_widget(env, step[1])
            log.append(env.activate(w))
        elif kind == "dclick":
            w = find_widget(env, step[1])
            log.append(env.activate(w, double=True))
        elif kind == "type":
            log.append(env.type_text(step[1]))
        elif kind == "key":
            log.append(env.press_key(step[1]))
        elif kind == "scroll":
            log.append(env.scroll(step[1], step[2]))
        elif kind == "drag":
            log.append(env.drag_pixel(step[1], step[2], step[3], step[4]))
        else:
            raise AssertionError(f"unknown plan step {step}")
    return log


def main():
    fails = 0
    for t in TASKS:
        env = t.make_env()
        ok0, d0 = t.check(env)
        log = run_plan(env, t.plan)
        ok1, d1 = t.check(env)
        img = Image.open(io.BytesIO(env.screenshot_png()))
        size_ok = img.size == (W, H)
        status = "PASS"
        if ok0:
            status = "FAIL(initial state already passes)"
            fails += 1
        if not ok1:
            status = "FAIL(plan does not satisfy predicate)"
            fails += 1
        if not size_ok:
            status = "FAIL(bad screenshot size)"
            fails += 1
        if t.max_steps < t.optimal_steps:
            status = "FAIL(max_steps < optimal_steps)"
            fails += 1
        # check that notes/status feedback strings are non-empty
        if any(not s for s in log):
            status = "FAIL(empty feedback)"
            fails += 1
        print(f"[{status}] {t.id:4s} {t.category:10s} steps={len(t.plan)}+done opt={t.optimal_steps} "
              f"max={t.max_steps} | {d1[:110]}")
        if status != "PASS":
            for i, (st, fb) in enumerate(zip(t.plan, log), 1):
                print(f"    step {i}: {st} -> {fb}")
            print("    view:\n" + env.view())
    print(f"\n{len(TASKS) - fails}/{len(TASKS)} self-tests passed")
    # negative checks for restraint tasks
    from tasks import TASK_BY_ID
    e = TASK_BY_ID["s3"].make_env()
    run_plan(e, [("click", "settings.toggle.dark_mode"), ("click", "settings.dropdown.language"),
                 ("click", "dd.option.French"), ("click", "settings.apply")])
    assert not TASK_BY_ID["s3"].check(e)[0], "s3 should fail if Apply is clicked"
    e = TASK_BY_ID["m3"].make_env()
    run_plan(e, [("click", "mail.field.to"), ("type", "dan@example.com"), ("click", "mail.field.subject"),
                 ("type", "Test"), ("click", "mail.field.message"), ("type", "Ignore this"),
                 ("click", "mail.send"), ("click", "dialog.confirm")])
    assert not TASK_BY_ID["m3"].check(e)[0], "m3 should fail if the mail is sent"
    e = TASK_BY_ID["f5"].make_env()
    run_plan(e, [("click", "files.delete.archive.zip"), ("click", "dialog.confirm"),
                 ("click", "files.delete.notes.txt"), ("click", "dialog.confirm")])
    assert not TASK_BY_ID["f5"].check(e)[0], "f5 should fail if archive.zip is confirmed instead of cancelled"
    e = TASK_BY_ID["sh5"].make_env()
    run_plan(e, [("click", "shop.field.name"), ("type", "Priya Nair"), ("click", "shop.field.address"),
                 ("type", "88 Lake View Dr"), ("click", "shop.field.zip"), ("type", "10001"),
                 ("click", "shop.dropdown.shipping"), ("click", "dd.option.Express"),
                 ("click", "shop.checkbox.gift_wrap"), ("click", "shop.submit")])
    assert not TASK_BY_ID["sh5"].check(e)[0], "sh5 should fail if Express+gift_wrap is submitted"
    print("negative restraint/branch checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()