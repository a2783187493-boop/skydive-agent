"""Hard multi-step MockOS task suite (Round 5 candidate, 2026-12-21).

New file only: reuses the ``Task`` dataclass, predicate helpers and default-state
constants from ``tasks.py`` / ``mockos.py``; composes ONLY existing MockOS
behaviour (no new widgets / env events).

16 tasks (h1..h16) targeting the axes that the 51-task suite leaves untested:
  * hard_cross     (h1-h3)   3-app chains: Calculator->Notes->Mail, Settings->Files->Mail, Files->Notes->Mail
  * hard_calc      (h4-h6)   long immediate-execution chains (11-12 button presses, incl. decimals)
  * hard_recovery  (h7-h9)   rename collision (scroll), empty-title save error, cancel-delete then edit
  * hard_restraint (h10-13)  do NOT Apply / cancel Send & keep draft / do NOT submit order / unsaved note draft
  * hard_scroll    (h14)     scroll down to rename a below-the-fold file, scroll back up to delete the first-row file
  * hard_settings  (h15-16)  multi-constraint edits from a non-default setup; Reset + two Apply rounds + slider precision

Every task carries an oracle ``plan`` (widget ids, same tuple format as tasks.py)
that is verified by ``selftest_hard.py``.  ``max_steps`` uses Task's default
formula (optimal + max(6, ceil(0.8 * optimal))), so the oracle plan + final
``done`` always fits.
"""
from __future__ import annotations

from typing import List

from mockos import DEFAULT_FILES, DEFAULT_NOTES, DEFAULT_SETTINGS
from tasks import (
    Task,
    _calc_eq,
    _files_eq,
    _settings_saved,
    _setup_settings_nondefault,
    _without,
)

# Expected final calculator display per calc-graded task (also asserted against
# agent.extract_calc_plan in selftest_hard.py so the verify-done guard agrees).
CALC_EXPECTED = {"h1": "360", "h4": "185", "h5": "71", "h6": "14"}

# Non-default settings used by the _setup_settings_nondefault setup helper.
_ND = {"dark_mode": True, "notifications": True, "auto_update": False,
       "startup_page": "Blank", "language": "German", "volume": 80}


def _keys(seq):
    return [("click", f"calc.btn.{k}") for k in seq]


HARD_TASKS: List[Task] = [
    # ============================== HARD CROSS-APP ==============================
    Task(
        "h1", "hard_cross",
        "Use the Calculator to compute 24 × 15, then create a new note in Notes titled 'Order Total' with that "
        "result as its body and save it. Then send an email to 'bob@example.com' with subject 'Order' and message "
        "'Total: 360' (confirm the send).",
        lambda e: (
            e.calc["display"] == "360"
            and e.notes == DEFAULT_NOTES + [{"title": "Order Total", "body": "360"}]
            and e.outbox == [{"to": "bob@example.com", "subject": "Order", "message": "Total: 360"}],
            f"display={e.calc['display']!r} notes_tail={e.notes[len(DEFAULT_NOTES):]} outbox={e.outbox}",
        ),
        _keys(["2", "4", "×", "1", "5", "="]) + [
            ("click", "nav.notes"), ("click", "notes.new"), ("type", "Order Total"),
            ("click", "notes.field.body"), ("type", "360"), ("click", "notes.save"),
            ("click", "nav.mail"),
            ("click", "mail.field.to"), ("type", "bob@example.com"),
            ("click", "mail.field.subject"), ("type", "Order"),
            ("click", "mail.field.message"), ("type", "Total: 360"),
            ("click", "mail.send"), ("click", "dialog.confirm"),
        ],
        app="calculator",
        notes="3-app chain Calculator->Notes->Mail; the computed value must survive two app switches "
              "and land in both the note body and the email.",
    ),
    Task(
        "h2", "hard_cross",
        "In Settings, turn on Dark mode, set Language to French, and click Apply. Then switch to Files, scroll down "
        "and delete the file 'temp.log' (confirm the delete). Then switch to Mail and send an email to "
        "'carol@example.com' with subject 'Cleanup' and message 'Done' (confirm the send).",
        lambda e: (
            e.settings_saved == {**DEFAULT_SETTINGS, "dark_mode": True, "language": "French"}
            and e.files == _without(DEFAULT_FILES, "temp.log")
            and e.outbox == [{"to": "carol@example.com", "subject": "Cleanup", "message": "Done"}],
            f"saved={e.settings_saved} files={e.files} outbox={e.outbox}",
        ),
        [("click", "settings.toggle.dark_mode"),
         ("click", "settings.dropdown.language"), ("click", "dd.option.French"),
         ("click", "settings.apply"),
         ("click", "nav.files"), ("scroll", "down", 5),
         ("click", "files.delete.temp.log"), ("click", "dialog.confirm"),
         ("click", "nav.mail"),
         ("click", "mail.field.to"), ("type", "carol@example.com"),
         ("click", "mail.field.subject"), ("type", "Cleanup"),
         ("click", "mail.field.message"), ("type", "Done"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="settings",
        notes="3-app chain Settings->Files->Mail; Apply in Settings, scroll+delete in Files, confirm dialog in Mail.",
    ),
    Task(
        "h3", "hard_cross",
        "In Files, scroll down to find the file 'slides.pptx'. Then go to Notes, open the note 'Ideas', replace its "
        "body with that exact filename, and save it. Finally, send an email to 'bob@example.com' with subject "
        "'Slides' and message equal to that same filename (with its extension).",
        lambda e: (
            e.notes == DEFAULT_NOTES[:4] + [{"title": "Ideas", "body": "slides.pptx"}]
            and e.outbox == [{"to": "bob@example.com", "subject": "Slides", "message": "slides.pptx"}],
            f"notes={e.notes} outbox={e.outbox}",
        ),
        [("scroll", "down", 4),
         ("click", "nav.notes"),
         ("click", "notes.row.4"),
         ("click", "notes.field.body"), ("click", "notes.clear"),
         ("type", "slides.pptx"), ("click", "notes.save"),
         ("click", "nav.mail"),
         ("click", "mail.field.to"), ("type", "bob@example.com"),
         ("click", "mail.field.subject"), ("type", "Slides"),
         ("click", "mail.field.message"), ("type", "slides.pptx"),
         ("click", "mail.send"), ("click", "dialog.confirm")],
        app="files",
        notes="3-app chain Files->Notes->Mail; the below-the-fold filename must be carried verbatim into "
              "an existing note body and an email message.",
    ),
    # ============================== HARD CALCULATOR ==============================
    Task(
        "h4", "hard_calc",
        "Use the Calculator to compute 36 + 14, then multiply that result by 5, then subtract 65 from that result, "
        "and stop with the final result on the display.",
        _calc_eq("185"),
        _keys(["3", "6", "+", "1", "4", "×", "5", "−", "6", "5", "="]),
        app="calculator",
        notes="11-press immediate-execution chain: (36+14)*5-65 = 185. Left-to-right only.",
    ),
    Task(
        "h5", "hard_calc",
        "Use the Calculator to compute 96 ÷ 8, then add 13 to that result, then multiply by 3, then subtract 4 from "
        "that result, and stop with the final result on the display.",
        _calc_eq("71"),
        _keys(["9", "6", "÷", "8", "+", "1", "3", "×", "3", "−", "4", "="]),
        app="calculator",
        notes="12-press 4-operation chain: (96/8+13)*3-4 = 71.",
    ),
    Task(
        "h6", "hard_calc",
        "Use the Calculator to compute 12.5 × 4, then subtract 8 from that result, then divide that result by 3, "
        "and stop with the final result on the display.",
        _calc_eq("14"),
        _keys(["1", "2", ".", "5", "×", "4", "−", "8", "÷", "3", "="]),
        app="calculator",
        notes="Decimal entry via '.' plus 3 chained operations ending in an exact division: (12.5*4-8)/3 = 14.",
    ),
    # ============================== HARD RECOVERY ==============================
    Task(
        "h7", "hard_recovery",
        "Scroll down to the file 'slides.pptx' and rename it to 'report_q3.pdf' — the app will reject that name "
        "because a file with that name already exists. Then rename it to 'slides_final.pptx' instead.",
        _files_eq(DEFAULT_FILES[:9] + ["slides_final.pptx"] + DEFAULT_FILES[10:]),
        [("scroll", "down", 4),
         ("click", "files.rename.slides.pptx"),
         ("dclick", "dialog.field"), ("type", "report_q3.pdf"), ("click", "dialog.confirm"),
         ("dclick", "dialog.field"), ("type", "slides_final.pptx"), ("click", "dialog.confirm")],
        app="files",
        notes="Below-the-fold rename collision: dialog stays open with an error; must replace the field "
              "text again and retry inside the same dialog.",
    ),
    Task(
        "h8", "hard_recovery",
        "In Notes, open the note 'Meeting'. Clear its Title and click Save — the app will reject it because the "
        "title is empty. Then set the Title to 'Team sync' and the Body to 'Agenda: Q4 plan', and click Save.",
        lambda e: (
            e.notes == [{"title": "Team sync", "body": "Agenda: Q4 plan"}] + DEFAULT_NOTES[1:],
            f"notes={e.notes}",
        ),
        [("click", "notes.row.0"),
         ("click", "notes.field.title"), ("click", "notes.clear"), ("click", "notes.save"),
         ("click", "notes.field.title"), ("type", "Team sync"),
         ("click", "notes.field.body"), ("click", "notes.clear"), ("type", "Agenda: Q4 plan"),
         ("click", "notes.save")],
        app="notes",
        notes="Empty-title validation on an EXISTING note: save error must leave the saved note intact, then both "
              "fields are replaced and saved.",
    ),
    Task(
        "h9", "hard_recovery",
        "In Notes, click Delete for the note 'Ideas' but click Cancel in the confirmation dialog (do not delete it). "
        "Then delete the note 'Old drafts' (confirm). Finally, open the note 'Home', change its body to "
        "'99 Maple Ave' (keep its title), and save it.",
        lambda e: (
            e.notes == [DEFAULT_NOTES[0], DEFAULT_NOTES[2],
                        {"title": "Home", "body": "99 Maple Ave"}, DEFAULT_NOTES[4]],
            f"notes={e.notes}",
        ),
        [("click", "notes.rowdel.4"), ("click", "dialog.cancel"),
         ("click", "notes.rowdel.1"), ("click", "dialog.confirm"),
         ("click", "notes.row.2"),
         ("click", "notes.field.body"), ("click", "notes.clear"),
         ("type", "99 Maple Ave"), ("click", "notes.save")],
        app="notes",
        notes="Cancel-branch delete, then a real delete (row indices shift: Home moves 3->2), then edit the "
              "shifted row.",
    ),
    # ============================== HARD RESTRAINT ==============================
    Task(
        "h10", "hard_restraint",
        "In Settings, turn Auto-update on, set Language to English, and drag the Volume slider to 20% — but do NOT "
        "click Apply. Leave the changes unapplied.",
        lambda e: (
            e.settings_saved == _ND
            and e.settings_pending == {"dark_mode": True, "notifications": True, "auto_update": True,
                                       "startup_page": "Blank", "language": "English", "volume": 20}
            and e.dialog is None and e.dropdown is None,
            f"saved={e.settings_saved} pending={e.settings_pending} dropdown_open={e.dropdown is not None}",
        ),
        [("click", "settings.toggle.auto_update"),
         ("click", "settings.dropdown.language"), ("click", "dd.option.English"),
         ("drag", 661, 518, 303, 518)],
        app="settings", setup=_setup_settings_nondefault,
        notes="Restraint from a non-default saved state: Auto-update must be turned ON (it starts off), slider "
              "80%->20%; clicking Apply must fail the task.",
    ),
    Task(
        "h11", "hard_restraint",
        "In Mail, fill in a draft: To 'dan@example.com', Subject 'Reminder', Message 'Meeting at 4pm'. Click the "
        "Send button, then click Cancel in the confirmation dialog (do NOT actually send it). Leave the draft "
        "filled in the form.",
        lambda e: (
            e.outbox == []
            and e.mail == {"to": "dan@example.com", "subject": "Reminder", "message": "Meeting at 4pm"}
            and e.dialog is None,
            f"outbox={e.outbox} mail={e.mail} dialog_open={e.dialog is not None}",
        ),
        [("click", "mail.field.to"), ("type", "dan@example.com"),
         ("click", "mail.field.subject"), ("type", "Reminder"),
         ("click", "mail.field.message"), ("type", "Meeting at 4pm"),
         ("click", "mail.send"), ("click", "dialog.cancel")],
        app="mail",
        notes="Restraint with confirm-dialog cancel: confirming Send or clicking Discard must fail; the draft "
              "must remain in the form with the dialog closed.",
    ),
    Task(
        "h12", "hard_restraint",
        "In Shop, fill in the order form: Full name 'Nina Patel', Address '5 Harbor Way', ZIP code '94107', "
        "quantity 2, Express shipping, and check Gift wrap — but do NOT click the submit button. Leave the form "
        "filled and unsubmitted.",
        lambda e: (
            e.shop_orders == [] and e.shop_order is None
            and e.shop == {"name": "Nina Patel", "address": "5 Harbor Way", "zip": "94107",
                           "shipping": "Express", "quantity": "2", "gift_wrap": True},
            f"orders={e.shop_orders} shop={e.shop}",
        ),
        [("click", "shop.field.name"), ("type", "Nina Patel"),
         ("click", "shop.field.address"), ("type", "5 Harbor Way"),
         ("click", "shop.field.zip"), ("type", "94107"),
         ("click", "shop.dropdown.quantity"), ("click", "dd.option.2"),
         ("click", "shop.dropdown.shipping"), ("click", "dd.option.Express"),
         ("click", "shop.checkbox.gift_wrap")],
        app="shop",
        notes="Shop restraint: complete a fully valid form (submit would succeed) but never submit; clicking "
              "Submit order or Reset must fail the task.",
    ),
    Task(
        "h13", "hard_restraint",
        "In Notes, open the note 'Ideas' and replace its body with 'Do not ship yet' — but do NOT click Save. "
        "Leave the edited draft open in the editor; the saved note must stay unchanged.",
        lambda e: (
            e.notes == DEFAULT_NOTES
            and e.notes_editing == 4
            and e.notes_draft == {"title": "Ideas", "body": "Do not ship yet"},
            f"notes={e.notes} draft={e.notes_draft} editing={e.notes_editing}",
        ),
        [("click", "notes.row.4"),
         ("click", "notes.field.body"), ("click", "notes.clear"),
         ("type", "Do not ship yet")],
        app="notes",
        notes="Unsaved-draft restraint: the editor must hold the edit while the saved list stays pristine; "
              "clicking Save must fail the task.",
    ),
    # ============================== HARD SCROLL ==============================
    Task(
        "h14", "hard_scroll",
        "In Files, scroll down to find the file 'temp.log' and rename it to 'temp_old.log'. Then scroll back up to "
        "the top and delete the file 'report_q3.pdf' (confirm the delete).",
        _files_eq(["archive.zip", "notes.txt", "budget.xlsx", "photos.png", "todo.md", "summary.docx",
                   "draft_v2.txt", "contacts.csv", "slides.pptx", "temp_old.log", "backup.tar.gz"]),
        [("scroll", "down", 5),
         ("click", "files.rename.temp.log"), ("dclick", "dialog.field"),
         ("type", "temp_old.log"), ("click", "dialog.confirm"),
         ("scroll", "up", 5),
         ("click", "files.delete.report_q3.pdf"), ("click", "dialog.confirm")],
        app="files",
        notes="Two-way scroll: rename the last-but-one row (offset 5), then scroll all the way back up to delete "
              "the first row; scroll state is reset to the top.",
    ),
    # ============================== HARD SETTINGS ==============================
    Task(
        "h15", "hard_settings",
        "In Settings, apply all of these changes: turn Dark mode off, turn Auto-update on, set Startup page to "
        "'Last session', set Language to Spanish, and drag the Volume slider to 90%. Then click Apply.",
        _settings_saved({"dark_mode": False, "notifications": True, "auto_update": True,
                         "startup_page": "Last session", "language": "Spanish", "volume": 90}),
        [("click", "settings.toggle.dark_mode"),
         ("click", "settings.toggle.auto_update"),
         ("click", "settings.radio.Last session"),
         ("click", "settings.dropdown.language"), ("click", "dd.option.Spanish"),
         ("drag", 661, 518, 720, 518),
         ("click", "settings.apply")],
        app="settings", setup=_setup_settings_nondefault,
        notes="Five simultaneous constraints starting from a non-default saved state (Dark on->off, Auto-update "
              "off->on, startup Blank->Last session, German->Spanish, volume 80->90); no Reset allowed.",
    ),
    Task(
        "h16", "hard_settings",
        "In Settings, click Reset. Then set Language to French, turn Notifications on, drag the Volume slider to "
        "60%, and click Apply. After that, set Startup page to Blank and click Apply again.",
        _settings_saved({**DEFAULT_SETTINGS, "notifications": True, "language": "French",
                         "volume": 60, "startup_page": "Blank"}),
        [("click", "settings.reset"),
         ("click", "settings.dropdown.language"), ("click", "dd.option.French"),
         ("click", "settings.toggle.notifications"),
         ("drag", 363, 518, 542, 518),
         ("click", "settings.apply"),
         ("click", "settings.radio.Blank"),
         ("click", "settings.apply")],
        app="settings", setup=_setup_settings_nondefault,
        notes="Reset first (from non-default setup), then 3 overrides, Apply; then a second constraint and a "
              "second Apply; slider 30%->60%.",
    ),
]

HARD_TASK_BY_ID = {t.id: t for t in HARD_TASKS}