"""Check the study event chain against the academy catalogue without running Imperator."""

import re
import unittest

from build import ROOT, SPECIALIST_SPELLS, block, block_at, options, read_courses


def script(path):
    return (ROOT / path).read_text(encoding="utf-8-sig")


def definition(text, name):
    # Indented calls with arguments can precede the top-level definition.
    match = re.search(rf"(?m)^{re.escape(name)}\s*=\s*\{{", text)
    return block_at(text, match.end() - 1)


EVENTS = script("events/magic_studying_events.txt")
DRIVER = script("common/scripted_effects/choo_effects.txt")
PROGRESSION = script("common/scripted_effects/OMNI_magic_progression.txt")


class AcademyStudy(unittest.TestCase):
    def test_lesson_choices(self):
        for number in range(1, 27):
            event = block(EVENTS, f"me_magic_studying.{number}")
            self.assertIn("omni_academy_lesson_active = yes", block(event, "trigger"))
            self.assertIn("check_mage_effect = yes", block(event, "immediate"))
            self.assertNotIn("add_trait = mage_trait", event)
            self.assertNotIn("magic_studying_graduation_effect", event)
            for choice in options(event):
                with self.subTest(option=choice.splitlines()[1].strip()):
                    if "omni_academy_study_ended" in choice:
                        continue
                    if "omni_finish_magic_study_course" in choice:
                        self.assertNotIn("omni_academy_session", choice)
                        continue
                    self.assertEqual(choice.count("omni_academy_session"), 1)
                    credit = "yes" if "me_magic_studying_good_tooltip" in choice else "no"
                    if credit == "no":
                        self.assertIn("me_magic_studying_bad_tooltip", choice)
                    self.assertIn(f"ADVANCE = {credit}", choice)

    def test_credit_and_timer(self):
        session = block(DRIVER, "omni_academy_session")
        self.assertEqual(session.count("omni_add_study_progress"), 1)
        self.assertLess(session.index("omni_refresh_study_timer"), session.index("always = $ADVANCE$"))
        self.assertLess(session.index("always = $ADVANCE$"), session.index("omni_add_study_progress"))
        self.assertIn("has_variable = omni_study_graduation_ready", session)
        self.assertNotIn("omni_check_magic_prestige", block(PROGRESSION, "omni_resolve_magic_study_state"))
        rank = block(PROGRESSION, "omni_check_study_rank_up")
        for threshold in ("RANK_THRESHOLD", "SPECIAL_COURSE_THRESHOLD"):
            self.assertIn(f"var:magic_study_progress >= {threshold}", rank)
        close = definition(PROGRESSION, "omni_close_academy_course")
        self.assertIn("add_trait = mage_trait", definition(PROGRESSION, "omni_academy_qualify_mage"))
        self.assertIn("remove_variable = omni_study_graduation_ready", close)
        self.assertIn("name = magic_study_progress value = 0", close)

    def test_immediate_graduations(self):
        schools, _ = read_courses()
        dispatch = block(DRIVER, "magic_studying_graduation_effect")
        self.assertNotIn("days =", dispatch)
        self.assertEqual(dispatch.count("trigger_event"), sum(len(s.courses) for s in schools))
        for school in schools:
            stages = ("special",) if school.special else ("beginner", "intermediate", "mastery")
            for tier, stage in enumerate(stages, 2):
                with self.subTest(school=school.key, stage=stage):
                    gate = f"omni_academy_can_graduate = {{ SCHOOL = {school.key} STAGE = omni_academy_{stage} }}"
                    routes = re.findall(re.escape(gate) + r"\s*\}\s*trigger_event = \{ id = (me_magic_studying\.\d+)", dispatch)
                    self.assertEqual(len(routes), 1)
                    award, resume, ended = options(block(EVENTS, routes[0]))
                    self.assertIn(gate, block(award, "trigger"))
                    self.assertIn("ADVANCE = no", resume)
                    self.assertNotIn("grant_spell_points", ended)
                    self.assertEqual("omni_academy_qualify_mage" in award, tier == 2)
                    finish = "mastery" if tier == 4 else "study"
                    self.assertIn(f"omni_finish_magic_{finish}_course", award)
                    if school.special:
                        for spell in SPECIALIST_SPELLS[school.key]:
                            self.assertIn(f"SPELL = {spell} ", award)
                    else:
                        self.assertIn(f"set_variable = {school.key}_t{tier}_unlocked_var", award)
                        self.assertIn(f"FAMILY = {school.family.lower()} AMOUNT = {2 if tier == 4 else 1}", award)


if __name__ == "__main__":
    unittest.main()
