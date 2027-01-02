# Active imperial stewardship

This extends the election patch with AI diplomacy, protection of small members, and original adaptations of documented HRE Expanded mechanics. Existing localization files remain unchanged; all new text is in `omni_sevenfold_stewardship_l_english.yml`.

## Diplomacy and protection

Only an independent **AI Emperor at peace** runs the diplomatic pass. It runs at initialization and then through the yearly pulse, guarded by a 365-day cooldown. Each pass may:

1. Guarantee **one** independent Prince or Free City with at most five territories, within diplomatic range and smaller than the Emperor. Priority favors small Free Cities and estates bordering larger outsiders. The policy stops at three currently vulnerable estates guaranteed by this Emperor and respects native relation capacity. If the treasury has 30 gold, the Emperor transfers it to the estate and grants five years of +15% fort defense / -10% fort maintenance.
2. Send **one** embassy to an independent, peaceful Elector within range, costing 25 gold. Both courts gain a +25 opinion modifier that decays by five annually. The modifier is removed before reapplication, so it cannot stack; the recipient also has a five-year embassy cooldown. Neither court may already hate the other at -100 or worse.
3. Seek **one** Electoral alliance. Both courts need a free native relation slot and at least +25 mutual opinion. The policy stops at two current Electoral allies. AI–AI alliances are formed directly; a player Elector receives an offer and may decline. Acceptance revalidates capacity, membership and the current Emperor. The pending offer's cooldown does not disable its own acceptance option.
4. While living membership is below 25, offer **one** eligible neighboring realm peaceful admission, at most once every five years per Emperor and recipient. The existing admission and vacancy effects apply on acceptance; refusal does not automatically declare a war. Existing Crown war behavior remains available.

Guarantees are considered before Electoral alliances, reserving the first available relation for the smaller estates. Existing alliances and guarantees are not forcibly cleared to make space. Native AI may later change its treaties; the script respects that behavior and does not guarantee survival.

The Emperor gains a one-sided +150 opinion pledge toward funded/guaranteed estates, decaying by ten annually, to discourage conquering the realms it promised to protect. This does **not** grant those realms a matching +150 opinion of the Emperor or buy their votes. Other negative opinions can still outweigh the pledge. Guarantees, alliances, intervention and defensive funding are the concrete protection mechanisms.

## Defensive intervention

The existing monthly defense hook was repaired and broadened:

- All independent Crown members retain protection against external attackers. Independent Princes and Free Cities with at most five territories may also request intervention against internal attackers.
- The member need only be on the defending side, not the war leader. This covers wars led by defensive partners.
- Civil wars, a subject Emperor, a nonmember/subject defender, a defender fighting the Emperor elsewhere, and wars already containing the Emperor are excluded.
- A country reference on the **war itself** records which Emperor was asked for two years. This prevents multiple allied defenders from generating duplicate calls. A different imperial country can answer; a new ruler of the same country does not reset the marker. The marker is checked before scanning war participants.
- The old defender-wide cooldown and Emperor-wide six-month event lock were removed. One unrelated defensive war cannot block another member's appeal.
- Accepting explicitly ends alliances with attackers before joining the defenders. Healthy AI strongly favors intervention, particularly for small estates, while severe manpower exhaustion or a treasury below -100 prevents scripted acceptance. Players retain the choice.
- External defense retains +8 Authority; internal intervention grants +3. Declining a valid call costs the existing -10. Stale events can be dismissed without rewards, penalties or an attempted join.

The engine's ability to join a particular war and the interaction with native guarantee calls still require in-game testing. No script can establish the outcome of a battle or ensure that every estate survives.

## Reign agendas and funded charters

Each Emperor, AI or player, may choose one agenda per imperial reign:

- **Preserve the estates:** fund five-year safeguards for all currently independent Princes and Free Cities of five territories or fewer. Pay 100 gold and 15 Political Influence, and accept -10% imperial tax income for five years. At judgment, no Crown member may have been annexed or seceded, and membership must be at least its starting count. Annexation/secession records are event-driven, so replacement admissions cannot erase a recorded loss.
- **Renew the Crown:** have more living members at judgment than when the pledge was made. Losses must be replaced as well as adding a realm.
- **Seven seats and concord:** have seven living Electors and no internal imperial war at judgment.

There is one scheduled judgment **five years after selection**, with a ruler identity token. Success grants +8 Authority, +5 Legitimacy, +15 member opinion and five years of +1 Diplomatic Reputation. Failure at judgment costs 5 Authority, 5 Legitimacy and 20 member opinion. Death, deposition or annexation during an unfinished agenda costs 3 Authority and clears it. The next Emperor can choose again. Centralization retires the agenda without an unfinished-pledge penalty.

Only the preservation agenda funds the broad privilege. Its tax cost and defensive benefits expire after five years even if a reign ends sooner. Another agenda is not offered repeatedly after success or failure during the same uninterrupted reign. The Crown title's tooltip shows the current agenda and the stewardship rules; the Authority tooltip includes the new gains/losses. Existing saves acquire the feature through the next yearly imperial pulse; a fresh start initializes it immediately.

## Performance design and evidence

- No new daily, weekly or monthly diplomacy/agenda pulse. Annual work has a cheap Emperor gate; the diplomatic effect also rejects player Emperors, subjects, wartime Emperors and an active cooldown before any country selection.
- At most four `ordered_country` selections per annual diplomatic pass, each `max = 1`. There are no new `while` loops. Country counting and candidate selection are linear scans, not country-by-country world scans inside another world iterator. Neighbor tests inspect only each candidate's neighbors.
- Defense reuses the existing monthly hook, with cheap member/war gates, a single current-war selection and per-war deduplication. It does not add another monthly world iterator.
- Agenda selection/expiry and member losses use scheduled events and annexation/secession hooks. The only broad charter grant happens when that funded privilege is selected. Agenda status text is evaluated when the UI tooltip is viewed.
- Regression tests interpret the actual diplomacy tree against a mocked 2,003-country world, enforce a bounded number of candidate visits and verify that a repeated call during the cooldown makes no additional scans or expenditures. Non-Emperors and player Emperors do no diplomatic world scans. This is structural evidence, **not a native-engine benchmark**.

There is nonzero extra work at the annual pass and during eligible defense calls. No promise of zero performance cost is made. Measure frame time / simulation speed in comparable observe runs before claiming a specific impact.

## References and adaptation boundary

[Xorme AI's public diplomacy effects](https://github.com/Babel-Community/Xorme-AI-1.6.6/blob/main/xorme_ai/common/scripted_effects/xorme_ai_scripted_effects.txt) form Emperor–Elector alliances; its [diplomatic triggers](https://github.com/Babel-Community/Xorme-AI-1.6.6/blob/main/xorme_ai/common/scripted_triggers/xorme_scripted_triggers.txt) check attitude, opinion and treaty eligibility. Those were inspected in the preceding patch. This implementation uses Imperator's `add_alliance`, `add_guarantee`, `num_active_relations`, `max_diplomatic_relations`, `is_guaranteed_by`, and `in_diplomatic_range`, verified against the local engine documentation and existing mod scripts.

[HRE Expanded's author description](https://steamcommunity.com/sharedfiles/filedetails/?id=1352521684) documents reign agendas, estate privileges and diplomatic admission invitations. Its [changelog](https://steamcommunity.com/sharedfiles/filedetails/changelog/1352521684) also records a fix for repeated military-office call-to-arms events, reinforcing the importance of deduplication. No public source repository or installed copy of HRE Expanded was found, so its implementation was **not** inspected. These mechanics are original adaptations of the documented ideas, rather than copied code. Anti-kings, coronations, Archoffices and a complete Diet voting system were not added in this patch.

## Validation checklist

Run `python content_source/sevenfold/validate.py` (20 regressions). Before release, verify in-game:

1. A fresh start and an existing save: one diplomacy pass, native relation counts, two Electoral allies / three protected estates, exhausted relation capacity, poor treasuries, player acceptance/refusal, and no treaty spam.
2. Small internal/external defensive wars, a defensive partner as leader, several members in one war, two separate simultaneous wars, Emperor allied to an attacker, native guarantee calls, civil wars, and an event left open until after peace.
3. Every agenda's success/failure, a member annexed then replaced, secession, ruler death, deposition, Religious League replacement, return to the Crown, centralization, and old timer events after a later reign.
4. Healthy versus exhausted AI defense choices and whether paid safeguards meaningfully slow member loss in an observe run.
5. Equivalent long observe runs before/after, especially monthly and yearly pulse times. Static tests do not establish engine frame-time or war-join behavior.
