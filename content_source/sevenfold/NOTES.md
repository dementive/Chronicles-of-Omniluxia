# Sevenfold Crown succession and membership audit

## Implemented rules

- Ruler death opens a 90-day campaign. The leading eligible rival may finance embassies; the heir may finance a counter-campaign. AI and player candidates use the same events. Abdication or usurpation runs an election without hereditary retention.
- Reform IV retains an eligible, independent heir only when fewer than four living Electors oppose their realm at the final tally. A vote for another candidate or an abstention counts as opposition. Four opponents force the ordinary tally; they do not automatically award the Crown to the rival.
- Opinion at or below -100 excludes a candidate, including previously saved player votes and manual votes in the picker. Self-candidacy has no self-opinion check.
- Territory adds three points per territory, capped at 15. Emperors above 30 territories lose 30 points; above 60 they lose another 30. Small Electors' self-candidacy penalty falls from -50 to -10. Territory tie-breaking is capped too, so even a 5,000-territory realm cannot outweigh one extra vote.
- Candidate campaigns cost 35 Political Influence; a funded campaign also costs 245 gold up front. Electors may accept 35 gold, an eligible marriage between ruling houses (+5 Legitimacy), or a political promise (+10 Political Influence), or refuse. Unused funds cover embassies. A pledge adds 70 score for this succession; another pledge replaces it. AI still compares all candidates; an accepting player casts their vote directly and may subsequently change it. Hatred always vetoes support.
- Prince appointments have priority. When no independent, landed Prince exists, independent Free Cities become eligible, including newly admitted small realms. Larger admissions enter as Princes. Player appointments and AI promotions share this pool. Free City promotion switches to the monarchical Elector government and performs government cleanup.
- Each vacant seat costs one Authority annually. Seven occupied seats retain their existing +1 bonus. The actual tick uses the same net script value as the UI and clamps only once.

Campaigns use the heir character as a token so old offers and timers cannot affect a later succession. Votes refresh before the tally; campaign state is removed afterward. Candidate deaths, annexation, religious eligibility, stale appointment options and emergency elections are revalidated.

Existing localization entries were retained verbatim. New entries supply the new events and replacement tooltips. The disposable `omni_lux_debug.1` event and its dedicated localization file were removed.

## Membership collapse: evidence from the local autosave

The read-only audit of `autosave.rome`, dated **1036.1.1**, reproduces the reported six-member Crown exactly:

| Tag | Territories | Current rank |
| --- | ---: | --- |
| PW2 (starting Dochwisten) | 30 | Emperor |
| PW5 | 14 | Elector |
| CW2 | 6 | Elector |
| CW8 | 6 | Elector |
| FW6 | 4 | Elector |
| CW6 | 2 | Elector |

All **31 other starting members own zero territories** (37 starting realms including the Emperor). None is a surviving independent Prince or Free City hidden by a GUI filter. One landless starting Prince, PW9, has a despotic monarchy government; this does not explain the disappearance of the other 30 realms, which still retain Sevenfold governments in the save.

Current owners of former capitals show consolidation both inside and outside the Crown. PW2 holds the former capitals of CW4, FW3, KW2, KW3 and PWE. PW5 holds those of CW3, CW5, FW4, FW5 and FW8. CW2 holds PW1's former capital. Outsiders, particularly A24 and A1Q, hold many of the others. These are present-day owners, **not a reconstructed annexation history**: capitals may have changed hands more than once.

A later read of the live autosave at **1041.1.1** still found six members and 31 landless starting realms. PW5 had grown to 44 territories and CW8 to eight; this follow-up does not change the collapse diagnosis.

At the time of that audit, the code permitted internal conquest and the defense hook only responded to external attacks; the unlawful-annexation hook exempts the Emperor. Even a successful unlawful-territory demand currently collects compensation rather than releasing an annexed member, and winning an Imperial Ban removes a modifier rather than resurrecting a realm. Therefore these mechanisms do not preserve the number of members. The vacancy fallback cannot produce seven distinct Electors in a Crown containing only six countries; this save needs admissions or territorial releases.

No blanket ban on internal wars or automatic resurrection was added. Those would be additional balance mechanics beyond vacancy filling. Exact annexation dates, wars, and the effectiveness of the external defense call require an observed run or historical war logs.

## Other corrections

- AI vote selection writes its result directly to the current Elector; it cannot inherit another Elector's saved candidate when no acceptable candidate exists.
- Emergency vacancy filling works after a player Emperor is destroyed; a nonexistent player court cannot block automatic promotions needed to find a new Emperor.
- Imperial war resolution requires the marked loser to report a loss and the Emperor to report a victory, after their war has ended. This prevents a lone unrelated loss callback from admitting a realm. A realm carrying both the unlawful-territory and secession modifiers can now have the ban lifted and be restored in the same resolution.
- Admission choices revalidate the target before changing its government. Crown CB availability revalidates eligibility and checks that an AI marker belongs to the current Emperor.
- The existing scripted war-marking system is still country-based. Its monthly player-war detection does not inspect the exact war-goal identifier; very short player wars and simultaneous wars should be checked in-engine. A same-day unrelated victory and loss can still be ambiguous without a war-specific result scope. No unsupported war-goal trigger was invented.

## Validation and remaining in-game checks

Run `python content_source/sevenfold/validate.py`. Twenty tests now cover the original election/vacancy regressions and the subsequent stewardship additions. They parse Sevenfold scripts and event localization and interpret the relevant values, triggers and diplomacy effects. This is a limited regression evaluator, not the game engine.

Reproduce the read-only census with:

```powershell
python content_source/sevenfold/audit_save.py "C:/Users/Joshua/Documents/Paradox Interactive/Imperator/save games/autosave.rome"
```

No in-engine validation was performed during this edit. Before release, check:

1. Death with Reform IV and three opposing Electors, then four; verify retention versus a counted election after 90 days. Also test without Reform IV and after a living ruler is replaced.
2. The -99/-100 opinion boundary in AI voting, a saved player vote and the picker. Confirm large Emperors do not dominate from territory points alone.
3. AI and player rival/heir financing, all four Elector responses, eligible marriages, insufficient funds, and ruler death during a campaign. Confirm old events cannot charge or change support in a later campaign.
4. Vacancies with Princes, only Free Cities, a fresh small admission, no independent candidates, and zero Electors. Verify player appointments, government cleanup and -1 Authority per empty seat.
5. AI/player Crown victories and rejection, Restoration, Ban, a realm carrying both modifiers, white peace, defeat, very short wars and simultaneous wars. Check engine logs for scope errors and callback ordering.
6. A new observe run logging member losses and defense responses, to measure whether further anti-consolidation mechanics are wanted.

## EU4 references checked during this work

- [Xorme AI](https://steamcommunity.com/sharedfiles/filedetails/?id=2451296932) is an established general AI mod. Its Workshop page links the Babel Community repositories; the [1.6.6 source](https://github.com/Babel-Community/Xorme-AI-1.6.6) was inspected directly.
- Its [diplomacy effects](https://github.com/Babel-Community/Xorme-AI-1.6.6/blob/main/xorme_ai/common/scripted_effects/xorme_ai_scripted_effects.txt) deliberately form Emperorâ€“Elector alliances subject to eligibility and diplomatic capacity. Its [alliance trigger](https://github.com/Babel-Community/Xorme-AI-1.6.6/blob/main/xorme_ai/common/scripted_triggers/xorme_scripted_triggers.txt) checks attitudes, opinion and rival/alliance status. The transferable idea is active cultivation of a support bloc between successions. Omniluxia's existing alliance score and new campaigns provide a foundation; no EU4 script was copied.
- The same trigger file separates ordinary targeting from HRE-specific targeting, protecting Free Cities in that particular targeting rule and respecting the internal-peace reform. This supports using explicit role-specific target filters. It does not establish that all Xorme wars obey that helper.
- Xorme also includes an [OPM consolidation event](https://github.com/Babel-Community/Xorme-AI-1.6.6/blob/main/xorme_ai/events/xorme_ai_opm_killer.txt) that worsens relations around major powers. That is evidence that its general AI goals can differ from preserving a fragmented Crown; it should not be transplanted wholesale.
- [Holy Roman Empire Expanded](https://steamcommunity.com/sharedfiles/filedetails/?id=1352521684) describes rival claimants, imperial agendas, privileges and Diet voting. Those are useful design references for post-election obligations and political drama. Only the author's feature description was verified; its implementation was not inspected.

The subsequent stewardship patch implements active Electoral diplomacy, limited guarantees and funded safeguards, broader defense calls, five-year reign agendas, and peaceful admission invitations. See [STEWARDSHIP.md](STEWARDSHIP.md) for behavior, performance constraints and validation. It does not add further reforms, automatic territorial releases or a complete Diet voting system.
