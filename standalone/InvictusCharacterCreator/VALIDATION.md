# Validation and implementation inventory

Status: prepared and installed for user testing; not uploaded to Steam.

## Standalone extraction

- Located `tools/build_char_creator_gui.py` as the generator for the existing creator, plus its hand-authored lifecycle, events, decisions, triggers, loyalty modifiers, GUI host, and generated portrait/name/trait files.
- Isolated authoring code under this package. Runtime scripts have their own `ivcc` namespace and no Omniluxia mod dependency.
- Replaced fantasy race selection with 390 culture/nationality choices, individually scoped name pools, and culture-based natural portrait creation. Religion is selected independently from 39 available faiths.
- Retained 27 compatible traits and filtered all accessory templates against installed vanilla/Invictus genes.
- Removed fantasy races and racial traits, equipment and its budgets, spells and school unlocks, supernatural choices, fantasy bloodlines, fantasy archetypes, Omniluxia achievements, custom realm exclusions, and Omniluxia game-rule requirements from runtime scripts.
- Added historical background presets. Retained stat editing, trait caps and opposites, capped flaw refunds, household options, three family placements, ruler/co-ruler/courtier roles, old-ruler treatment, names, nicknames, appearance, standing bonuses, and optional state-religion conversion.
- Uses Decisions for entry. Initial creation ends at 451 AUC and is consumed on finalization. Further courtier creation costs 50 treasury gold and checks treasury again at finalization.
- Reused existing name localization keys, avoiding redundant name translations and confirmed engine key collisions.
- Prepared a separate launcher entry, dependency descriptor, original Workshop thumbnail, Workshop description, installation script, and test checklist. The installer excludes authoring tools and their source snapshots.

## Improvements applied to both versions

- Gold headings, green benefits, and red costs in household tooltips, including the family placement and child-count buttons.
- Four background presets: veteran soldier, administrator, diplomat, priest. Backgrounds replace stats and personality choices while preserving other selections.
- A generated spouse joins the chosen family. Children record both parents when a spouse is selected; single-parent creation remains available.
- Corrected boolean baldness variables and draft-scope guards.
- Replaced invalid `.Var(...).IsSet` GUI expressions with numeric selection checks.
- Updated Omniluxia's generator and regenerated its runtime GUI, scripted GUI, portrait/sync files, values, names, and localization. Files that did not change content remain unchanged in Git.

## Completed checks

- Imperator Tiger against the standalone build with the local **Invictus 1.12.0.1** loaded as a secondary mod, using **Imperator 2.0.5**: **0 fatal, 0 errors, 0 warnings**. Raw output is in `tools/tiger-report.txt`.
- Additional static validator: all 13 runtime text files pass structural balance, scripted GUI/event/value references, localization keys and BOM, textures, trait references, forbidden parent-mod dependencies, and release metadata checks.
- Installed package is limited to the standalone runtime folders and release documentation, with a separate `.mod` launcher descriptor.

## Remaining user testing

Follow `TESTING.md`. No in-game session has been run by the agent. Static validation does not establish GUI layout at your resolution, actual game-state transitions, historical event interactions after ruler replacement, or multiplayer behavior. The shared topbar override also needs testing with any additional UI mod you intend to support. Steam upload remains your final action after testing.

## Second compatibility pass

- Re-audited the emitted runtime files, rather than only the authoring templates. No runtime references to Omniluxia traits, scripted effects, game rules, fantasy items, spells, fonts, music, or custom textures remain. Attribution in documentation and the isolated authoring snapshot is intentional.
- Renamed the launcher entry, descriptor, window heading and release text to **Zorgo's Character Creator**. The internal folder/launcher filename stays `InvictusCharacterCreator` to keep a single local installation.
- Removed the remaining race variable names, zero-cost race calculations, heroic/unlimited mode stubs, fake achievement flags and unused scripted GUI buttons. The runtime culture variable is `ivcc_culture_choice`.
- Fixed country-culture initialization so name rolling and previous/next controls work immediately. Added a family-placement fallback for rulers without a family.
- Replaced the 390-entry scrolling culture list with **38 group pages** using client-local UI state.
- Derived co-ruler availability from actual `has_co_ruler` government definitions. The baseline supports aristocratic and Punic republics, the three Spartan governments, and the Judean empire. Other republics no longer incorrectly expose the option.
- Finalization rechecks the live draft, budget, treasury, role and family availability. The hidden finalize event also checks these guards, so repeated activation cannot finalize a cleaned-up draft again.
- Replaced whole-point stability restoration loops with a precise delta that preserves fractional stability and has no restoration loop. Applied the equivalent stability, co-ruler eligibility and treasury-recheck improvements to Omniluxia where applicable.
- Expanded static checks to cover all custom effect/trigger calls, every culture selector, default culture and family setup, live finalize guards, exact stability restoration, all file-based assets, unused GUI controls, and obsolete settings.
- Ran Imperator Tiger with Invictus loaded, including its unused-localization pass: **0 fatal, 0 errors, 0 warnings**.
- Tested fresh installation and a subsequent refresh with a newly assigned test Workshop ID. Fresh installation creates no ID; refresh preserves the new ID in both descriptors. The mounted-units ID is explicitly rejected.
- Prepared the chosen Met portrait cover in charcoal with no ivory edge stripe. The 512-pixel export is below 1 MB; source, master and rights information are retained.
- Kept the two shared Omniluxia authoring Python files visible to Git so future regeneration can retain these improvements.

Known boundary: changing a historical ruler can affect Invictus content tied to that particular historical character. The mod leaves those missions and event chains intact. Its only shared game-file override remains `gui/ingame_topbar.gui`.

## Ready-made templates

Added a Templates tab to both creators with eight editable starting builds. These are bundled character templates selected in-game; no campaign slots, external save parsing, or export/import workflow was added.

Templates replace age, attributes, ordinary traits and household choices. They preserve identity, appearance controls and campaign placement. Omniluxia's magic, supernatural, bloodline, equipment and spell selections remain subject to its existing rules and budgets.

Regression checks run against the emitted files in both versions confirm trait availability, category caps, no opposing traits within a build, full household replacement, preserved identity/role/family variables, and event/button wiring. Every template costs at most 250 points before retained selections. The eight costs are 163, 243, 232, 236, 158, 184, 197 and 160 points respectively.

The complete standalone build, now 15 runtime text files, passes its expanded static validator and Imperator Tiger with Invictus loaded, including the unused-localization check: zero errors and warnings. A targeted Tiger pass over Omniluxia's new template effects and events also reports zero errors and warnings. In-game layout and behavior remain on the test checklist.

## Full-character randomization

Both creators now expose a full **Randomize** button. Invictus has a prominent footer button in addition to its separate face/name controls. The shared roll replaces identity, religion, sex, age, attributes, traits, household and name/nickname choices, clears cosmetic overrides for a naturally generated face, and refreshes the draft once. Role, family placement, old-ruler treatment and session flags survive. Realm conversion is switched off.

Omniluxia also rolls its permitted magic, supernatural traits, bloodlines, equipment and spells. The prior randomizer dispatcher forwards to the new guarded roll for compatibility. All paid additions are checked against live budget values, and unaffordable choices are undone. The process uses a fixed number of rolls and a conservative fallback rather than a retry loop. Eighteen-year-old rolls receive no children.

The selection-interpreter regression suite executes the emitted scripts across 64 Invictus rolls and 1,024 Omniluxia rolls spanning all four budget modes and four gear settings. It checks budgets, category caps, trait conflicts, identity/name setup, young-parent restrictions, varied outcomes, preserved placement, and exactly one draft-refresh event. This exercises selection state, not rendering or engine event scheduling. The standalone static validator now covers 17 runtime text files. Tiger reports zero errors and warnings for the complete Invictus build and for the targeted Omniluxia randomizer/sync scripts.

## In-game button texture correction

The first user test exposed striped controls. The creator incorrectly used `yellow_button_color_200fs.dds`, an 800 x 100 icon colour strip, with 200 x 200 button states. Switched all creator controls (scripted buttons, group navigation and tabs) to vanilla's `button_color_400fs.dds`, an 800 x 200 four-state button atlas, using the native frame and border settings. The generator now has one shared button-style definition. Added a DDS-dimension/frame-layout regression check and a check preventing reuse of the icon colour strip in the creator. This fix requires restarting the game to reload the GUI; it does not require a new campaign.
