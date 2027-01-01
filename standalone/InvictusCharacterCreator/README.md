# Zorgo's Character Creator

A standalone adaptation of Omniluxia's character creator for **Imperator: Invictus**. This is a separate mod; enable it with Invictus in a separate playset from Omniluxia.

Run `Install.ps1` to install the prepared build in your Imperator mod directory. Restart the Paradox launcher and add **Zorgo's Character Creator** after **Imperator: Invictus**. Keep any dependencies required by your Invictus installation enabled.

Start a new campaign and remain paused. Use **Create a custom ruler** in Decisions before 451 AUC. Design a ruler, a co-ruler under a government that supports one, or a courtier. Finalization uses your country's single initial creation opportunity. Afterward, **Create a custom courtier** is available for 50 treasury gold per finalized character. Canceling does not spend gold or consume the initial opportunity.

Choose culture independently of religion. Culture selects authentic inherited name pools and natural portrait ethnicity. Your country's culture is selected automatically, so name controls work immediately. Browse 390 choices across 38 cultural-group pages. Appearance controls use verified vanilla/Invictus accessory templates. There are no fantasy races, magic, equipment, or Omniluxia gameplay dependencies.

The budget is 400 points, stats range from 0 to 15, and flaw refunds are capped at 60 points. Background buttons set stats and personality; they use normal point costs. Family placement, optional spouse and children, reputation, wealth, companions, and rivals have explanatory hover tooltips. Succession and offices still follow the game's government and laws.

The **Templates** tab offers eight ready-made, editable builds: Balanced Leader, Conqueror, Diplomat, Administrator, Devout Priest, Scholar, Scarred Veteran and Young Heir. Click one to apply its age, attributes, ordinary traits and household choices, then adjust anything you like. Your chosen identity, appearance controls, role, family placement and realm-conversion setting remain selected. Applying a template refreshes the draft portrait. Templates use normal point costs and do not finalize a character.

The main **Randomize** button rolls a whole character: culture, religion, sex, age, attributes, traits, household, name, nickname and a fresh face. It keeps your current role, family placement and old-ruler treatment. It switches state-religion conversion off and checks the budget as choices are made. The separate **Randomize face** and **Randomize name** buttons change only those parts. Review or edit a full roll before finalizing; randomization itself spends no gold and does not create relatives.

English interface. Other game languages may show untranslated keys. This version does not promise achievement eligibility. It changes character creation and game balance.

Compatibility baseline: local Invictus **1.12.0.1**, Imperator **2.0.***. The build reads vanilla definitions and overlays same-named Invictus files. `BUILD.json` records the exact input version and generated counts. No Invictus cultures, religions, traits, map, setup, missions, or shared interaction files are distributed or overridden.

The single shared GUI override is `gui/ingame_topbar.gui`, used to host the window. Mods that replace that file require a compatibility patch. Your local Invictus version has no topbar override, so this build patches vanilla's file. Its declaration of Better UI as a dependency does not establish compatibility with every UI mod; test your intended UI combination before publishing.

Rebuild from this folder with:

```powershell
python tools/build.py --invictus 'C:/path/to/Invictus' --game 'C:/path/to/ImperatorRome/game'
python tools/validate.py --game 'C:/path/to/ImperatorRome/game' --invictus 'C:/path/to/Invictus'
```

`tools/creator_helpers.py` and `tools/source/` are the isolated Omniluxia-derived authoring sources. `char_creator_shared.py` is shared with Omniluxia's authoring tools. The installer copies only the game build and release notes; it does not ship the authoring sources.

See `GETTING_STARTED.md` for the full launcher/playset/Steam walkthrough, `TESTING.md` before release, and `WORKSHOP.txt` for the prepared Workshop description. The package is prepared for local testing; static validation cannot establish in-game GUI behavior, event timing, or multiplayer correctness. Cover sources and treatment are documented in `COVER_CREDITS.md`.
