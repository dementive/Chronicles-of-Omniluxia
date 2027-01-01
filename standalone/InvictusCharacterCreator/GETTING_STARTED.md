# Zorgo's Character Creator: test, playset, and Steam upload

The local mod is already installed. **You do not need to upload it to Steam before testing.** Steam opens the game; the **Paradox Launcher** manages its playsets.

## 1. Open the launcher

1. Close Imperator and the Paradox Launcher if either is open.
2. Open Steam → **Library** → **Imperator: Rome** → **Play**. This should open the Paradox Launcher.
3. Open **All installed mods** (some launcher versions call it **Mod library**).
4. Find **Zorgo's Character Creator**. This is a local mod. Its internal folder remains `InvictusCharacterCreator`; that folder name is intentional.
5. Do not click **Create mod**. The mod and launcher descriptor have already been created.

Installed folder:

```text
C:\Users\Joshua\Documents\Paradox Interactive\Imperator\mod\InvictusCharacterCreator
```

Launcher descriptor:

```text
C:\Users\Joshua\Documents\Paradox Interactive\Imperator\mod\InvictusCharacterCreator.mod
```

If it is missing from the list, clear any search/source filters and restart the launcher once. Check that both paths above exist. The descriptor's `path` already points to the installed folder. Do not delete the launcher database or your other mods.

## 2. Create a clean testing playset

1. Open **Playsets** in the left sidebar.
2. Use the playset selector's **Add new playset / Create playset** option. The exact button label varies with launcher version.
3. Name it **Zorgo Character Creator Test**.
4. Click **Add more mods**.
5. Select **Imperator: Invictus** and **Zorgo's Character Creator**, then click the button that adds them to the playset.
6. Enable both toggles. Put **Invictus above the character creator**, with the creator later in the load order.
7. Keep the playset limited to those two mods for the initial test, along with any dependencies your installed Invictus requires. Your local Invictus descriptor names `2.0 Better UI` as a dependency; the launcher may display that requirement. No Better UI installation was found registered in the launcher database during this audit. This requirement comes from Invictus's own descriptor.
8. Keep **Omniluxia** out of this playset. Start by leaving your mounted-units mod and other optional mods out as well; add them after the baseline test succeeds.
9. Return to **Home** and choose **Zorgo Character Creator Test** in the active-playset selector.
10. Click **Play**.

An Imperator mod author documents the same local-mod playset flow here: https://github.com/Zamensis/IR_Public_Mods/blob/main/readme.md

## 3. First in-game test

1. Start a **new single-player campaign**, initially as Rome, and remain paused at the starting date.
2. Open **Decisions** and choose **Create a custom ruler**. It is available before 451 AUC and only until you finalize your first character.
3. Check all six tabs: Household, Culture, Religion, Traits, Appearance, Templates.
4. Country culture is selected automatically. On the Culture tab, use **Previous group / Next group** to browse 38 cultural groups. You can return to **Use country culture and names** at any time.
5. Try the name controls immediately, a different culture, a background, and a few appearance controls. On **Templates**, click a ready-made build and adjust it afterward. The main **Randomize** button at the bottom rolls the whole character; the face/name buttons roll just those parts. Check that the name, face, selected traits, and budget respond.
6. Hover the spouse, child-count and family-placement buttons. Their descriptions explain benefits, costs and relationships.
7. **Cancel** once, then reopen. Confirm cancellation did not consume your initial opportunity.
8. Make a character within the 400-point budget and finalize. Inspect the resulting ruler/courtier and any spouse and children. Advance two days and inspect stability.
9. Save and reload. Then follow the fuller matrix in `TESTING.md`, especially monarchy, tribe, and a compatible co-ruler government such as Sparta.

Keep the game paused while editing. Office eligibility, elections, succession, historical event chains and family mechanics continue to follow the game and Invictus.

## 4. Upload after testing

1. Close the game and reopen the Paradox Launcher through Steam. Be logged into the Steam account that should own the new Workshop item.
2. Open **All installed mods / Mod library**, then **Upload mod** or **Mod tools**. Launcher versions differ in where they place this control.
3. Choose the existing local **Zorgo's Character Creator**. Do not choose Zorgo's Mounted Units or reuse its Workshop item.
4. Choose **Steam Workshop** as the upload destination if the launcher offers a destination selector.
5. Confirm the title **Zorgo's Character Creator**, version **1.0.0**, and thumbnail. If an image picker is shown, select `thumbnail.png` inside the installed folder.
6. Paste the contents of `WORKSHOP.txt` as the description, if the launcher exposes a description field. Otherwise edit the description on the Workshop page after upload.
7. Upload this as a **new item**. No prior `remote_file_id` is present in the prepared descriptors, so the mounted-units item is not being reused. Read the destination/item shown by the launcher before submitting.
8. Open the resulting Workshop page. Initially set its visibility to **Private** while checking the listing and downloaded package.
9. Use the Workshop owner controls to add **Imperator: Invictus** as a **Required Item**. Its Workshop page is https://steamcommunity.com/sharedfiles/filedetails/?id=2532715348 . Required-items metadata on Steam is separate from the dependency declared in the mod descriptor.
10. Add a few real in-game screenshots of the creator. Check the cover, description, dependency and version, then switch visibility to **Public** when you are ready.
11. To test the Workshop download, subscribe to the new item and use a playset with **the Workshop copy enabled and the local copy disabled**. Both copies may have the same visible name; check their source labels.

The launcher-generated new Workshop ID is required for future updates. Preserve it in the installed mod's descriptors. The installer preserves an existing ID when refreshing your local build. Do not copy the mounted-units ID into this mod.

## 5. Future updates

1. Keep a copy of your new Workshop URL and ID.
2. Change the authoring source under `Omniluxia/standalone/InvictusCharacterCreator`, rebuild and validate if scripts changed, then run `Install.ps1` to refresh the installed mod.
3. Use **Update** for the existing character-creator Workshop item. Confirm the item ID before submitting.
4. Close any open creator draft before updating the mod, since generated culture indices may change when rebuilding against a new Invictus version.
