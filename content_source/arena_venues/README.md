# Arena venue variations

Generated with the built-in imagegen tool. Sources are retained here; runtime DDS
assets are in `gfx/interface/omniluxia/arena` and `gfx/interface/omniluxia/race`.

Each tier has original temperate artwork plus woodland, desert, and mountain
venues: twelve appearances total. Duels, jousts and races all select the same
environment from the actual venue province, independently of circus tier.

Local terrain takes precedence:

| Setting | Terrain |
| --- | --- |
| Woodland | forest, taiga, eldritch forest |
| Desert | desert, desert hills, oasis, dry plains, dry hills, salt flats |
| Mountain/cold | mountain, glacier, tundra |
| Original temperate | other terrain, unless eligible for a regional fallback |

Plains, farmland, hills, floodplains, marsh and coastal/river terrain can inherit
a regional setting. Regional fallback lists are generated from the actual setup
terrain: at least 50% of the region's playable land must belong to that biome,
with a unique winning biome. This currently provides 11 woodland, 5 desert and
3 mountain/cold regional fallbacks. Clearings in World's Lungs get woodland
arenas; farmland in Lower Beatep gets desert arenas. Explicit local desert,
forest or mountain terrain always overrides its region. Caverns, jungle,
mushroom forests, ashlands and other distinct environments retain the original
artwork until they receive their own suitable artwork.

Selection is refreshed on entry, replacing the previous random assignment even
in existing saves. Old `omni_venue_variant` variables are unused. No migration or
new campaign is needed; close and reopen an activity after loading the update.
Upgrades retain the biome and select its next tier. Rival duels keep their
existing tier-1 gameplay rule and use the local biome's tier-1 artwork.

Rebuild region lists with `python tools/build_arena_venue_regions.py` after map
changes. Rebuild assets with `python tools/build_arena_venues.py` and windows
with `python tools/build_joust_race_gui.py`. These tools are in the repository's
ignored tools directory; retain them locally when copying this work.

Race wall and floor strips are cropped separately and exported as reflected
repeats with identical endpoint columns. Existing scroll speeds, riders, joust
barriers, combat models, and outcome pictures are preserved.

## Prompt set (built-in imagegen)

Shared direction: production game background texture; wide panoramic 2.51:1;
painterly realistic medieval fantasy; straight side-on view; architecture above
an unobstructed fighting floor; repeatable horizontal scenery, matching edge
lighting and height; no vignette, framing, text, UI, people, fighters, or foreground
obstacles; readable at 580 by 231.

- Tier 1, woodland: remote woodland tournament yard; timber palisade, modest
  wooden spectator benches, mossy stones, pine forest behind fence, cool morning
  haze, faded green pennants, packed earth floor.
- Tier 2, desert: caravan city tournament arena; warm sandstone walls with
  repeated horseshoe arches, small stepped terraces, terracotta and indigo
  awnings, distant desert city roofs, ochre sand floor.
- Tier 3, citadel: grand northern mountain citadel arena; monumental dark slate
  arcades, ornate stepped grandstands, bronze details, crimson pennants, distant
  snow-capped peaks, pale gravel floor.

Six additional built-in generations extend each setting through all three tiers.
Shared direction: production game texture, wide 2.51:1 panorama, painterly
realistic medieval fantasy, straight side-on view, unobstructed empty floor in
the bottom 40%, horizontal architecture with matching edge lighting and height,
no people, fighters, animals, weapons, text, UI, vignette, or frame; readable at
580 by 231.

- Tier 1 desert: humble oasis fighting yard, rough sandstone enclosure, simple
  sunbleached timber benches, faded terracotta shades, sparse palms and adobe
  roofs, dusty ochre sand.
- Tier 3 desert: magnificent sandstone grandstands, three tiers of ornate
  horseshoe arches, bronze trim, indigo and terracotta royal awnings, golden
  domes, sparse palms, ochre sand.
- Tier 2 woodland: substantial mossy gray retaining wall, two ranks of sturdy
  timber galleries, carved oak posts, faded green pennants, canvas canopy,
  deep green pines, cool morning haze, packed earth.
- Tier 3 woodland: monumental pale gray amphitheater, three tiers, carved oak
  and bronze royal pavilion, green pennants, forest architectural carvings,
  towering pines, cool mist, packed earth; no desert or snowy surroundings.
- Tier 1 citadel: humble northern mountain fighting yard, rough slate dry stone
  enclosure, timber benches, rustic gate, faded crimson pennants, snowy peaks,
  rocky slopes, pale gravel, cold clear daylight; no grand buildings.
- Tier 2 citadel: substantial two-tier dark slate terraces and repeated arches,
  modest roofed pavilion, bronze details, crimson pennants, snowy peaks and
  rocky slopes, pale gravel, cold clear daylight; regional rather than capital.

## Validation

Validation passed for 48 terrain, region, priority, and existing-save selection
cases against the actual trigger/effect text. All 36 activity/biome/tier GUI
combinations select the expected existing texture layers. All 18 race strips
have the expected dimensions and exact matching endpoint columns. Region and
GUI generators reproduce their outputs exactly. The GUI generator retains
40 joust and 30 race banner widgets. In-game visual inspection of rider/fighter
placement and scrolling remains necessary.
