# Portrait wardrobe material pass

Twelve existing wardrobe sets receive generated medieval high fantasy material detail. Runtime textures are 2048 square legacy DXT5 DDS with full mip chains. Generated originals are retained as PNG; their native resolution is recorded in the manifest (runtime export resamples them).

The built-in imagegen tool produced one UV texture edit per set. `prompts.json` records the exact prompts. `manifest.json` connects each saved source to its runtime folder. The `originals` directory preserves the pre-pass DDS files.

`python tools/model_pipeline/wardrobe_hd.py` exports the textures, transfers existing palette differences onto the generated surface, builds subtle normal relief, preserves the material-property channels, and registers two additional palettes (moonlit and autumn) per set. Existing meshes, skin exposure and template indices are retained; portrait assignment weights are adjusted by the selection rebalance below. This is a material and palette expansion, not new geometry. The original meshes still determine the silhouettes and visible faceting.

Both sexes receive each palette through their existing clothing template. In total there are 56 material/colour combinations across 12 silhouettes, represented by 112 male/female accessories. The extra variants reuse each set's normal and property textures.

## Selection rebalance

The initial independent wardrobe modifier groups could replace cultural clothing in successive passes. The twelve new rules now belong to the existing `clothes` group in `Gloiratus_modifier_clothes.txt`, alongside the established cultural and military rules. A no-change option with weight 80 preserves the underlying ethnicity/DNA clothing. New outfit weights are 4–12, with existing eligibility conditions retained. Existing guaranteed uniforms still take precedence. The former standalone wardrobe modifier files contain comments only.

Moonlit and autumn had equal selection weight despite being darker tints. They now have weight 1; original palettes have weight 3, with the two brightest original options favoured at weight 6. Weights and measured palette luminance are recorded in the manifest and retained by the texture exporter. This selection fix does not alter the texture files. `selection_before` preserves the pre-rebalance rules and genes; the migration script is `tools/model_pipeline/rebalance_wardrobe_selection.py`.

The texture contact sheet is `texture_review.jpg`. File checks validate DDS dimensions, mip chains, asset references and gene registration. Final appearance still needs an in-game portrait-editor check, especially seams, metal response and the existing low-poly silhouettes.
