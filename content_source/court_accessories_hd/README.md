# Reliquary hat and funerary half-mask material sources

The Blender project contains the adult male and female UV layouts. The runtime meshes preserve the original face positions and skinning. Their texture sets use 1024×1024 DXT5 DDS images with eleven mip levels. Matokahray’s separate Scythian cap uses the burgundy felt swatch as surface detail underneath its black palette and red sigils.

The built-in ImageGen tool produced the two surface swatches. The Blender UV layouts, runtime material palettes, embroidery, roughness differences, and normal maps were authored separately.

## Prompts

**Burgundy felt.** Square seamless flat material swatch for a game texture. Dark burgundy medieval dense wool felt from a reliquary hat, gritty fine matted wool fibers, faint irregular pilling and distinctly fibrous matte surface, subtle broad dark red mottling. The whole image is an unbroken swatch of same material edge to edge, photographed square-on under neutral diffuse light. No hat or object, no seam, no fold, no ornament, no border, no text, no directional shadow or specular highlights. Surface detail must look convincing at actual material scale.

**Hammered silver.** Square seamless neutral flat material swatch for a medieval game texture. Darkly tarnished hammered pewter-silver with fine burnishing and scattered black oxidation in small shallow hammer marks, modest silver-gray value variation, tiny hairline scratches. Fill every edge with same material, square-on with uniform diffuse light. No object, mask, pattern, motif, seams, text, border, gradient, dramatic reflection or large scratches. Designed to modulate authored UV islands, fine authentic worn antique metal.

## Moth-wing mantle and nose-to-ear chain

The second Blender project contains the adult male and female UV layouts for the mantle and chain. The mantle uses 2048×2048 DXT5 DDS maps with twelve mip levels. The chain uses 1024×1024 maps with eleven mip levels. Both keep their original geometry and skinning. The mantle preserves the existing eyespots and adds silk fibers and spanwise veins. The brass chain uses separately authored surface and material maps.

The built-in ImageGen tool produced the following base material swatches.

**Moth silk.** A square seamless flat macro texture swatch of tightly woven umber moth-silk and soft tawny wing-scale-like fibers, for the underlying fabric of a medieval fantasy game mantle. Edge-to-edge even material, short fine overlapping directional fibers with faint natural variations from bronze to warm brown, low contrast. Neutral diffuse lighting, no object or moth, no eyespots, no embroidery, no folds, no gradients or border. A realistic material sample rather than a picture of clothing.

**Worn brass.** Square seamless flat macro material swatch of worn antique warm brass for medieval game jewelry. Edge-to-edge brass surface, fine irregular burnishing, faint small gray-brown oxidation marks and fine shallow hairline scratches, brass rather than gold foil. Even neutral diffuse lighting, no reflections or gradients, no pieces of jewelry or objects, no obvious repeating symbol, no text, no border. Moderately low contrast to avoid making small chain links noisy.

## Scythian caps and robes

The Scythian caps and tailored robes have a shared tailoring layout for both adult rigs. The caps use circumferential UVs with the join at the back. The robes use a cylindrical pattern with safe atlas space for the back join, so the six robe palettes share one set of texture layouts. Both retain their geometry and skin weights. The caps have 1K diffuse, normal, and material maps. The robes use 2K maps. All have full mip chains.

The built-in ImageGen tool supplied the following surface swatches. The cap felt reuses the burgundy swatch. The rope, seams, and sigils were drawn separately onto the UV layouts.

**Fulled wool.** Seamless square game-material swatch of dense medieval fulled wool cloth, neutral undyed taupe-gray, fine interlaced diagonal threads and scattered small imperfections, soft believable broad tonal variation but fairly uniform across frame. Square-on flat lighting. Absolutely no cloth folds, object, edge, seams, design, symbols, borders, or shadows. A material detail source for fitted historical fantasy costume UVs.

**Scarlet thread.** Seamless square macro swatch of hand-worked dark scarlet silk satin stitch embroidery, edge-to-edge parallel slightly irregular threads running diagonally upward, shallow fine ridges and thread sheen, deep carmine with small warmer red variation. Flat material sample with no patterns, no letters or symbols, no visible backing cloth, no objects, no fold or vignette. This is a thread detail layer for separate hand-authored garment sigils.
