"""Historic capital art direction, keyed to the bespoke starting mission roster."""
from dataclasses import dataclass, replace

from cultural_styles import STYLES, Style


@dataclass(frozen=True)
class Capital:
    tag: str
    territory: int
    style: Style
    landmark: str
    composition: str
    center: tuple[int, int]
    state: str = ""
    sparse: bool = False


def capital(tag, territory, key, title, base, plan, landscape, landmark, composition,
            center, angle, stone, roofs, state="", mirror=None):
    style = next(style for style in STYLES if style.key == base)
    style = replace(style, key=key, title=title, plan=plan, landscape=landscape,
                    angle=angle, stone=stone, roofs=tuple(roofs.split()),
                    mirror=style.mirror if mirror is None else mirror)
    return Capital(tag, territory, style, landmark, composition, center, state)


CAPITALS = (
    capital("WGA", 2720, "bharamunta", "Bharamunta", "arteonian", "fan", "orchards",
            "Winter palace of the Nazani", "pavilion", (-110, 145), -.10,
            "#ceb18e", "#916583 #ae775f #ad8c6d"),
    capital("EGA", 2478, "durobaeraste", "Durobaeraste", "arteonian", "grid", "harbor",
            "Blue Marble Birth Palace", "palace", (-116, 132), .07,
            "#9daca8", "#656f83 #a57159 #83988d"),
    capital("AKK", 4262, "tiuban_rebuilt", "Tiuban · Etemenazari rebuilt", "dwarven", "terraces", "canals",
            "Seven terraces of Etemenazari", "ziggurat", (-124, -77), -.05,
            "#bc9d66", "#92774c #ad8b50 #827b68", "omni_tiuban_ziggurat_is_rebuilt = yes"),
    capital("AKK", 4262, "tiuban", "Tiuban · the ancient canals", "dwarven", "terraces", "canals",
            "Ruins of Etemenazari", "ruin", (-124, -77), -.05,
            "#bc9d66", "#92774c #ad8b50 #827b68"),
    capital("BLZ", 870, "balthazaria", "Balthazaria", "dwarven", "diamond", "harbor",
            "Order chapterhouse and watch", "chapter", (-115, -87), .14,
            "#ada69b", "#555f61 #685e59 #876b52", mirror=1),
    capital("ACY", 345, "ussonbrifhaerme", "Ussonbrifhaerme", "shellstone", "fan", "harbor",
            "Harbor colonnades", "arcade", (-153, 127), -.15,
            "#c9c19d", "#638987 #947862 #ae8c69", mirror=-1),
    capital("SV3", 3883, "gorgerrabi", "Gorgerrabi", "dwarven", "terraces", "alpine",
            "Hillside hall and stone terraces", "terraced", (63, 124), .19,
            "#aaa49d", "#727a7d #847272 #928776"),
    capital("DUN", 3735, "djeba", "Djeba", "adobe", "blocks", "flood_plain",
            "Raised granaries and flood fields", "granary", (76, 126), -.04,
            "#c4a273", "#b88753 #cfaa73 #b69c73", mirror=1),
    capital("PT5", 5143, "wiaalda_garda", "Wiaalda Garda", "northland", "lanes", "harbor",
            "Garda ship sheds and timber quays", "shipyard", (-192, 133), -.14,
            "#a58b6a", "#7f6651 #a17b53 #826d68"),
    capital("SV0", 5562, "jarahabi", "Jarahabi", "dwarven", "angled", "cavern",
            "Silver dwarf cavern gate", "cavern_gate", (-173, -124), -.14,
            "#aaa3a1", "#757681 #908c8b #746a6a"),
    capital("JRE", 4588, "zemmairthia", "Zemmairthia Jarenam", "dragkhanic", "angled", "harbor",
            "Jarenam's brick citadel", "chapter", (56, 125), .08,
            "#b18b6c", "#874b42 #93664c #758075", mirror=1),
    capital("SAA", 5292, "yadjar", "Yadjar", "adobe", "radial", "fields",
            "Caravan court and charter well", "caravan", (64, 122), .10,
            "#bfa378", "#ab785d #bea478 #a59470"),
    capital("MUI", 4673, "yokoshkyo", "Yokoshkyo", "mycelar", "rings", "fungi_harbor",
            "Imperial purple court", "caps", (-119, 135), -.19,
            "#aba08a", "#8f638a #9d729d #ad786a"),
    capital("SG5", 4992, "kulshem", "Kulshem", "northland", "grid", "harbor",
            "Bell of the Broken Yoke", "bell", (-128, 128), .12,
            "#a49c82", "#7e6656 #8a7261 #a38c63"),
    capital("UP4", 5694, "iprnk", "Iprnk", "stilt", "winding", "jungle_harbor",
            "Snakefolk coast and raised halls", "raised", (-138, 132), -.10,
            "#a7976c", "#70764d #8e8262 #a37e57", mirror=1),
    capital("SR4", 3816, "bad_furqorin", "Bad-Furqorin", "adobe", "angled", "fields",
            "Fortified court of the Qoes", "court", (65, 129), -.22,
            "#bca080", "#ad775c #98715f #c39a76", mirror=1),
    capital("SV2", 2559, "saptabi", "Saptabi", "dwarven", "grid", "orchards",
            "Merchant council and the Empty Throne", "council", (-124, 139), .12,
            "#b0ad9b", "#85858b #766d6d #9e8b69"),
    capital("AS3", 5454, "heavenly_feather", "Caelossar", "high_elven", "diamond", "harbor",
            "Southern Warden aerie", "aerie", (-121, 133), -.16,
            "#ddd0ae", "#879e99 #a1ae9e #9a7863"),
    capital("Q29", 6724, "temraja", "Temraja", "stilt", "fan", "lake",
            "Black-water landing", "raised", (-134, 141), .06,
            "#a88a69", "#78674b #92775d #af8a5d", mirror=1),
    capital("Q15", 3335, "ulvenar", "Ulvenar", "northland", "lanes", "taiga_harbor",
            "Winter pack's longhall", "longhall", (76, 131), -.13,
            "#a38e79", "#696366 #72584b #938368"),
    capital("GCS", 1740, "valsiilsyngvw", "Valsiilsyngvw", "forest_elven", "winding", "groves",
            "Voyagers' assembly and road court", "council", (59, 126), .17,
            "#b6a281", "#777a5c #a18455 #898970"),
    capital("ZAK", 4662, "kyaxares", "Kyaxares", "domed", "fan", "harbor",
            "Shrine of Jaoz and the bay market", "shrine", (73, 141), -.18,
            "#c8ad84", "#bb9368 #8e8566 #b4805d"),
    capital("ZC6", 5157, "starogod", "Starogod", "steppe", "radial", "fields",
            "Soulgem fort and the Jelenia school", "soul_fort", (59, 130), -.07,
            "#aca49d", "#836f89 #987e89 #aa917a"),
    capital("Q00", 2331, "zsskarath", "Zsskarath", "stilt", "winding", "marsh_harbor",
            "Raised reed courts of the First Scale", "raised", (70, 131), .03,
            "#ad9b69", "#838057 #9b8860 #6b7964", mirror=-1),
    capital("Q03", 6531, "kthitha", "Kthitha", "adobe", "rings", "salt_harbor",
            "Salt pans and the queen's hive court", "hive", (-112, 136), .18,
            "#d9c9a9", "#b38e63 #b29b77 #a68a6c", mirror=1),
)
