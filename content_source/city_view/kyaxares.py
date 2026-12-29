"""The dockside quarter outside Kyaxares's old harbour gate."""

from atlas_plots import Plot, softened
from frontage import build_town


# Coordinates on the full atlas. The old wall and the shoreline funnel traffic
# through a narrow strip before the quarter opens out south of the docks.
QUARTER_EDGE = (
    (958, 412), (975, 411), (981, 467), (999, 536), (997, 664),
    (975, 694), (926, 711), (883, 721), (810, 720), (772, 714),
    (755, 686), (791, 649), (850, 607), (903, 541), (937, 494),
)
GATE_ROAD = ((967, 388), (966, 437), (959, 476), (946, 514), (924, 552),
             (896, 582), (868, 609), (831, 639), (791, 665), (770, 697))
QUAY_LANE = ((965, 471), (980, 526), (982, 570), (983, 609), (982, 648),
             (965, 678), (925, 696), (898, 700))
MARKET_LANE = ((919, 558), (944, 578), (968, 584), (982, 582))
LOWER_LANE = ((830, 640), (870, 659), (915, 665), (953, 661), (982, 648))
STREETS = ((12, GATE_ROAD), (8, QUAY_LANE), (7, MARKET_LANE), (7, LOWER_LANE),
           (6, ((891, 588), (878, 584), (860, 596), (840, 619), (820, 635), (811, 653))),
           (6, ((792, 664), (807, 681), (798, 705))))
STALLS = ((920, 572, .8), (926, 579, .8), (933, 585, .8))

# Each pedestrian walks a short route and returns. Keep these on the pavement
# and clear of plots that can grow destination buildings during play.
WALKERS = (
    (8, ((848, 371), (898, 378), (946, 386), (967, 388))),
    (9, ((965, 425), (965, 442), (959, 477), (947, 512))),
    (7, ((943, 520), (925, 551), (903, 575), (868, 609))),
    (7, ((977, 519), (982, 553), (983, 600), (982, 646))),
    (6, ((869, 659), (916, 665), (952, 661), (978, 651))),
    (8, ((834, 636), (804, 656), (787, 670), (772, 694))),
    (8, ((284, 358), (318, 360), (350, 361), (384, 363))),
    (9, ((572, 371), (614, 373), (655, 374), (697, 375))),
)


def reserve_quarter(drawing):
    """Keep farms, large scenery and trees clear of the new streets."""
    drawing.taken.extend((*drawing.unturn(x, y), radius) for x, y, radius in (
        (967, 450, 18), (949, 504, 31), (941, 555, 44), (930, 600, 58),
        (918, 656, 71), (853, 665, 63), (805, 685, 40),
    ))


def draw_quarter(drawing, kinds):
    """Paint street frontage with the same roofs, shadows and road clearance as the old city."""
    plan = drawing.unturn
    roads = [(width, softened([plan(*p) for p in points])) for width, points in STREETS]
    edge = tuple(plan(*point) for point in QUARTER_EDGE)
    plot = Plot(edge, 11.3, (9, 16), drawing.style.roofs, "#dbc39d", 40)

    # Preserve the port, population-based lots and the small buildings at the foot of the piers.
    boxes = list(drawing.road_boxes)
    for lot in drawing.lots.values():
        kind = kinds[lot.key]
        if kind.where not in ("city", "road"):
            boxes.append((*plan(*lot.center), *kind.lot))
    for x, y in ((964, 517), (984, 491)):
        boxes.append((*plan(x, y), 24, 18))
    for x, y, _ in STALLS:
        boxes.append((*plan(x, y), 7, 6))
    drawing.road_boxes, old_boxes = boxes, drawing.road_boxes
    try:
        for width, path in roads:
            drawing.lane(path, width)
        build_town(drawing, [plot], roads, [drawing.wall_path()])
    finally:
        drawing.road_boxes = old_boxes

    # The stands occupy a widened shoulder at the market-lane junction.
    for x, y, angle in STALLS:
        drawing.stall(*plan(x, y), angle)


