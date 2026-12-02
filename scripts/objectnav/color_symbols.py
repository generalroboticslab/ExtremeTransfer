#!/usr/bin/env python3
"""Apply a harmonious semantic palette to the hand-selected ObjectNav symbols."""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).parents[2] / "extreme_transfer/tasks/objectnav/symbols"
ALIASES = {"BasketBall": "Basketball", "CellPhone": "Cellphone"}
PALETTE = {
    "light_wood": "#C58A4A",
    "wood": "#A8693D",
    "dark_wood": "#76503B",
    "woven": "#B58E61",
    "leather": "#A75F3F",
    "plush": "#C08A58",
    "armchair_white": "#D8D3CA",
    "sofa_gray": "#7D858A",
    "dog_bed": "#A96A50",
    "bed_blue": "#6689B0",
    "pillow_eggshell": "#D8C9A7",
    "textile": "#5F8FA6",
    "light_appliance": "#9AA5AD",
    "dark_appliance": "#59666F",
    "electronics": "#405263",
    "screen_black": "#000000",
    "disc": "#806B9E",
    "card": "#527CAE",
    "warm_yellow": "#D1A135",
    "candle_ivory": "#D7C59B",
    "brass": "#B98A3E",
    "steel": "#858F96",
    "dark_metal": "#59636A",
    "ceramic_white": "#C4CCCF",
    "terracotta": "#B86E50",
    "porcelain": "#B5C0C4",
    "glass_blue": "#5796AE",
    "bottle_green": "#4F7D65",
    "cleaning_red": "#C8574F",
    "cleaning_blue": "#4F91AF",
    "soap_teal": "#55948C",
    "soap_pink": "#B66E87",
    "paper_white": "#D0C9B8",
    "cardboard": "#B48651",
    "newsprint": "#898B89",
    "charcoal": "#414C54",
    "food_red": "#C94F49",
    "food_green": "#72A052",
    "food_gold": "#C99339",
    "food_cream": "#D4C38F",
    "plant": "#4E9558",
    "decor_blue": "#557EAA",
    "decor_coral": "#B96765",
    "decor_violet": "#806C9A",
    "stone": "#918A82",
    "sport_orange": "#D57335",
    "sport_green": "#4D946C",
    "stationery": "#477AAF",
}
GROUPS = {
    "light_wood": ("BaseballBat",),
    "wood": (
        "Chair",
        "CoffeeTable",
        "Desk",
        "DiningTable",
        "ShelvingUnit",
        "SideTable",
        "Stool",
    ),
    "dark_wood": ("Dresser", "TVStand"),
    "woven": ("LaundryHamper",),
    "leather": ("Boots",),
    "plush": ("TeddyBear",),
    "armchair_white": ("ArmChair",),
    "sofa_gray": ("Ottoman", "Sofa"),
    "dog_bed": ("DogBed",),
    "bed_blue": ("Bed",),
    "pillow_eggshell": ("Pillow",),
    "textile": ("Cloth",),
    "light_appliance": (
        "ClothesDryer",
        "Fridge",
        "Microwave",
        "Toaster",
        "WashingMachine",
    ),
    "dark_appliance": ("CoffeeMachine",),
    "electronics": (
        "AlarmClock",
        "CellPhone",
        "Desktop",
        "Laptop",
        "RemoteControl",
    ),
    "screen_black": ("Television",),
    "disc": ("CD",),
    "card": ("CreditCard",),
    "warm_yellow": (
        "DeskLamp",
        "DishSponge",
        "FloorLamp",
        "Pencil",
    ),
    "candle_ivory": ("Candle",),
    "brass": ("KeyChain",),
    "steel": (
        "ButterKnife",
        "Cart",
        "Faucet",
        "Fork",
        "GarbageCan",
        "Kettle",
        "Knife",
        "Ladle",
        "PepperShaker",
        "SaltShaker",
        "Sink",
        "Spatula",
        "Spoon",
        "Watch",
    ),
    "dark_metal": ("Pan", "Pot"),
    "ceramic_white": ("Bowl", "Cup", "Mug", "Plate"),
    "terracotta": ("Vase",),
    "porcelain": ("Toilet",),
    "glass_blue": ("Bottle",),
    "bottle_green": ("WineBottle",),
    "cleaning_red": ("Plunger", "VacuumCleaner"),
    "cleaning_blue": ("SprayBottle", "TissueBox"),
    "soap_teal": ("SoapBottle",),
    "soap_pink": ("SoapBar",),
    "paper_white": ("PaperTowelRoll", "ToiletPaper"),
    "cardboard": ("Box",),
    "newsprint": ("Newspaper",),
    "charcoal": ("Dumbbell", "GarbageBag", "Safe"),
    "food_red": ("Apple", "Tomato"),
    "food_green": ("Lettuce",),
    "food_gold": ("Bread", "Potato"),
    "food_cream": ("Egg",),
    "plant": ("HousePlant",),
    "decor_blue": ("Book", "Painting"),
    "decor_coral": ("RoomDecor",),
    "decor_violet": ("TableTopDecor",),
    "stone": ("CounterTop", "Statue"),
    "sport_orange": ("BasketBall",),
    "sport_green": ("TennisRacket",),
    "stationery": ("Pen",),
}


def _assignments():
    if set(PALETTE) != set(GROUPS):
        raise RuntimeError("palette and semantic groups must match")
    assignments = {}
    for group, object_types in GROUPS.items():
        for object_type in object_types:
            if object_type in assignments:
                raise RuntimeError(f"duplicate palette assignment: {object_type}")
            assignments[object_type] = {
                "group": group,
                "color": PALETTE[group],
            }
    source_aliases = {stem: object_type for object_type, stem in ALIASES.items()}
    source_types = {
        source_aliases.get(path.stem, path.stem) for path in ROOT.glob("*.svg")
    }
    if set(assignments) != source_types:
        difference = sorted(set(assignments) ^ source_types)
        raise RuntimeError(f"ProcTHOR type mismatch: {difference}")
    return assignments


def color_symbols():
    import cairosvg

    assignments = _assignments()
    for object_type, assignment in assignments.items():
        stem = ALIASES.get(object_type, object_type)
        source = ROOT / f"{stem}.svg"
        svg = source.read_text()
        if "currentColor" not in svg:
            raise RuntimeError(f"{source} is not a currentColor symbol")
        svg = re.sub(
            r'(<svg\b[^>]*?)\scolor="[^"]*"([^>]*>)',
            r"\1\2",
            svg,
            count=1,
        )
        svg = svg.replace("<svg ", f'<svg color="{assignment["color"]}" ', 1)
        source.write_text(svg)
        cairosvg.svg2png(
            bytestring=svg.encode(),
            write_to=str(ROOT / f"{object_type}.png"),
            output_width=256,
        )

    check()


def check():
    import cv2

    assignments = _assignments()
    for object_type, assignment in assignments.items():
        source = ROOT / f"{ALIASES.get(object_type, object_type)}.svg"
        svg = source.read_text()
        assert f'color="{assignment["color"]}"' in svg
        png = ROOT / f"{object_type}.png"
        assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        image = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        assert image is not None and image.shape[2] == 4
        assert image[:, :, 3].any()
        view_box = re.search(r'viewBox="([^"]+)"', svg)
        assert view_box is not None
        _, _, svg_width, svg_height = map(float, view_box.group(1).split())
        assert abs(image.shape[1] / image.shape[0] - svg_width / svg_height) < 0.01
    print("93 hand-selected symbols use the ObjectNav palette")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:]:
        raise SystemExit("usage: color_symbols.py [--check]")
    else:
        color_symbols()
