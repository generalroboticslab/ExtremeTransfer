"""Save sampled house maps and a contact sheet using the training renderer."""

import random
from pathlib import Path
from typing import Optional

import tyro
from PIL import Image, ImageDraw

from extreme_transfer.tasks.objectnav.env import DEFAULT_HOUSE_DIR, MAP_COLOR, ObjectNav2D, _objects_in


def main(house_dir: Path = DEFAULT_HOUSE_DIR, output_dir: Optional[Path] = None,
         num_houses: int = 10, seed: int = 0):
    if num_houses < 1:
        raise ValueError("num_houses must be positive")
    output_dir = output_dir or house_dir.parent / "preview"
    with ObjectNav2D(house_dir=house_dir) as env:
        houses = env.houses
        indices = random.Random(seed).sample(range(len(houses)), min(num_houses, len(houses)))
        columns = min(5, len(indices))
        sheet = Image.new("RGB", (columns * env.size, ((len(indices) + columns - 1) // columns) * (env.size + 30)), MAP_COLOR)
        draw = ImageDraw.Draw(sheet)
        output_dir.mkdir(parents=True, exist_ok=True)
        for sample, index in enumerate(indices):
            house = houses[index]
            env.houses = [house]
            try:
                env.reset(seed=seed + sample)
                image, goal = env.render("full"), env.goal_type
            except RuntimeError as error:
                if str(error) != "could not sample a reachable start/goal pair":
                    raise
                env._load_house(house, list(_objects_in(house["objects"])))
                image, goal = env.full_image.copy(), "no reachable preview episode"
            image = Image.fromarray(image)
            image.save(output_dir / f"house_{sample:02d}_index{index:05d}.png")
            row, column = divmod(sample, columns)
            x, y = column * env.size, row * (env.size + 30)
            sheet.paste(image, (x, y))
            draw.text((x + 8, y + env.size + 8), f"Index {index} | {len(house['rooms'])} rooms | {goal}", fill="black")
        sheet.save(output_dir / "contact_sheet.png")
    print(f"Saved {len(indices)} house PNGs and contact_sheet.png to {output_dir.resolve()}")


if __name__ == "__main__":
    tyro.cli(main)
