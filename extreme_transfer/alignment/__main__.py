"""Fit a representation alignment on paired source and target features."""

from dataclasses import dataclass, field

import tyro

from extreme_transfer.alignment import cca, predictive


@dataclass
class Ridge(predictive.Config):
    """Fit ridge regression from target to source features."""

    method: str = field(init=False, default="ridge_reg")


@dataclass
class Procrustes(predictive.Config):
    """Fit an orthogonal map from target to source features."""

    method: str = field(init=False, default="procrustes")
    regularizations: tuple[float, ...] = field(init=False, default=predictive.Config.regularizations)


@dataclass
class Relative(predictive.Config):
    """Represent each observation by cosine similarities to paired anchors."""

    method: str = field(init=False, default="relative_rep")
    regularizations: tuple[float, ...] = field(init=False, default=predictive.Config.regularizations)


def main(args=None):
    config = tyro.extras.subcommand_cli_from_dict(
        {"cca": cca.Config, "ridge_reg": Ridge, "procrustes": Procrustes, "relative_rep": Relative},
        prog="python -m extreme_transfer.alignment",
        description=__doc__,
        args=args,
    )
    if isinstance(config, cca.Config):
        return cca.analyze(config)
    return predictive.analyze(config)


if __name__ == "__main__":
    print(f"Saved sweep metrics: {main()}")
