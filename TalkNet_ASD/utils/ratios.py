import argparse

RATIOS = {"9:16": (9, 16), "1:1": (1, 1), "4:5": (4, 5)}

# A ratio setting is a comma-separated list of names from RATIOS. All of them are on by default.
DEFAULT_RATIO = ",".join(RATIOS)

# 9:16 uses the regular settings. The other ratios can override them when several ratios run together.
OVERRIDE_SUFFIXES = {"1:1": "1x1", "4:5": "4x5"}


def ratio_names(value):
    """List the ratios in a ratio setting such as "9:16,4:5"."""
    if not value:
        return []

    names = [name.strip() for name in value.split(",")]
    unknown = [name for name in names if name not in RATIOS]
    if unknown:
        raise ValueError(f"Unknown ratio: {', '.join(unknown)}")
    return [name for name in RATIOS if name in names]


def ratio_setting(names):
    """The reverse of ratio_names. Returns None when no ratio is selected."""
    return ",".join(name for name in RATIOS if name in names) or None


def saved_ratio_names(value):
    """List the ratios in a saved setting. Anything that is not a valid list falls back to the default."""
    try:
        names = ratio_names(value)
    except (ValueError, AttributeError):
        names = []
    return names or ratio_names(DEFAULT_RATIO)


def ratio_argument(value):
    """argparse type for --ratio."""
    try:
        setting = ratio_setting(ratio_names(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if setting is None:
        raise argparse.ArgumentTypeError("no ratio given")
    return setting


def describe_overrides(args, param):
    """Text for the run log: the values of a setting that differ by ratio."""
    names = ratio_names(args.ratio)
    if len(names) < 2:
        return ""
    values = [(name, getattr(args, param + OVERRIDE_SUFFIXES[name], None)) for name in names if name in OVERRIDE_SUFFIXES]
    return " ".join(f"/ {name} ratio's value: {value}" for name, value in values if value is not None)
