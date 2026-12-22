"""
Control parameters for constructing and selecting model parameters.
"""

import argparse
import tomllib
from dataclasses import dataclass, fields, replace
from datetime import date
from enum import StrEnum

import pathogens


class Lockdown(StrEnum):
    DEFAULT = "Default"
    FLEXSTEPWISE = "FlexStepwise"
    EXPONENTIAL = "Exponential"


@dataclass(frozen=True)
class ControlParameters:
    pathogen: pathogens.Pathogen = pathogens.RSV

    lockdown_type: Lockdown = Lockdown.EXPONENTIAL
    omicron_dip: bool = True
    omicron_dip_floor: float | None = 0.25

    start_date: str | None = None
    end_date: str | None = None

    deduplicate: bool = False
    exclude_duplicates: bool = True
    improved_covid_exclusion: bool = True
    school_age_children: bool = True
    mistry_population: bool = True
    beta_binomial_overdispersion: bool = True
    maternal_immunity: bool = False
    twopart_waning_immunity: bool = False
    cross_immunity_pathogen: pathogens.Pathogen | None = None
    vaccine_lookup_correction: bool = True
    disease_only_vax: bool = False

    max_age_proportion: float = 0.028
    fixed_age_index: int | None = None
    flex_age_proportion: float | None = None
    immunity_constraints: bool = True

    def __post_init__(self):
        for name in ("start_date", "end_date"):
            value = getattr(self, name)
            if value is not None:
                try:
                    if (
                        not isinstance(value, str)
                        or date.fromisoformat(value).isoformat() != value
                    ):
                        raise ValueError
                except ValueError as exc:
                    raise ValueError(
                        f"{name} must be a date string in YYYY-MM-DD format"
                    ) from exc
        if self.omicron_dip and (self.omicron_dip_floor is None):
            raise ValueError(
                "omicron_dip_floor must be specified if omicron_dip is True"
            )
        if self.omicron_dip_floor is not None and not 0 <= self.omicron_dip_floor <= 1:
            raise ValueError("omicron_dip_floor must be between 0 and 1")
        if (
            self.omicron_dip_floor is not None
            and abs(
                self.omicron_dip_floor * 1000 - round(self.omicron_dip_floor * 1000)
            )
            > 1e-9
        ):
            raise ValueError("omicron_dip_floor must have at most three decimal places")
        if self.cross_immunity_pathogen is not None:
            if str(self.cross_immunity_pathogen).lower() not in {
                "adv",
                "iav",
                "ibv",
                "mpv",
                "piv",
                "rsv",
            }:
                raise ValueError("unsupported cross_immunity_pathogen")

        if not 0 <= self.max_age_proportion <= 1:
            raise ValueError("max_age_proportion must be between 0 and 1")
        scaled_proportion = self.max_age_proportion * 1000
        if abs(scaled_proportion - round(scaled_proportion)) > 1e-9:
            raise ValueError(
                "max_age_proportion must have at most three decimal places"
            )
        if self.fixed_age_index is not None and self.fixed_age_index < 0:
            raise ValueError("fixed_age_index must be non-negative")
        if self.flex_age_proportion is not None:
            if not 0 <= self.flex_age_proportion < 1:
                raise ValueError(
                    "flex_age_proportion must be at least 0 and less than 1"
                )
            scaled_proportion = self.flex_age_proportion * 1000
            if abs(scaled_proportion - round(scaled_proportion)) > 1e-9:
                raise ValueError(
                    "flex_age_proportion must have at most three decimal places"
                )
            if self.fixed_age_index is not None:
                raise ValueError(
                    "fixed_age_index cannot be used with flex_age_proportion"
                )

    @property
    def lockdown(self):
        return self.lockdown_type.value + (
            "ODipp"
            + (
                "1000"
                if self.omicron_dip_floor == 1
                else f"{round(self.omicron_dip_floor * 1000):03d}".rstrip("0") or "0"
            )
            if self.omicron_dip
            else ""
        )

    @property
    def option1(self):
        return (
            (str(self.start_date) if self.start_date is not None else "")
            + ("dedup" if self.deduplicate else "")
            + ("dpx" if self.exclude_duplicates else "")
            + ("cvx" if self.improved_covid_exclusion else "")
            + ("sac" if self.school_age_children else "")
            + ("bb" if self.beta_binomial_overdispersion else "")
            + ("clu" if self.vaccine_lookup_correction else "")
            + ("mty" if self.mistry_population else "")
            + ("mimm" if self.maternal_immunity else "")
            + ("wane" if self.twopart_waning_immunity else "")
            + ("dov" if self.disease_only_vax else "")
            + (
                "ximm" + str(self.cross_immunity_pathogen).lower()
                if self.cross_immunity_pathogen is not None
                else ""
            )
        )

    @property
    def option2(self):
        if self.flex_age_proportion is not None:
            digits = f"{round(self.flex_age_proportion * 1000):03d}".rstrip("0") or "0"
            age_option = f"flexagep{digits}"
        else:
            fixed_age = (
                f"fixage{self.fixed_age_index}"
                if self.fixed_age_index is not None
                else ""
            )
            age_option = (
                f"{fixed_age}maxagep{round(self.max_age_proportion * 1000):03d}"
            )
        return (
            (str(self.end_date) if self.end_date is not None else "")
            + age_option
            + ("nr" if not self.immunity_constraints else "")
        )

    def legacy_options(self):
        return self.pathogen.full_name, self.lockdown, self.option1, self.option2


@dataclass(frozen=True)
class FitSource:
    """Controls and chain selection for one fitted model."""

    controls: ControlParameters
    seed: int
    prune: int = 0
    betat: bool = False
    lhs: bool = False

    def __post_init__(self):
        if not isinstance(self.controls, ControlParameters):
            raise TypeError("controls must be a ControlParameters instance")
        if type(self.seed) is not int or type(self.prune) is not int or self.prune < 0:
            raise ValueError(
                "A fit source requires an integer seed and non-negative prune"
            )
        if type(self.betat) is not bool or type(self.lhs) is not bool:
            raise ValueError("betat and lhs must be booleans")


@dataclass(frozen=True)
class FitSourceSet:
    """Ordered fit sources; call validation methods for workflow-specific rules."""

    sources: tuple[FitSource, ...]

    def __post_init__(self):
        object.__setattr__(self, "sources", tuple(self.sources))
        if not self.sources or not all(
            isinstance(source, FitSource) for source in self.sources
        ):
            raise ValueError("A fit source set must contain at least one FitSource")

    def __iter__(self):
        return iter(self.sources)

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, index):
        return self.sources[index]

    def validate_shared(self, *fields_to_match):
        valid = {field.name for field in fields(ControlParameters)} | {
            "lockdown",
            "option1",
            "option2",
        }
        unknown = set(fields_to_match) - valid
        if unknown:
            raise ValueError(f"Unknown control fields: {sorted(unknown)}")
        first = self.sources[0].controls
        for field in fields_to_match:
            if any(
                getattr(source.controls, field) != getattr(first, field)
                for source in self.sources[1:]
            ):
                raise ValueError(f"Fit sources must share {field}")

    def validate_distinct_pathogens(self):
        names = [source.controls.pathogen for source in self.sources]
        if len(set(names)) != len(names):
            raise ValueError("Fit sources must have distinct pathogens")

    def select_pathogen(self, pathogen):
        selected = tuple(
            source for source in self.sources if source.controls.pathogen == pathogen
        )
        if not selected:
            raise ValueError(f"No sources match pathogen {pathogen}")
        return FitSourceSet(selected)

    def with_controls(self, **overrides):
        return FitSourceSet(
            tuple(
                replace(source, controls=replace(source.controls, **overrides))
                for source in self.sources
            )
        )


def _boolean(value):
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("expected True or False")


def _pathogen(value):
    try:
        return pathogens.TAXONOMY.parse(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _optional(value_type):
    def parse(value):
        return None if value.lower() == "none" else value_type(value)

    return parse


def add_control_arguments(parser, *, suppress_defaults=False):
    """Add named control options, displaying the dataclass defaults in --help."""
    defaults = ControlParameters()
    types = {
        "pathogen": _pathogen,
        "lockdown_type": Lockdown,
        "omicron_dip": _boolean,
        "omicron_dip_floor": _optional(float),
        "start_date": _optional(str),
        "end_date": _optional(str),
        "deduplicate": _boolean,
        "exclude_duplicates": _boolean,
        "improved_covid_exclusion": _boolean,
        "school_age_children": _boolean,
        "mistry_population": _boolean,
        "beta_binomial_overdispersion": _boolean,
        "maternal_immunity": _boolean,
        "twopart_waning_immunity": _boolean,
        "cross_immunity_pathogen": _optional(_pathogen),
        "vaccine_lookup_correction": _boolean,
        "disease_only_vax": _boolean,
        "max_age_proportion": float,
        "fixed_age_index": _optional(int),
        "flex_age_proportion": _optional(float),
        "immunity_constraints": _boolean,
    }
    group = parser.add_argument_group("model controls")
    for field in fields(ControlParameters):
        default = getattr(defaults, field.name)
        group.add_argument(
            "--" + field.name,
            type=types[field.name],
            default=argparse.SUPPRESS if suppress_defaults else default,
            help=(
                "default: source configuration"
                if suppress_defaults
                else "default: %(default)s"
            ),
        )


def controls_from_args(args):
    return ControlParameters(
        **{field.name: getattr(args, field.name) for field in fields(ControlParameters)}
    )


def load_analysis_sources(path, section, fit_set=None):
    """Load the section's default sources or a named set, inheriting section defaults."""
    with open(path, "rb") as file:
        config = tomllib.load(file)
    if section not in config:
        raise ValueError(f"Missing [{section}] in {path}")
    settings = config[section]
    if not isinstance(settings, dict):
        raise ValueError(f"[{section}] must be a table")
    defaults = settings.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError(f"[{section}.defaults] must be a table")
    if fit_set is not None:
        sets = settings.get("sets", {})
        if not isinstance(sets, dict) or fit_set not in sets:
            available = ", ".join(sorted(sets)) if isinstance(sets, dict) else ""
            raise ValueError(
                f"Unknown {section} fit set {fit_set!r}; available: {available or 'none'}"
            )
        settings = sets[fit_set]
        if not isinstance(settings, dict) or not isinstance(
            settings.get("defaults", {}), dict
        ):
            raise ValueError(f"Fit set {fit_set!r} must be a table with table defaults")
        defaults = {**defaults, **settings.get("defaults", {})}
    sources = settings.get("sources", [])
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"No sources specified in [{section}] in {path}")
    valid_fields = {field.name for field in fields(ControlParameters)}
    bool_fields = {
        "omicron_dip",
        "deduplicate",
        "exclude_duplicates",
        "improved_covid_exclusion",
        "school_age_children",
        "mistry_population",
        "beta_binomial_overdispersion",
        "vaccine_lookup_correction",
        "maternal_immunity",
        "twopart_waning_immunity",
        "immunity_constraints",
        "disease_only_vax",
    }
    result = []
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Each source must be a table")
        options = dict(defaults)
        options.update(source)
        if "pathogen" not in options:
            raise ValueError("Each source must specify a pathogen")
        seed = options.pop("seed", None)
        prune = options.pop("prune", None)
        betat = options.pop("betat", False)
        lhs = options.pop("lhs", False)
        if type(seed) is not int or type(prune) is not int or prune < 0:
            raise ValueError(
                "Each source requires an integer seed and non-negative prune"
            )
        unknown = set(options) - valid_fields
        if unknown:
            raise ValueError(f"Unknown control fields: {sorted(unknown)}")
        for field in bool_fields & options.keys():
            if type(options[field]) is not bool:
                raise ValueError(f"{field} must be a boolean")
        for field in {
            "omicron_dip_floor",
            "max_age_proportion",
            "flex_age_proportion",
        } & options.keys():
            if type(options[field]) not in (int, float):
                raise ValueError(f"{field} must be a number")
        if "fixed_age_index" in options and type(options["fixed_age_index"]) is not int:
            raise ValueError("fixed_age_index must be an integer")
        for field in ("pathogen", "cross_immunity_pathogen"):
            if field in options:
                if not isinstance(options[field], str):
                    raise ValueError(f"{field} must be a pathogen name")
                options[field] = pathogens.TAXONOMY.parse(options[field])
        if (
            "vaccine_lookup_correction" in options
            and type(options["vaccine_lookup_correction"]) is not bool
        ):
            raise ValueError("vaccine_lookup_correction must be a boolean")
        if "lockdown_type" in options:
            options["lockdown_type"] = Lockdown(options["lockdown_type"])
        result.append(
            FitSource(ControlParameters(**options), seed, prune, betat=betat, lhs=lhs)
        )
    return FitSourceSet(tuple(result))
