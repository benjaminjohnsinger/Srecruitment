"""
Control parameters for constructing and selecting model parameters.
"""

from dataclasses import dataclass
from enum import StrEnum
import pathogens


class Lockdown(StrEnum):
    DEFAULT = "Default"
    FLEXSTEPWISE = "FlexStepwise"
    EXPONENTIAL = "Exponential"


@dataclass
class ControlParameters:
    pathogen: pathogens.Pathogen = pathogens.RSV

    lockdown_type: Lockdown = Lockdown.EXPONENTIAL
    omicron_dip: bool = True
    omicron_dip_proportion: float | None = 0.25
    omicron_dip_fixed_strength: float | None = None

    deduplicate: bool = True
    improved_covid_exclusion: bool = True
    school_age_children: bool = True
    mistry_population: bool = True
    beta_binomial_overdispersion: bool = True
    maternal_immunity: bool = False
    twopart_waning_immunity: bool = False

    max_age_proportion: float = 0.028
    fixed_age_index: int | None = None
    flex_age_proportion: float | None = None
    flu_constraints: bool = False

    def __post_init__(self):
        if self.omicron_dip and (
            (self.omicron_dip_proportion is None)
            and (self.omicron_dip_fixed_strength is None)
        ):
            raise ValueError(
                "omicron_dip_proportion or omicron_dip_fixed_strength must be specified if omicron_dip is True"
            )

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
        return (
            self.lockdown_type.value
            + ("ODip" if self.omicron_dip else "")
            + (
                "p" + str(int(self.omicron_dip_proportion * 100))
                if self.omicron_dip_proportion is not None
                else ""
            )
        )

    @property
    def option1(self):
        return (
            ("dedup" if self.deduplicate else "")
            + ("cvx" if self.improved_covid_exclusion else "")
            + ("sac" if self.school_age_children else "")
            + ("mty" if self.mistry_population else "")
            + ("bb" if self.beta_binomial_overdispersion else "")
            + ("mimm" if self.maternal_immunity else "")
            + ("wane" if self.twopart_waning_immunity else "")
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
        return age_option + ("nr" if not self.flu_constraints else "")
