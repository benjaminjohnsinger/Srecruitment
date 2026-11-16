from enum import StrEnum


class V(StrEnum):
    IA = "InfluenzaA"
    H1 = "InfluenzaAH1N1"
    H3 = "InfluenzaAH3N2"
    IB = "InfluenzaB"
    RS = "RSV"
    RA = "RSVA"
    RB = "RSVB"
    MP = "Metapneumovirus"
    PI = "Parainfluenza"
    P1 = "Parainfluenza1"
    P2 = "Parainfluenza2"
    P3 = "Parainfluenza3"
    P4 = "Parainfluenza4"
    AD = "Adenovirus"
    EN = "Enterovirus"
    RH = "Rhinovirus"
    ER = "EnterovirusRhinovirus"
    CO = "SARS-CoV-2"
    RO = "Rotavirus"
    HC = "HumanCoronavirus"

class LockdownShape(StrEnum):
    DEFAULT = "Default"
    FLEXSTEPWISE = "FlexStepwise"
    EXPONENTIAL = "Exponential"

class LockdownModifier(StrEnum):
    NONE = "None"
    ODIP = "ODip"

# Returns TRUE.
print("Influenza" in V.IA)

from dataclasses import dataclass, field


@dataclass
class ParamSettings:
    virus: V
    lockdown_shape: LockdownShape
    lockdown_modifier: LockdownModifier = LockdownModifier.NONE
    lockdown_parameters: dict[str, float] = field(default_factory=dict)

my_settings = ParamSettings(
    virus=V.IA,
    lockdown_shape=LockdownShape.EXPONENTIAL,
    lockdown_modifier=LockdownModifier.ODIP,
    lockdown_parameters={"ODip": 0.25}
)

# Returns TRUE.
print("Exponential" in my_settings.lockdown_shape)
print(my_settings.virus == V.IA)

match my_settings.lockdown_shape:
    case LockdownShape.DEFAULT:
        print("Default lockdown shape")
    case LockdownShape.FLEXSTEPWISE:
        print("FlexStepwise lockdown shape")
    case LockdownShape.EXPONENTIAL:
        print("Exponential lockdown shape")