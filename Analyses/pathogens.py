"""Creation of pathogen taxonomy and objects."""

from __future__ import annotations


class Pathogen(str):
    """
    Represents a pathogen as a string (short code name), and can find aliases and taxonomic parents.
    Includes a __contains__ method that can match the full name and any Pathogen string in the lineage.
    """

    parent: Pathogen | None
    full_name: str
    nice_name: str
    short_name: str
    aliases: tuple[str, ...]

    def __new__(
        cls,
        code: str,
        full_name: str,
        parent: Pathogen | None = None,
        *,
        nice_name: str | None = None,
        short_name: str | None = None,
        aliases: tuple[str, ...] = (),
    ):
        instance = super().__new__(cls, code)
        instance.full_name = full_name
        instance.aliases = aliases
        instance.parent = parent
        instance.nice_name = nice_name if nice_name is not None else full_name
        instance.short_name = short_name if short_name is not None else code
        return instance

    @property
    def all_names(self) -> tuple[str, ...]:
        """All unique string labels associated with this specific node."""
        return tuple(
            dict.fromkeys(
                (
                    str(self),
                    self.full_name,
                    self.nice_name,
                    self.short_name,
                    *self.aliases,
                )
            )
        )

    @property
    def ancestors(self) -> tuple[Pathogen, ...]:
        """All ancestor nodes in the taxonomic hierarchy, from immediate parent up to the root."""
        chain = []
        current = self.parent
        while current is not None:
            chain.append(current)
            current = current.parent
        return tuple(chain)

    @property
    def lineage(self) -> tuple[Pathogen, ...]:
        return (self,) + self.ancestors

    def is_a(self, other: Pathogen) -> bool:
        return other in self.lineage

    def could_be(self, other: Pathogen) -> bool:
        return self.is_a(other) or other.is_a(self)

    def __contains__(self, item: object) -> bool:
        """Check if the item is in the lineage or matches any name in the lineage."""
        if isinstance(item, Pathogen):
            return item in self.lineage
        if isinstance(item, str):
            names = (name for node in self.lineage for name in node.all_names)
            return any(item in name for name in names)
        return False

    def __repr__(self) -> str:
        return f"{self.nice_name!r}"


class PathogenTaxonomy:
    def __init__(self, nodes: list[Pathogen]) -> None:
        self.nodes = tuple(nodes)
        self._lookup: dict[str, Pathogen] = {}
        for node in nodes:
            for label in node.all_names:
                if label in self._lookup and self._lookup[label] is not node:
                    raise ValueError(
                        f"Alias collision on {label!r}: {self._lookup[label]} vs {node}"
                    )
                self._lookup[label] = node

    def get(self, label: str, default: Pathogen | None = None) -> Pathogen | None:
        return self._lookup.get(label, default)

    def parse(self, label: str) -> Pathogen:
        result = self.get(label)
        if result is None:
            raise ValueError(f"Unknown pathogen label: {label!r}")
        return result


# Top-level groupings
PATHOGEN = Pathogen("PATHOGEN", "Pathogen")
VIRUS = Pathogen("VIRUS", "Virus", parent=PATHOGEN)
BACTERIA = Pathogen("BACTERIA", "Bacteria", parent=PATHOGEN)

# Bacteria
BP = Pathogen(
    "BP",
    "Bpertussis",
    parent=BACTERIA,
    nice_name="B. pertussis",
    short_name="Bp",
    aliases=("BORDETELLA PERTUSSIS", "Pertussis"),
)
CP = Pathogen(
    "CP",
    "Cpneumoniae",
    parent=BACTERIA,
    nice_name="C. pneumoniae",
    short_name="Cp",
    aliases=("CHLAMYDOPHILA PNEUMONIAE", "C.pneumoniae", "chlamydia"),
)
MP = Pathogen(
    "MP",
    "Mpneumoniae",
    parent=BACTERIA,
    nice_name="M. pneumoniae",
    short_name="Mp",
    aliases=("MYCOPLASMA PNEUMONIAE", "M.pneumoniae", "mycoplasma"),
)

# Influenza
FLU = Pathogen(
    "FLU",
    "Influenza",
    parent=VIRUS,
    short_name="Flu",
    aliases=(
        "INFLUENZA VIRUS",
        "INFLUENZA VIRUS A+B",
    ),
)
IAV = Pathogen(
    "IAV",
    "InfluenzaA",
    parent=FLU,
    nice_name="Influenza A",
    aliases=("INFLUENZA A", "INFLUENZA VIRUS A", "INFLUENZA A VIRUS", "fluA"),
)
H1 = Pathogen(
    "H1",
    "InfluenzaAH1",
    parent=IAV,
    nice_name="Influenza A H1",
    short_name="IAVH1",
    aliases=("INFLUENZA A VIRUS SUBTYPE H1", "fluA_H1"),
)
H1N1 = Pathogen(
    "H1N1",
    "InfluenzaAH1N1",
    parent=H1,
    nice_name="Influenza A H1N1",
    short_name="IAV H1N1",
)
H1N1_09 = Pathogen(
    "H1N1_09",
    "InfluenzaAH1N12009",
    parent=H1N1,
    nice_name="Influenza A H1N1 2009",
    short_name="IAV H1N1 '09",
    aliases=("INFLUENZA A H1N1 2009", "fluA_h1n1"),
)
H3 = Pathogen(
    "H3",
    "InfluenzaAH3",
    parent=IAV,
    nice_name="Influenza A H3",
    short_name="IAV H3",
    aliases=("INFLUENZA A VIRUS SUBTYPE/HEMAGGLUTININ H3", "fluA_H3"),
)
IBV = Pathogen(
    "IBV",
    "InfluenzaB",
    parent=FLU,
    nice_name="Influenza B",
    aliases=("INFLUENZA B", "INFLUENZA B VIRUS", "INFLUENZA VIRUS B", "fluB"),
)

# RSV
RSV = Pathogen("RSV", "RSV", parent=VIRUS, aliases=("RESPIRATORY SYNCYTIAL VIRUS",))
RSVA = Pathogen(
    "RSVA",
    "RSVA",
    parent=RSV,
    nice_name="RSV A",
    aliases=("RESPIRATORY SYNCYTIAL VIRUS SUBTYPE A", "rsvA"),
)
RSVB = Pathogen(
    "RSVB",
    "RSVB",
    parent=RSV,
    nice_name="RSV B",
    aliases=("RESPIRATORY SYNCYTIAL VIRUS SUBTYPE B", "rsvB"),
)

# Coronaviruses
COV = Pathogen("COV", "Coronavirus", parent=VIRUS, short_name="CoV")
SARS2 = Pathogen(
    "SARS2",
    "SARS-CoV-2",
    parent=COV,
    aliases=("SARS-COV-2 (COVID-19)", "covid"),
)
HCOV = Pathogen(
    "HCOV",
    "hCoV",
    parent=COV,
    nice_name="Seasonal Coronavirus",
    short_name="hCoV",
    aliases=("HUMAN CORONAVIRUS 229E, HKU1, NL63 + OC43", "coronavirus"),
)
HCOV_229E = Pathogen(
    "HCOV_229E",
    "hCoV229E",
    parent=HCOV,
    nice_name="hCoV 229E",
    short_name="hCoV 229E",
    aliases=("HUMAN CORONAVIRUS 229E",),
)
HCOV_HKU1 = Pathogen(
    "HCOV_HKU1",
    "hCoVHKU1",
    parent=HCOV,
    nice_name="hCoV HKU1",
    short_name="hCoV HKU1",
    aliases=("HUMAN CORONAVIRUS HKU1",),
)
HCOV_NL63 = Pathogen(
    "HCOV_NL63",
    "hCoVNL63",
    parent=HCOV,
    nice_name="hCoV NL63",
    short_name="hCoV NL63",
    aliases=("HUMAN CORONAVIRUS NL63",),
)
HCOV_OC43 = Pathogen(
    "HCOV_OC43",
    "hCoVOC43",
    parent=HCOV,
    nice_name="hCoV OC43",
    short_name="hCoV OC43",
    aliases=("HUMAN CORONAVIRUS OC43",),
)

# Parainfluenza
PIV = Pathogen("PIV", "Parainfluenza", parent=VIRUS)
PIV1 = Pathogen(
    "PIV1",
    "Parainfluenza1",
    parent=PIV,
    nice_name="Parainfluenza 1",
    aliases=("PARAINFLUENZA VIRUS 1", "paraflu1"),
)
PIV2 = Pathogen(
    "PIV2",
    "Parainfluenza2",
    parent=PIV,
    nice_name="Parainfluenza 2",
    aliases=("PARAINFLUENZA VIRUS 2", "paraflu2"),
)
PIV3 = Pathogen(
    "PIV3",
    "Parainfluenza3",
    parent=PIV,
    nice_name="Parainfluenza 3",
    aliases=("PARAINFLUENZA VIRUS 3", "paraflu3"),
)
PIV4 = Pathogen(
    "PIV4",
    "Parainfluenza4",
    parent=PIV,
    nice_name="Parainfluenza 4",
    aliases=("PARAINFLUENZA VIRUS 4", "paraflu4"),
)

# Picornaviruses (Enterovirus / Rhinovirus)
EV = Pathogen(
    "EV",
    "Enterovirus-Rhinovirus",
    parent=VIRUS,
    nice_name="Enterovirus/Rhinovirus",
    aliases=("ENTEROVIRUS", "ENTEROVIRUS/RHINOVIRUS", "Enterovirus", "enterovirus"),
)
HRV = Pathogen(
    "HRV",
    "Rhinovirus",
    parent=EV,
    nice_name="Rhinovirus",
    short_name="hRV",
    aliases=("RHINOVIRUS",),
)

# Other respiratory / enteric viruses
ADV = Pathogen(
    "ADV",
    "Adenovirus",
    parent=VIRUS,
    short_name="AdV",
    aliases=("ADENOVIRUS", "adenovirus"),
)
MPV = Pathogen(
    "MPV",
    "Metapneumovirus",
    parent=VIRUS,
    short_name="hMPV",
    aliases=("HUMAN METAPNEUMOVIRUS VIRUS", "hmpv"),
)
RV = Pathogen(
    "RV", "Rotavirus", parent=VIRUS, nice_name="Rotavirus", aliases=("ROTAVIRUS",)
)


def collect_module_pathogens(module_globals: dict[str, object]) -> list[Pathogen]:
    """Collect all Pathogen instances defined in the module globals."""
    nodes: list[Pathogen] = []
    for var_name, obj in module_globals.items():
        if isinstance(obj, Pathogen):
            if var_name != str(obj):
                raise ValueError(
                    f"Pathogen variable {var_name!r} has mismatched code {str(obj)!r}"
                )
            nodes.append(obj)
    return nodes


TAXONOMY = PathogenTaxonomy(collect_module_pathogens(globals()))
