from dataclasses import dataclass
from typing import List, Dict


@dataclass
class FieldConnection:
    source_field: str
    target_field: str
    concept: str
    strength: str  # e.g., DIRECT, CONJECTURED, CONCEPTUAL
    reference: str = ""


class InterdisciplinaryGraph:
    CONNECTIONS: List[FieldConnection] = [
        FieldConnection("NCCSSO", "Topos Theory", "Sheaf-based observables", "DIRECT", "Isham & Döring"),
        FieldConnection("NCCSSO", "Noncommutative Geometry", "Spectral action", "DIRECT", "Connes & Chamseddine"),
        FieldConnection("NCCSSO", "Loop Quantum Gravity", "Constraint algebra", "DIRECT", "Thiemann"),
        FieldConnection("NCCSSO", "IUT", "Conjectural arithmetic analogs", "CONJECTURED", "Mochizuki"),
        FieldConnection("NCCSSO", "Persistent Homology", "Refinement filtration", "CONCEPTUAL", "Carlsson"),
    ]

    @classmethod
    def connections_from(cls, field: str):
        return [c for c in cls.CONNECTIONS if c.source_field == field]

    @classmethod
    def connections_to(cls, field: str):
        return [c for c in cls.CONNECTIONS if c.target_field == field]

    @classmethod
    def fields(cls):
        s = set()
        for c in cls.CONNECTIONS:
            s.add(c.source_field)
            s.add(c.target_field)
        return sorted(list(s))


__all__ = ["FieldConnection", "InterdisciplinaryGraph"]
