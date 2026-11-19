from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import (
    CategorySeverity,
    EntitySurfaceProfile,
    SubstanceTTY,
)


@dataclass(frozen=True, slots=True)
class PositiveDDIFetcher:
    buffer: KnowledgeBuffer
    adj: dict[str, set[str]]
    projected_root_ddi_pairs: set[tuple[str, str]]
    surface_profiles: dict[str, EntitySurfaceProfile]
    active_ddi_nodes: set[str]

    @classmethod
    def from_buffer(cls, buffer: KnowledgeBuffer) -> PositiveDDIFetcher:
        """Initialize PositiveDDIFetcher from loaded KnowledgeBuffer."""
        adj: dict[str, set[str]] = {}
        projected_root_ddi_pairs: set[tuple[str, str]] = set()
        active_ddi_nodes: set[str] = set()

        def _root_in(cui: str) -> str:
            return buffer.pin_to_in_rxcui.get(cui, cui)

        for u, v in buffer.ddi_loader.keys():
            active_ddi_nodes.add(u)
            active_ddi_nodes.add(v)
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

            ru, rv = _root_in(u), _root_in(v)
            if ru != rv:
                root_key = (min(ru, rv), max(ru, rv))
                projected_root_ddi_pairs.add(root_key)

        # Build surface profiles for every active DDI node
        surface_profiles: dict[str, EntitySurfaceProfile] = {}
        for u in active_ddi_nodes:
            substance_concept = buffer.rxcui_to_substance_concept.get(u)

            tty = substance_concept.tty if substance_concept is not None else "IN"
            canonical_name = (
                substance_concept.tty if substance_concept is not None else ""
            )
            root_cui = _root_in(u)

            if tty == "IN":
                brands = tuple(buffer.brand_ref_concept.get(u, []))
                products = tuple(buffer.product_ref_concept.get(u, []))
                precise_ingredients = tuple(buffer.precise_ref_concept.get(u, []))
                synonyms = tuple(buffer.synonym_ref_concept.get(u, []))
            else:  # PIN node
                # PIN-specific brands first; safe fallback to parent IN if no brand and parent has no conflicting sibling PIN
                direct_brands = buffer.brand_ref_concept.get(u, [])
                if direct_brands:
                    brands = tuple(direct_brands)
                else:
                    # check if parent IN has sibling PIN in active_ddi_nodes
                    sibling_pins = [
                        p
                        for p in buffer.in_to_pin_rxcuis.get(root_cui, [])
                        if p in active_ddi_nodes
                    ]
                    if len(sibling_pins) <= 1:
                        brands = tuple(buffer.brand_ref_concept.get(root_cui, []))
                    else:
                        brands = ()

                products = tuple(buffer.product_ref_concept.get(u, []))
                precise_ingredients = ()
                synonyms = tuple(buffer.synonym_ref_concept.get(u, []))

            surface_profiles[u] = EntitySurfaceProfile(
                rxcui=u,
                canonical_name=canonical_name,
                tty=tty,
                root_in_rxcui=root_cui,
                brands=brands,
                products=products,
                precise_ingredients=precise_ingredients,
                synonyms=synonyms,
            )

        return cls(
            buffer=buffer,
            adj=adj,
            projected_root_ddi_pairs=projected_root_ddi_pairs,
            surface_profiles=surface_profiles,
            active_ddi_nodes=active_ddi_nodes,
        )

    def root_in(self, cui: str) -> str:
        """Return canonical root IN RxCUI for given substance."""
        return self.buffer.pin_to_in_rxcui.get(cui, cui)

    def get_ddi(self, u: str, v: str) -> list[CategorySeverity]:
        """Fetch interaction facts between substance u and v.

        1. Exact match first (IN-IN, IN-PIN, PIN-PIN).
        2. IN-PIN family cross-resolution fallback via parent IN if no conflict.
        """
        if u == v:
            return []

        pair_key = (min(u, v), max(u, v))
        if pair_key in self.buffer.ddi_loader:
            return self.buffer.ddi_loader[pair_key]

        # IN-PIN cross-resolution fallback
        ru, rv = self.root_in(u), self.root_in(v)
        if ru != rv:
            root_pair = (min(ru, rv), max(ru, rv))
            if root_pair in self.buffer.ddi_loader:
                return self.buffer.ddi_loader[root_pair]

        return []

    def get_pair_type(self, u: str, v: str) -> Literal["IN-IN", "IN-PIN", "PIN-PIN"]:
        """Return substance pair topology type."""
        concept_u = self.buffer.rxcui_to_substance_concept.get(u)
        concept_v = self.buffer.rxcui_to_substance_concept.get(v)

        tty_u = concept_u.tty if concept_u is not None else "IN"
        tty_v = concept_v.tty if concept_v is not None else "IN"
        if tty_u == "IN" and tty_v == "IN":
            return "IN-IN"
        if tty_u == "PIN" and tty_v == "PIN":
            return "PIN-PIN"
        return "IN-PIN"

    def iter_edges(self, require_rich_surface: bool = False) -> list[tuple[str, str]]:
        """Iterate over all active DDI pairs, optionally filtering to rich surface forms."""
        edges = sorted(self.buffer.ddi_loader.keys())
        if not require_rich_surface:
            return edges

        rich_edges: list[tuple[str, str]] = []
        for u, v in edges:
            prof_u = self.surface_profiles.get(u)
            prof_v = self.surface_profiles.get(v)
            if (
                prof_u
                and prof_v
                and prof_u.has_non_canonical
                and prof_v.has_non_canonical
            ):
                rich_edges.append((u, v))
        return rich_edges

    def neighbors(self, u: str) -> set[str]:
        """Return set of interacting neighbors for node u."""
        return self.adj.get(u, set())

    def degree(self, u: str) -> int:
        """Return degree of node u in DDI graph."""
        return len(self.adj.get(u, set()))

    def get_surface_profile(self, u: str) -> EntitySurfaceProfile:
        """Return surface form profile for substance u."""
        if u in self.surface_profiles:
            return self.surface_profiles[u]
        # Fallback profile for in-vocab nodes not in DDI graph
        concept = self.buffer.rxcui_to_substance_concept.get(u)

        tty = concept.tty if concept is not None else "IN"
        canonical_name = concept.name if concept is not None else ""
        root_cui = self.root_in(u)
        brands = tuple(self.buffer.brand_ref_concept.get(u, []))
        products = tuple(self.buffer.product_ref_concept.get(u, []))
        pin_names = (
            tuple(self.buffer.precise_ref_concept.get(u, [])) if tty == "IN" else ()
        )
        syns = tuple(self.buffer.synonym_ref_concept.get(u, []))
        return EntitySurfaceProfile(
            rxcui=u,
            canonical_name=canonical_name,
            tty=tty,
            root_in_rxcui=root_cui,
            brands=brands,
            products=products,
            precise_ingredients=pin_names,
            synonyms=syns,
        )
