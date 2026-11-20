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
    surface_profiles: dict[str, EntitySurfaceProfile]
    active_ddi_nodes: set[str]

    @classmethod
    def from_buffer(cls, buffer: KnowledgeBuffer) -> PositiveDDIFetcher:
        """Initialize PositiveDDIFetcher from loaded KnowledgeBuffer."""
        adj: dict[str, set[str]] = {}
        active_ddi_nodes: set[str] = set()

        def _root_in(cui: str) -> str:
            return buffer.pin_to_in_rxcui.get(cui, cui)

        for u, v in buffer.ddi_loader.keys():
            active_ddi_nodes.add(u)
            active_ddi_nodes.add(v)
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

        # Build surface profiles for every active DDI node
        surface_profiles: dict[str, EntitySurfaceProfile] = {}
        for u in active_ddi_nodes:
            substance_concept = buffer.rxcui_to_substance_concept.get(u)

            tty = substance_concept.tty if substance_concept is not None else "IN"
            canonical_name = (
                substance_concept.name if substance_concept is not None else ""
            )
            root_cui = _root_in(u)

            if tty == "IN":
                brands = tuple(buffer.brand_ref_concept.get(u, []))
                products = tuple(buffer.product_ref_concept.get(u, []))
                active_pin_names = {
                    buffer.rxcui_to_substance_concept[p].name.lower()
                    for p in buffer.in_to_pin_rxcuis.get(u, [])
                    if p in active_ddi_nodes and p in buffer.rxcui_to_substance_concept
                }
                precise_ingredients = tuple(
                    p
                    for p in buffer.precise_ref_concept.get(u, [])
                    if p.lower() not in active_pin_names
                )
                synonyms = tuple(buffer.synonym_ref_concept.get(u, []))
            else:  # PIN node
                # PIN-specific brands only; no fallback to parent IN brands to prevent brand leakage
                brands = tuple(buffer.brand_ref_concept.get(u, []))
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
            surface_profiles=surface_profiles,
            active_ddi_nodes=active_ddi_nodes,
        )

    def root_in(self, cui: str) -> str:
        """Return canonical root IN RxCUI for given substance."""
        return self.buffer.pin_to_in_rxcui.get(cui, cui)

    def _effective_lookup_cui(self, cui: str) -> str:
        """Return canonical lookup CUI for DDI resolution.

        Active DDI nodes (all 1,554 INs and 52 PINs in DDInter 2.0)
        always resolve strictly to themselves (never projected to parent IN).
        Non-active entities (Brands, Products, non-active salt PINs)
        resolve to parent IN.
        """
        if cui in self.active_ddi_nodes:
            return cui
        return self.root_in(cui)

    def get_ddi(self, u: str, v: str) -> list[CategorySeverity]:
        """Fetch interaction facts between substance u and v.

        1. Exact match first (IN-IN, IN-PIN, PIN-PIN).
        2. Non-active entity resolution (e.g. Brand/Product or non-active PIN)
           to parent IN. Active PIN nodes are strictly isolated and never projected.
        """
        if u == v:
            return []

        pair_key = (min(u, v), max(u, v))
        if pair_key in self.buffer.ddi_loader:
            return self.buffer.ddi_loader[pair_key]

        eu = self._effective_lookup_cui(u)
        ev = self._effective_lookup_cui(v)
        if eu != ev and (eu != u or ev != v):
            resolved_pair = (min(eu, ev), max(eu, ev))
            if resolved_pair in self.buffer.ddi_loader:
                return self.buffer.ddi_loader[resolved_pair]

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
        if tty == "IN":
            active_pin_names = {
                self.buffer.rxcui_to_substance_concept[p].name.lower()
                for p in self.buffer.in_to_pin_rxcuis.get(u, [])
                if p in self.active_ddi_nodes and p in self.buffer.rxcui_to_substance_concept
            }
            pin_names = tuple(
                p
                for p in self.buffer.precise_ref_concept.get(u, [])
                if p.lower() not in active_pin_names
            )
        else:
            pin_names = ()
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
