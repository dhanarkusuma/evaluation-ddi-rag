from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from evaluation_ddi_rag.document_linker.surface_index import SurfaceLinkingIndex
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.qa_builder.models import GroundTruthInteraction

_PAREN_OR_BRACKET_RE = re.compile(r"[\(\[]([^\)\]]+)[\)\]]")


@dataclass(frozen=True, slots=True)
class PairAlignmentResult:
    """One-to-one alignment between predicted/retrieved pairs and ground-truth interactions."""

    matched_pairs: tuple[tuple[int, int], ...]
    unmatched_pred_indices: tuple[int, ...]
    unmatched_gt_indices: tuple[int, ...]


class DrugNormalizer:
    """Canonical drug-name / RxCUI resolver and `IN -> PIN` inheritance-aware pair matcher.

    Enforces:
        - Order invariance: `(Warfarin, Aspirin) == (Aspirin, Warfarin)`.
        - Rule 1 / Rule 2 downward `IN -> PIN` inheritance: a candidate pair matches a
          `GroundTruthInteraction` iff it equals `sampled_rxcuis` OR one of its valid
          `resolved_ddi_rxcuis`.
        - Strictly zero upward `PIN -> IN` projection: an explicit `PIN` ground-truth
          record (`IN-PIN-EXPLICIT` / `PIN-PIN-EXPLICIT`) never accepts a parent `IN`
          substitution on the `PIN` side.
    """

    def __init__(
        self,
        ddi_fetcher: DDIFetcher,
        surface_index: SurfaceLinkingIndex | None = None,
    ) -> None:
        self.fetcher = ddi_fetcher
        self.buffer = ddi_fetcher.buffer
        self.surface_index = surface_index

        # _brand_lookup: {key: brand_name, value: rxcui ingredient}
        self._brand_lookup: dict[str, str] = {}

        # _product_lookup: {key: product_name, value: rxcui ingredinet/pin}
        self._product_lookup: dict[str, str] = {}
        self._build_surface_tables()

    def _build_surface_tables(self) -> None:
        for rxcui, brands in self.buffer.brand_ref_concept.items():
            concept = self.buffer.rxcui_to_substance_concept.get(rxcui)
            tty = concept.tty if concept is not None else "IN"
            for br in brands:
                if not self.buffer.is_single_ingredient_brand(br):
                    continue
                key = br.strip().lower()
                if not key:
                    continue
                target_cui = rxcui
                if tty == "IN" and self.surface_index is not None:
                    pins = self.surface_index.get_pins_for_surface("Brand", br)
                    child_pins = set(self.fetcher.get_child_pins(rxcui))
                    narrow = [p for p in pins if p in child_pins]
                    if len(narrow) == 1:
                        target_cui = narrow[0]
                if tty == "IN":
                    self._brand_lookup.setdefault(key, target_cui)
                else:
                    self._brand_lookup.setdefault(key, target_cui)

        for rxcui, prods in self.buffer.product_ref_concept.items():
            concept = self.buffer.rxcui_to_substance_concept.get(rxcui)
            tty = concept.tty if concept is not None else "IN"
            for pr in prods:
                if " / " in pr:
                    continue
                key = pr.strip().lower()
                if not key:
                    continue
                target_cui = rxcui
                if tty == "IN" and self.surface_index is not None:
                    pins = self.surface_index.get_pins_for_surface("Product", pr)
                    child_pins = set(self.fetcher.get_child_pins(rxcui))
                    narrow = [p for p in pins if p in child_pins]
                    if len(narrow) == 1:
                        target_cui = narrow[0]
                self._product_lookup.setdefault(key, target_cui)

    def _lookup_token(self, token: str) -> str | None:
        clean = token.strip()
        if not clean:
            return None

        for prefix in ("RXNORM-", "ING-", "PIN-", "rxnorm-", "ing-", "pin-"):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :].strip()
                break

        if clean in self.buffer.substance_loader:
            return clean

        low = clean.lower()
        return (
            self.buffer.rxcui_substance_resolver.get(low)
            or self.buffer.synonym_ref_loader.get(low)
            or self._brand_lookup.get(low)
            or self._product_lookup.get(low)
        )

    def resolve_drug(self, raw: str) -> str | None:
        """Resolve a predicted drug string or RxCUI into a canonical substance RxCUI.

        Handles direct canonical names, RxCUIs, synonyms, single-ingredient brands/products,
        and annotated LLM strings such as `'Coumadin (warfarin)'` or `'warfarin [11289]'`.
        """
        direct = self._lookup_token(raw)
        if direct is not None:
            return direct
        # Check inner parenthetical/bracketed tokens first (often canonical name or RxCUI)
        for match in _PAREN_OR_BRACKET_RE.finditer(raw):
            inner_cui = self._lookup_token(match.group(1))
            if inner_cui is not None:
                return inner_cui

        # Check prefix before first '(' or '['
        stripped_head = _PAREN_OR_BRACKET_RE.sub("", raw).strip()
        if stripped_head and stripped_head != raw.strip():
            return self._lookup_token(stripped_head)

        return None

    def normalize_pair(self, drug_a: str, drug_b: str) -> tuple[str, str] | None:
        """Resolve two drug strings/RxCUIs into a canonical sorted `(min_cui, max_cui)` tuple."""
        cui_a = self.resolve_drug(drug_a)
        cui_b = self.resolve_drug(drug_b)
        if cui_a is None or cui_b is None or cui_a == cui_b:
            return None
        if self.fetcher.root_in(cui_a) == self.fetcher.root_in(cui_b):
            return None
        return (cui_a, cui_b) if cui_a < cui_b else (cui_b, cui_a)

    def _resolve_ddi_keys(
        self, rxcui_a: str, rxcui_b: str
    ) -> tuple[tuple[str, str], ...] | None:
        """Resolve `(rxcui_a, rxcui_b)` via Rule 1 / Rule 2A / Rule 2B downward inheritance."""
        if rxcui_a == rxcui_b:
            return None

        a, b = (rxcui_a, rxcui_b) if rxcui_a < rxcui_b else (rxcui_b, rxcui_a)
        ddi_loader = self.buffer.ddi_loader
        if (a, b) in ddi_loader:
            return ((a, b),)

        root_a = self.fetcher.root_in(a)
        root_b = self.fetcher.root_in(b)
        if root_a == root_b:
            return None

        single_candidates: list[tuple[str, str]] = []
        if root_b != b:
            single_candidates.append((min(a, root_b), max(a, root_b)))
        if root_a != a:
            single_candidates.append((min(root_a, b), max(root_a, b)))

        matched_single = sorted({key for key in single_candidates if key in ddi_loader})
        if matched_single:
            return tuple(matched_single)

        if root_a != a and root_b != b:
            both_key = (min(root_a, root_b), max(root_a, root_b))
            if both_key in ddi_loader:
                return (both_key,)

        return None

    def matches_ground_truth(
        self,
        candidate_pair: Iterable[str],
        gt: GroundTruthInteraction,
    ) -> bool:
        """Return `True` iff `candidate_pair` matches `gt` under Rule 1 / Rule 2 inheritance.

        Accepts:
            1. Exact match on `gt.sampled_rxcuis` or `gt.effective_rxcuis`
            2. Match on any `gt.resolved_ddi_rxcuis` key
            3. Surface-narrowed `(PIN/IN, PIN/IN)` lattice combinations for
               `IN-PIN-INHERITED` and `PIN-PIN-INHERITED`
            4. Inherited-side only `(PIN_explicit, {PIN_inherited, IN_inherited})` for
               `PIN-PIN-INHERITED-PARTIAL`
        Strictly rejects upward `PIN -> IN` projection on `IN-IN`, `IN-PIN-EXPLICIT`,
        `PIN-PIN-EXPLICIT`, and the explicit `PIN` side of `PIN-PIN-INHERITED-PARTIAL`.
        """
        items = [str(x).strip() for x in candidate_pair if str(x).strip()]
        if len(items) != 2:
            return False
        resolved_a = self.resolve_drug(items[0]) or items[0]
        resolved_b = self.resolve_drug(items[1]) or items[1]
        cand_set = frozenset((resolved_a, resolved_b))
        if len(cand_set) != 2:
            return False

        # 1. Direct match against sampled_rxcuis, effective_rxcuis, or resolved_ddi_rxcuis
        if cand_set == frozenset(gt.sampled_rxcuis):
            return True
        if gt.effective_rxcuis is not None and cand_set == frozenset(
            gt.effective_rxcuis
        ):
            return True
        if any(cand_set == frozenset(res_key) for res_key in gt.resolved_ddi_rxcuis):
            return True

        # 2. Strict Rule 1 guard: explicit records NEVER allow upward PIN -> IN projection
        if gt.resolution_type in ("IN-IN", "IN-PIN-EXPLICIT", "PIN-PIN-EXPLICIT"):
            return False

        # 3. Full downward inheritance lattice (IN-PIN-INHERITED, PIN-PIN-INHERITED)
        if gt.resolution_type in ("IN-PIN-INHERITED", "PIN-PIN-INHERITED"):
            if gt.effective_rxcuis is not None:
                eff_a, eff_b = gt.effective_rxcuis
                admissible = {
                    frozenset((x, y))
                    for x in (eff_a, self.fetcher.root_in(eff_a))
                    for y in (eff_b, self.fetcher.root_in(eff_b))
                    if x != y
                }
                return cand_set in admissible

            cand_keys = self._resolve_ddi_keys(resolved_a, resolved_b)
            if cand_keys is None:
                return False
            return set(cand_keys).issubset(set(gt.resolved_ddi_rxcuis))

        # 4. Partial inheritance guard (PIN-PIN-INHERITED-PARTIAL):
        #    Keep the explicit PIN endpoint fixed; allow {PIN, root_IN} only on the inherited side.
        if gt.resolution_type == "PIN-PIN-INHERITED-PARTIAL":
            if gt.effective_rxcuis is not None:
                eff_a, eff_b = gt.effective_rxcuis
                eff_by_root = {
                    self.fetcher.root_in(eff_a): eff_a,
                    self.fetcher.root_in(eff_b): eff_b,
                }
                for r_a, r_b in gt.resolved_ddi_rxcuis:
                    concept_a = self.buffer.rxcui_to_substance_concept.get(r_a)
                    concept_b = self.buffer.rxcui_to_substance_concept.get(r_b)
                    tty_a = concept_a.tty if concept_a is not None else "IN"
                    tty_b = concept_b.tty if concept_b is not None else "IN"
                    if tty_a == "PIN" and tty_b == "IN":
                        explicit_pin, inherited_in = r_a, r_b
                    elif tty_b == "PIN" and tty_a == "IN":
                        explicit_pin, inherited_in = r_b, r_a
                    else:
                        continue
                    inherited_pin = eff_by_root.get(inherited_in, inherited_in)
                    for other_side in (inherited_pin, inherited_in):
                        if explicit_pin != other_side and cand_set == frozenset(
                            (explicit_pin, other_side)
                        ):
                            return True
                return False

            cand_keys = self._resolve_ddi_keys(resolved_a, resolved_b)
            if cand_keys is None:
                return False
            return bool(set(cand_keys) & set(gt.resolved_ddi_rxcuis))

        return False

    def matches_non_interacting_pair(
        self,
        candidate_pair: tuple[str, str],
        non_interacting_pairs: Sequence[tuple[str, str]],
    ) -> bool:
        """Check if a normalized predicted pair corresponds to a queried non-interacting pair."""
        cand_exact = frozenset(candidate_pair)
        cand_roots = frozenset(
            (
                self.fetcher.root_in(candidate_pair[0]),
                self.fetcher.root_in(candidate_pair[1]),
            )
        )
        for u, v in non_interacting_pairs:
            if cand_exact == frozenset((u, v)):
                return True
            if cand_roots == frozenset(
                (self.fetcher.root_in(u), self.fetcher.root_in(v))
            ):
                return True
        return False

    def align_pairs(
        self,
        candidate_pairs: Sequence[tuple[str, str]],
        ground_truths: Sequence[GroundTruthInteraction],
    ) -> PairAlignmentResult:
        """Compute deterministic 1-to-1 alignment (exact matches first, inherited second)."""
        matched: list[tuple[int, int]] = []
        used_preds: set[int] = set()
        used_gts: set[int] = set()

        # Pass 1: Exact sampled_rxcuis or effective_rxcuis matches
        for p_idx, cand in enumerate(candidate_pairs):
            cand_set = frozenset(cand)
            for g_idx, gt in enumerate(ground_truths):
                if g_idx in used_gts:
                    continue
                if cand_set == frozenset(gt.sampled_rxcuis) or (
                    gt.effective_rxcuis is not None
                    and cand_set == frozenset(gt.effective_rxcuis)
                ):
                    matched.append((p_idx, g_idx))
                    used_preds.add(p_idx)
                    used_gts.add(g_idx)
                    break

        # Pass 2: Rule 1 / Rule 2 resolved_ddi_rxcuis matches
        for p_idx, cand in enumerate(candidate_pairs):
            if p_idx in used_preds:
                continue
            for g_idx, gt in enumerate(ground_truths):
                if g_idx in used_gts:
                    continue
                if self.matches_ground_truth(cand, gt):
                    matched.append((p_idx, g_idx))
                    used_preds.add(p_idx)
                    used_gts.add(g_idx)
                    break

        unmatched_preds = tuple(
            i for i in range(len(candidate_pairs)) if i not in used_preds
        )
        unmatched_gts = tuple(i for i in range(len(ground_truths)) if i not in used_gts)
        return PairAlignmentResult(
            matched_pairs=tuple(matched),
            unmatched_pred_indices=unmatched_preds,
            unmatched_gt_indices=unmatched_gts,
        )
