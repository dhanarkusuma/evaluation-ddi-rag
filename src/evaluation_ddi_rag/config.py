from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DDI_CATEGORY_MAP: dict[str, str] = {
    "A": "Interaction involving alimentary tract and metabolism drugs",
    "B": "Interaction involving blood and blood forming organs drugs",
    "D": "Interaction involving dermatologicals drugs",
    "H": "Interaction involving systemic hormonal preparations, excluding sex hormones and insulins drugs",
    "L": "Interaction involving antineoplastic and immunomodulating agents drugs",
    "P": "Interaction involving antiparasitic products, insecticides and repellents drugs",
    "R": "Interaction involving respiratory system drugs",
    "V": "Interaction involving various drugs",
}


def _load_env_file(dotenv_path: Path) -> dict[str, str]:
    """Parse key=value pairs from a .env file if it exists."""
    env_vars: dict[str, str] = {}
    if not dotenv_path.is_file():
        return env_vars

    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                env_vars[k] = v
    return env_vars


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    ddi_inter_dataset: Path
    rxnorm_ingredients: Path
    rxnorm_precise_ingredient: Path
    rxnorm_ingredient_synonyms: Path
    rxnorm_precise_ingredient_synonyms: Path
    rxnorm_brand_products: Path

    def __post_init__(self) -> None:
        """Validate existence of all configured files and directories."""
        paths = [
            ("DDI_INTER_DATASET", self.ddi_inter_dataset),
            ("RXNORM_INGREDIENTS", self.rxnorm_ingredients),
            ("RXNORM_PRECISE_INGREDIENT", self.rxnorm_precise_ingredient),
            ("RXNORM_INGREDIENT_SYNONYMS", self.rxnorm_ingredient_synonyms),
            (
                "RXNORM_PRECISE_INGREDIENT_SYNONYMS",
                self.rxnorm_precise_ingredient_synonyms,
            ),
            ("RXNORM_BRAND_PRODUCTS", self.rxnorm_brand_products),
        ]
        for name, path in paths:
            if not path.exists():
                raise FileNotFoundError(
                    f"Configured dataset path for '{name}' does not exist: {path.resolve()}"
                )

    @classmethod
    def from_env(
        cls, env_path: str | Path | None = ".env", base_dir: Path | None = None
    ) -> DatasetConfig:
        """Load dataset configuration from environment variables or .env file with defaults."""
        root_dir = Path(base_dir) if base_dir else Path.cwd()
        file_env: dict[str, str] = {}
        if env_path is not None:
            resolved_env_path = (
                root_dir / env_path
                if not Path(env_path).is_absolute()
                else Path(env_path)
            )
            file_env = _load_env_file(resolved_env_path)

        def _get_path(key: str, default: str) -> Path:
            raw = os.environ.get(key) or file_env.get(key) or default
            p = Path(raw)
            return p if p.is_absolute() else root_dir / p

        return cls(
            ddi_inter_dataset=_get_path("DDI_INTER_DATASET", "datasets/ddinter2.0"),
            rxnorm_ingredients=_get_path(
                "RXNORM_INGREDIENTS", "datasets/rxnorm/rx_norm_ingredients.csv"
            ),
            rxnorm_precise_ingredient=_get_path(
                "RXNORM_PRECISE_INGREDIENT",
                "datasets/rxnorm/rx_norm_normalize_precise_ingredients.csv",
            ),
            rxnorm_ingredient_synonyms=_get_path(
                "RXNORM_INGREDIENT_SYNONYMS",
                "datasets/rxnorm/rx_norm_ingredient_synonyms.csv",
            ),
            rxnorm_precise_ingredient_synonyms=_get_path(
                "RXNORM_PRECISE_INGREDIENT_SYNONYMS",
                "datasets/rxnorm/rx_norm_precise_ingredients_synonyms.csv",
            ),
            rxnorm_brand_products=_get_path(
                "RXNORM_BRAND_PRODUCTS", "datasets/rxnorm/rx_norm_brand_products.csv"
            ),
        )
