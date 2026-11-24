from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from evaluation_ddi_rag.config import _load_env_file
from evaluation_ddi_rag.document_linker.models import (
    VALID_KNOWLEDGE_LEVELS,
    KnowledgeLevel,
)


@dataclass(frozen=True, slots=True)
class DocumentLinkerConfig:
    """Immutable configuration contract for the `document_linker` module.

    Environment Variables:
        - `KNOWLEDGE_LEVEL`: Target RAG knowledge level (`K0`, `K1`, or `K2`).
        - `DOCUMENT_DIR`: Base corpus directory (e.g., `output`). Concrete level
          directory is always resolved deterministically as
          `DOCUMENT_DIR / KNOWLEDGE_LEVEL` (e.g., `output/K0`).
        - `SAMPLE_GROUP_PATH`: Path to Stage 3 sampled groups input file
          (default: `sampled_groups.jsonl`; supports `.jsonl` and `.json`).
    """

    knowledge_level: KnowledgeLevel
    document_dir: Path
    level_dir: Path
    document_file: Path
    sample_group_path: Path
    manifest_file: Path | None = None
    strict_validation: bool = True
    include_distractor_bridges: bool = False

    def __post_init__(self) -> None:
        if self.knowledge_level not in VALID_KNOWLEDGE_LEVELS:
            raise ValueError(
                f"Invalid knowledge_level '{self.knowledge_level}'. "
                f"Expected one of: {sorted(VALID_KNOWLEDGE_LEVELS)}."
            )

    @classmethod
    def from_env(
        cls,
        env_path: str | Path | None = ".env",
        base_dir: Path | None = None,
        *,
        knowledge_level: str | None = None,
        document_dir: str | Path | None = None,
        sample_group_path: str | Path | None = None,
        strict_validation: bool = True,
        include_distractor_bridges: bool = False,
    ) -> DocumentLinkerConfig:
        """Load and validate DocumentLinkerConfig from CLI overrides, OS env, or .env.

        Resolution precedence:
            explicit arguments (CLI flags) > OS environment variables > .env file
        """
        root_dir = Path(base_dir) if base_dir else Path.cwd()
        file_env: dict[str, str] = {}
        if env_path is not None:
            resolved_env_path = (
                root_dir / env_path
                if not Path(env_path).is_absolute()
                else Path(env_path)
            )
            file_env = _load_env_file(resolved_env_path)

        # 1. KNOWLEDGE_LEVEL
        raw_level = (
            knowledge_level
            or os.environ.get("KNOWLEDGE_LEVEL")
            or file_env.get("KNOWLEDGE_LEVEL")
        )
        if not raw_level or not raw_level.strip():
            raise ValueError(
                "Missing required configuration 'KNOWLEDGE_LEVEL'. "
                f"Must be one of: {sorted(VALID_KNOWLEDGE_LEVELS)}."
            )
        norm_level = raw_level.strip().upper()
        if norm_level not in VALID_KNOWLEDGE_LEVELS:
            raise ValueError(
                f"Invalid knowledge_level '{norm_level}'. "
                f"Expected one of: {sorted(VALID_KNOWLEDGE_LEVELS)}."
            )
        typed_level = cast(KnowledgeLevel, norm_level)

        # 2. DOCUMENT_DIR
        raw_doc_dir = (
            document_dir
            or os.environ.get("DOCUMENT_DIR")
            or file_env.get("DOCUMENT_DIR")
            or "output"
        )
        doc_dir_path = Path(raw_doc_dir)
        resolved_doc_dir = (
            doc_dir_path if doc_dir_path.is_absolute() else root_dir / doc_dir_path
        )
        level_dir = resolved_doc_dir / typed_level
        if not level_dir.is_dir():
            raise FileNotFoundError(
                f"Corpus level directory does not exist: {level_dir.resolve()}"
            )

        # 3. SAMPLE_GROUP_PATH
        raw_sample_path = (
            sample_group_path
            or os.environ.get("SAMPLE_GROUP_PATH")
            or file_env.get("SAMPLE_GROUP_PATH")
            or "sampled_groups.jsonl"
        )
        sample_path_obj = Path(raw_sample_path)
        resolved_sample_path = (
            sample_path_obj
            if sample_path_obj.is_absolute()
            else root_dir / sample_path_obj
        )
        if not resolved_sample_path.is_file():
            raise FileNotFoundError(
                f"Sampled groups file does not exist: {resolved_sample_path.resolve()}"
            )

        # 4. Resolve corpus file in level_dir
        documents_file = level_dir / "documents.jsonl"
        bm25_file = level_dir / "bm25_index.jsonl"
        if documents_file.is_file():
            resolved_doc_file = documents_file
        elif bm25_file.is_file():
            resolved_doc_file = bm25_file
        else:
            raise FileNotFoundError(
                f"Neither 'documents.jsonl' nor 'bm25_index.jsonl' found in: {level_dir.resolve()}"
            )

        # 5. Manifest check (fail-fast on mismatch)
        manifest_path = level_dir / "manifest.json"
        manifest_file: Path | None = None
        if manifest_path.is_file():
            manifest_file = manifest_path
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
            except Exception as e:
                raise ValueError(
                    f"Failed to parse manifest file at '{manifest_path.resolve()}': {e}"
                ) from e

            manifest_kl = str(manifest_data.get("knowledge_level", "")).strip().upper()
            if manifest_kl != typed_level:
                raise ValueError(
                    f"Knowledge level mismatch: configuration requested '{typed_level}', "
                    f"but manifest at '{manifest_path.resolve()}' specifies '{manifest_kl}'."
                )

        return cls(
            knowledge_level=typed_level,
            document_dir=resolved_doc_dir,
            level_dir=level_dir,
            document_file=resolved_doc_file,
            sample_group_path=resolved_sample_path,
            manifest_file=manifest_file,
            strict_validation=strict_validation,
            include_distractor_bridges=include_distractor_bridges,
        )
