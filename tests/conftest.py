from __future__ import annotations

import pytest

from evaluation_ddi_rag.config import DatasetConfig
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer


@pytest.fixture(scope="session")
def dataset_config() -> DatasetConfig:
    return DatasetConfig.from_env()


@pytest.fixture(scope="session")
def knowledge_buffer(dataset_config: DatasetConfig) -> KnowledgeBuffer:
    return KnowledgeBuffer.from_config(dataset_config)


@pytest.fixture(scope="session")
def ddi_fetcher(knowledge_buffer: KnowledgeBuffer) -> DDIFetcher:
    return DDIFetcher.from_buffer(knowledge_buffer)
