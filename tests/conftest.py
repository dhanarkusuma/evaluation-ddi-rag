from __future__ import annotations

import pytest
from evaluation_ddi_rag.config import DatasetConfig
from evaluation_ddi_rag.fetchers.negative import NegativeDDIFetcher
from evaluation_ddi_rag.fetchers.positive import PositiveDDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer


@pytest.fixture(scope="session")
def dataset_config() -> DatasetConfig:
    return DatasetConfig.from_env()


@pytest.fixture(scope="session")
def knowledge_buffer(dataset_config: DatasetConfig) -> KnowledgeBuffer:
    return KnowledgeBuffer.from_config(dataset_config)


@pytest.fixture(scope="session")
def pos_fetcher(knowledge_buffer: KnowledgeBuffer) -> PositiveDDIFetcher:
    return PositiveDDIFetcher.from_buffer(knowledge_buffer)


@pytest.fixture(scope="session")
def neg_fetcher(pos_fetcher: PositiveDDIFetcher) -> NegativeDDIFetcher:
    return NegativeDDIFetcher.from_positive_fetcher(pos_fetcher)
