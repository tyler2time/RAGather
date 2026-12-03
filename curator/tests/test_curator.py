"""
Unit tests for the Curator / Orchestrator module.
"""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from shared.schemas import SearchCandidate, ScoutOutput, SourceType, ApprovedSource, HarvesterOutput, HarvestedDocument, IngestionResult, StoreType
from curator.ui import approve_sources
from curator.orchestrator import run_pipeline

def test_approve_sources_auto():
    candidates = [
        SearchCandidate(
            title="Test PDF",
            url="http://example.com/test.pdf",
            snippet="A snippet",
            source_type=SourceType.PDF,
            relevance_score=0.9
        ),
        SearchCandidate(
            title="Test HTML",
            url="http://example.com/test.html",
            snippet="A snippet 2",
            source_type=SourceType.HTML,
            relevance_score=0.8
        )
    ]
    
    # Test auto approve
    approved = approve_sources(candidates, auto_approve=True)
    assert len(approved) == 2
    assert approved[0].approved is True
    assert approved[1].approved is True
    assert approved[0].title == "Test PDF"

@patch("curator.ui.Confirm.ask")
def test_approve_sources_manual(mock_ask):
    candidates = [
        SearchCandidate(
            title="Test PDF",
            url="http://example.com/test.pdf",
            snippet="A snippet",
            source_type=SourceType.PDF,
            relevance_score=0.9
        ),
        SearchCandidate(
            title="Test HTML",
            url="http://example.com/test.html",
            snippet="A snippet 2",
            source_type=SourceType.HTML,
            relevance_score=0.8
        )
    ]
    
    # Mock user saying yes to first, no to second
    mock_ask.side_effect = [True, False]
    
    approved = approve_sources(candidates, auto_approve=False)
    assert len(approved) == 1
    assert approved[0].title == "Test PDF"


@pytest.mark.asyncio
@patch("curator.orchestrator.run_ingestion")
@patch("curator.orchestrator.run_harvester", new_callable=AsyncMock)
@patch("curator.orchestrator.run_scout", new_callable=AsyncMock)
async def test_run_pipeline(mock_scout, mock_harvester, mock_ingestion):
    # Mock Scout
    scout_out = ScoutOutput(
        topic="test topic",
        candidates=[
            SearchCandidate(
                title="Test Source",
                url="http://example.com",
                snippet="Snippet",
                source_type=SourceType.HTML,
                relevance_score=0.95
            )
        ]
    )
    mock_scout.return_value = scout_out
    
    # Mock Harvester
    harvest_out = HarvesterOutput(
        documents=[
            HarvestedDocument(
                source_url="http://example.com",
                title="Test Source",
                local_path="/fake/path.md",
            )
        ]
    )
    mock_harvester.return_value = harvest_out
    
    # Mock Architect (synchronous — no AsyncMock needed)
    ingest_out = IngestionResult(
        total_chunks=5,
        total_embeddings=5,
        store_path="/fake/store",
        store_type=StoreType.CHROMADB,
        test_query_passed=True
    )
    mock_ingestion.return_value = ingest_out
    
    # Run the orchestrator with auto-approve
    result = await run_pipeline(topic="test topic", auto_approve=True)
    
    assert result is not None
    assert result.total_chunks == 5
    assert result.total_embeddings == 5
    
    # Verify the chain was called
    mock_scout.assert_called_once()
    mock_harvester.assert_called_once()
    mock_ingestion.assert_called_once()


@pytest.mark.asyncio
@patch("curator.orchestrator.run_pipeline", new_callable=AsyncMock)
async def test_run_batch_pipeline(mock_run_pipeline):
    from curator.orchestrator import run_batch_pipeline

    mock_run_pipeline.side_effect = [
        IngestionResult(
            total_chunks=3,
            total_embeddings=3,
            store_path="/fake/store",
            store_type=StoreType.CHROMADB,
            test_query_passed=True,
        ),
        IngestionResult(
            total_chunks=4,
            total_embeddings=4,
            store_path="/fake/store",
            store_type=StoreType.CHROMADB,
            test_query_passed=True,
        ),
    ]

    topics = ["topic 1", "topic 2"]
    res = await run_batch_pipeline(topics=topics, auto_approve=True)

    assert res["total_topics"] == 2
    assert res["successful"] == ["topic 1", "topic 2"]
    assert res["failed"] == []
    assert res["total_chunks"] == 7
    assert mock_run_pipeline.call_count == 2
