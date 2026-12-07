from typing import List

import pytest

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.evaluation import RetrieverEvaluator
from llama_index.core.schema import (
    BaseNode,
    MediaResource,
    Node,
    NodeWithScore,
    QueryBundle,
    TextNode,
)


class _FixedRetriever(BaseRetriever):
    def __init__(self, nodes: List[BaseNode]) -> None:
        super().__init__()
        self._nodes = nodes

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return [NodeWithScore(node=node, score=1.0) for node in self._nodes]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "node",
    [
        TextNode(id_="n1", text="evidence"),
        Node(id_="n1", text_resource=MediaResource(text="evidence")),
    ],
    ids=["text_node", "node_with_text_resource"],
)
async def test_retriever_evaluator_reads_text_of_any_text_bearing_node(
    node: BaseNode,
) -> None:
    evaluator = RetrieverEvaluator.from_metric_names(
        ["hit_rate"], retriever=_FixedRetriever([node])
    )

    result = await evaluator.aevaluate(query="test", expected_ids=["n1"])

    assert result.retrieved_ids == ["n1"]
    assert result.retrieved_texts == ["evidence"]
    assert result.metric_vals_dict["hit_rate"] == 1.0
