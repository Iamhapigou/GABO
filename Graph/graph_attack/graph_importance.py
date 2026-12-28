from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Any, Tuple
import networkx as nx

# 如果你是包内导入，用这一行
try:
    from .gow_builder import GraphOfWordsBuilder, GOWConfig
except ImportError:
    # 如果你是直接同目录脚本导入，用这一行兜底
    from gow_builder import GraphOfWordsBuilder, GOWConfig


@dataclass
class PositionPageRankConfig:
    alpha: float = 0.85
    max_iter: int = 100
    tol: float = 1e-6
    position_mode: str = "inverse"   # inverse / uniform
    use_position_bias: bool = True


class GraphImportanceScorer:
    """
    一站式词图重要性接口：

    现在支持两种用法：
    1. 传 graph:
        scores = scorer.score(graph)

    2. 传 processed:
        scores = scorer.score(processed)

    第二种会自动：
        processed -> build_graph -> PageRank score
    """

    def __init__(
        self,
        config: Optional[PositionPageRankConfig] = None,
        gow_config: Optional[GOWConfig] = None,
        embedding_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = config or PositionPageRankConfig()
        self.gow_config = gow_config or GOWConfig()
        self.embedding_dict = embedding_dict or {}

        self.graph_builder = GraphOfWordsBuilder(
            config=self.gow_config,
            embedding_dict=self.embedding_dict,
        )

    def build_position_prior(self, graph: nx.Graph) -> Dict[int, float]:
        nodes = list(graph.nodes())
        if not nodes:
            return {}

        if (not self.config.use_position_bias) or self.config.position_mode == "uniform":
            val = 1.0 / len(nodes)
            return {n: val for n in nodes}

        raw_scores = {}
        if self.config.position_mode == "inverse":
            for n in nodes:
                raw_scores[n] = 1.0 / (n + 1.0)
        else:
            raise ValueError(f"Unsupported position_mode: {self.config.position_mode}")

        z = sum(raw_scores.values())
        return {n: raw_scores[n] / z for n in nodes}

    def build_graph(self, processed) -> nx.Graph:
        """
        直接调用 graph builder
        """
        return self.graph_builder.build_graph(processed)

    def score_graph(self, graph: nx.Graph) -> Dict[int, float]:
        """
        原始能力：对已有 graph 直接打分
        """
        nodes = list(graph.nodes())
        if not nodes:
            return {}

        alpha = self.config.alpha
        prior = self.build_position_prior(graph)

        scores = prior.copy()

        for _ in range(self.config.max_iter):
            new_scores = {}

            for i in nodes:
                incoming_sum = 0.0

                for j in graph.neighbors(i):
                    w_ji = graph[j][i].get("weight", 1.0)

                    out_strength_j = 0.0
                    for k in graph.neighbors(j):
                        out_strength_j += graph[j][k].get("weight", 1.0)

                    if out_strength_j > 0:
                        incoming_sum += (w_ji / out_strength_j) * scores[j]

                new_scores[i] = (1.0 - alpha) * prior[i] + alpha * incoming_sum

            diff = sum(abs(new_scores[n] - scores[n]) for n in nodes)
            scores = new_scores

            if diff < self.config.tol:
                break

        z = sum(scores.values())
        if z > 0:
            scores = {k: v / z for k, v in scores.items()}

        return scores

    def score_from_processed(self, processed) -> Dict[int, float]:
        """
        新接口：
        processed -> graph -> graph importance
        """
        graph = self.build_graph(processed)
        return self.score_graph(graph)

    def score_with_graph(self, processed) -> Tuple[nx.Graph, Dict[int, float]]:
        """
        调试用：
        同时返回 graph 和 scores
        """
        graph = self.build_graph(processed)
        scores = self.score_graph(graph)
        return graph, scores

    def score(self, obj) -> Dict[int, float]:
        """
        统一接口：
        - 如果传入的是 nx.Graph，直接打分
        - 否则默认认为传入的是 processed，自动建图再打分
        """
        if isinstance(obj, nx.Graph):
            return self.score_graph(obj)
        return self.score_from_processed(obj)

    def __call__(self, obj) -> Dict[int, float]:
        return self.score(obj)