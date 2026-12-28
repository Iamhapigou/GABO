from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
from .attention_importance import (
    AttentionImportanceScorer,
    AttentionImportanceConfig,
)
from .graph_importance import (
    GraphImportanceScorer,
    PositionPageRankConfig,
    GOWConfig,
)

@dataclass
class ImportanceFusionConfig:
    # ===== 原有融合参数 =====
    graph_weight: float = 0.5
    attention_weight: float = 0.5
    normalize: bool = True
    keep_intersection_only: bool = False
    sort_descending: bool = True

    # ===== attention scorer 参数 =====
    attention_model_name: str = "resource/bert-base-uncased"
    device: str = "cpu"
    attention_config: Optional[AttentionImportanceConfig] = None

    # ===== graph scorer 参数 =====
    graph_config: Optional[PositionPageRankConfig] = None
    gow_config: Optional[GOWConfig] = None
    graph_embedding_dict: Optional[Dict[str, Any]] = None


class ImportanceFusion:
    """
    现在支持两类用法：

    1. 老用法（你原来已有的）：
        fused_scores = fusion.fuse(gow_scores, attn_scores)

    2. 新统一接口：
        fused_scores = fusion.score(processed)

    其中:
        - graph importance 会自动:
            processed -> build_graph -> graph score
        - attention importance 会自动:
            processed -> attention score
        - 然后自动融合
    """

    def __init__(self, config: Optional[ImportanceFusionConfig] = None) -> None:
        self.config = config or ImportanceFusionConfig()
        self._validate_weights()

        # 懒加载
        self._attention_scorer: Optional[AttentionImportanceScorer] = None
        self._graph_scorer: Optional[GraphImportanceScorer] = None

    def _validate_weights(self) -> None:
        gw = self.config.graph_weight
        aw = self.config.attention_weight

        if gw < 0 or aw < 0:
            raise ValueError("graph_weight and attention_weight must be non-negative.")

        if gw == 0 and aw == 0:
            raise ValueError("At least one of graph_weight and attention_weight must be > 0.")

    def _normalize_scores(self, scores: Dict[int, float]) -> Dict[int, float]:
        if not scores:
            return {}

        z = sum(scores.values())
        if z <= 0:
            return scores.copy()

        return {k: v / z for k, v in scores.items()}

    def _get_attention_scorer(self) -> AttentionImportanceScorer:
        if self._attention_scorer is None:
            self._attention_scorer = AttentionImportanceScorer(
                model_name=self.config.attention_model_name,
                device=self.config.device,
                config=self.config.attention_config,
            )
        return self._attention_scorer

    def _get_graph_scorer(self) -> GraphImportanceScorer:
        if self._graph_scorer is None:
            self._graph_scorer = GraphImportanceScorer(
                config=self.config.graph_config,
                gow_config=self.config.gow_config,
                embedding_dict=self.config.graph_embedding_dict,
            )
        return self._graph_scorer
    # =========================
    # 老接口：只做融合
    # =========================
    def fuse(
        self,
        gow_scores: Dict[int, float],
        attn_scores: Dict[int, float],
    ) -> Dict[int, float]:
        """
        融合两路 importance，输出 Dict[int, float]
        """
        if self.config.keep_intersection_only:
            keys = set(gow_scores.keys()) & set(attn_scores.keys())
        else:
            keys = set(gow_scores.keys()) | set(attn_scores.keys())

        fused_scores: Dict[int, float] = {}

        for k in keys:
            g = gow_scores.get(k, 0.0)
            a = attn_scores.get(k, 0.0)

            fused_scores[k] = (
                self.config.graph_weight * g
                + self.config.attention_weight * a
            )

        if self.config.normalize:
            fused_scores = self._normalize_scores(fused_scores)

        return fused_scores

    def rank(
        self,
        fused_scores: Dict[int, float],
    ) -> List[Tuple[int, float]]:
        """
        将融合后的 importance 按分数排序
        返回:
            [(token_idx, score), ...]
        """
        return sorted(
            fused_scores.items(),
            key=lambda x: x[1],
            reverse=self.config.sort_descending,
        )
    def fuse_and_rank(
        self,
        gow_scores: Dict[int, float],
        attn_scores: Dict[int, float],
    ) -> List[Tuple[int, float]]:
        """
        老接口：先 fuse 再 rank
        """
        fused_scores = self.fuse(gow_scores, attn_scores)
        return self.rank(fused_scores)
    # =========================
    # 新接口：直接从 processed 算
    # =========================

    def compute_component_scores(
        self,
        processed,
        graph=None,
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        """
        分别计算两路分数：

        返回:
            gow_scores, attn_scores

        参数:
            processed:
                你的 ProcessedText

            graph:
                可选。如果你已经提前建好了图，可以传进来；
                否则 graph scorer 会自动从 processed 建图。
        """
        graph_input = graph if graph is not None else processed

        gow_scores = self._get_graph_scorer().score(graph_input)
        attn_scores = self._get_attention_scorer().score(processed)

        return gow_scores, attn_scores

    def score(
        self,
        processed,
        graph=None,
    ) -> Dict[int, float]:
        """
        统一接口：
            直接输入 processed，输出融合后的重要性分数
        参数:
            processed:
                你的 ProcessedText
            graph:
                可选。若传入则直接用这个 graph 算图重要性；
                否则自动从 processed 建图。
        """
        gow_scores, attn_scores = self.compute_component_scores(
            processed=processed,
            graph=graph,
        )
        return self.fuse(gow_scores, attn_scores)

    def score_and_rank(
        self,
        processed,
        graph=None,
    ) -> List[Tuple[int, float]]:
        """
        直接输入 processed，返回排序后的融合结果
        """
        fused_scores = self.score(processed=processed, graph=graph)
        return self.rank(fused_scores)

    def score_with_details(
        self,
        processed,
        graph=None,
    ) -> Dict[str, object]:
        """
        调试用：
        同时返回图得分、注意力得分、融合得分、排序结果
        """
        gow_scores, attn_scores = self.compute_component_scores(
            processed=processed,
            graph=graph,
        )
        fused_scores = self.fuse(gow_scores, attn_scores)
        ranked_scores = self.rank(fused_scores)

        return {
            "graph_scores": gow_scores,
            "attention_scores": attn_scores,
            "fused_scores": fused_scores,
            "ranked_scores": ranked_scores,
        }

    def __call__(self, processed, graph=None) -> Dict[int, float]:
        """
        支持像函数一样直接调用：
            fused_scores = fusion(processed)
        """
        return self.score(processed=processed, graph=graph)