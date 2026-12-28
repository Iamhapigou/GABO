from __future__ import annotations
from dataclasses import dataclass
from utils.embedding_loader import load_glove_200d
from typing import Dict, List, Optional, Tuple
import math
import networkx as nx
import numpy as np
from data.sample import ProcessedText

@dataclass
class GOWConfig:
    window_size: int = 5

    use_cooccurrence: bool = True
    use_dependency: bool = True
    use_semantic: bool = True

    co_weight: float = 1.0
    dep_weight: float = 1.0
    sem_weight: float = 1.0

    distance_decay: bool = False
    semantic_threshold: float = 0.7

class GraphOfWordsBuilder:
    def __init__(
        self,
        config: Optional[GOWConfig] = None,
        embedding_dict: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.config = config or GOWConfig()
        self.embedding_dict = embedding_dict or {}

    def build_graph(self, processed: ProcessedText) -> nx.Graph:
        graph = nx.Graph()

        candidate_indices = processed.attackable_token_indices

        for idx in candidate_indices:
            graph.add_node(
                idx,
                token=processed.tokens[idx],
                lower=processed.lower_tokens[idx],
                lemma=processed.lemmas[idx],
                pos=processed.pos_tags[idx],
                dep=processed.dep_tags[idx],
            )

        if self.config.use_cooccurrence:
            self._add_cooccurrence_edges(graph, processed)

        if self.config.use_dependency:
            self._add_dependency_edges(graph, processed)

        if self.config.use_semantic:
            self._add_semantic_edges(graph, processed)

        return graph

    def _accumulate_edge(
        self,
        graph: nx.Graph,
        i: int,
        j: int,
        weight: float,
        edge_type: str,
    ) -> None:
        if i == j:
            return

        if graph.has_edge(i, j):
            graph[i][j]["weight"] += weight
            graph[i][j]["types"].add(edge_type)
        else:
            graph.add_edge(i, j, weight=weight, types={edge_type})

    def _add_cooccurrence_edges(
        self,
        graph: nx.Graph,
        processed: ProcessedText,
    ) -> None:
        candidate_set = set(processed.attackable_token_indices)
        window_size = self.config.window_size

        for i in processed.attackable_token_indices:
            right = min(len(processed.tokens), i + window_size + 1)
            for j in range(i + 1, right):
                if j not in candidate_set:
                    continue

                if self.config.distance_decay:
                    dist = j - i
                    weight = self.config.co_weight / float(dist)
                else:
                    weight = self.config.co_weight

                self._accumulate_edge(graph, i, j, weight, "co")

    def _add_dependency_edges(
        self,
        graph: nx.Graph,
        processed: ProcessedText,
    ) -> None:
        candidate_set = set(processed.attackable_token_indices)

        for i in processed.attackable_token_indices:
            head_i = processed.head_ids[i]

            if head_i == i:
                continue

            if head_i in candidate_set:
                self._accumulate_edge(
                    graph,
                    i,
                    head_i,
                    self.config.dep_weight,
                    "dep",
                )

    def _add_semantic_edges(
        self,
        graph: nx.Graph,
        processed: ProcessedText,
    ) -> None:
        indices = processed.attackable_token_indices

        for pos_a in range(len(indices)):
            i = indices[pos_a]
            vec_i = self._get_token_vector(processed, i)
            if vec_i is None:
                continue

            for pos_b in range(pos_a + 1, len(indices)):
                j = indices[pos_b]
                vec_j = self._get_token_vector(processed, j)
                if vec_j is None:
                    continue

                sim = self._cosine_similarity(vec_i, vec_j)
                if sim >= self.config.semantic_threshold:
                    weight = self.config.sem_weight * sim
                    self._accumulate_edge(graph, i, j, weight, "sem")

    def _get_token_vector(
        self,
        processed: ProcessedText,
        idx: int,
    ) -> Optional[np.ndarray]:
        lemma = processed.lemmas[idx]
        lower = processed.lower_tokens[idx]

        if lemma in self.embedding_dict:
            return self.embedding_dict[lemma]
        if lower in self.embedding_dict:
            return self.embedding_dict[lower]

        return None

    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        denom = (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        if denom == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / denom)