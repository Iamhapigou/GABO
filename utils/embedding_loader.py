from __future__ import annotations
import gzip
from pathlib import Path
from typing import Dict, Optional
import numpy as np

def load_embedding_as_dict(
    file_path: str,
    encoding: str = "utf-8",
    skip_first_line: bool = False,
    max_vocab: Optional[int] = None,
    to_lower: bool = True,
) -> Dict[str, np.ndarray]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Embedding file not found: {file_path}")

    open_func = gzip.open if str(path).endswith(".gz") else open

    embedding_dict: Dict[str, np.ndarray] = {}

    with open_func(path, "rt", encoding=encoding, newline="\n") as f:
        if skip_first_line:
            next(f, None)

        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) <= 2:
                # 至少应该是：word + 若干维向量
                continue

            word = parts[0]
            if to_lower:
                word = word.lower()

            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                # 某些脏行可能解析失败，直接跳过
                continue

            embedding_dict[word] = vector

            if max_vocab is not None and len(embedding_dict) >= max_vocab:
                break

    if not embedding_dict:
        raise ValueError(f"No embeddings loaded from: {file_path}")

    return embedding_dict


def infer_embedding_dim(embedding_dict: Dict[str, np.ndarray]) -> int:
    first_key = next(iter(embedding_dict))
    return int(embedding_dict[first_key].shape[0])


def build_embedding_matrix(
    token2id: Dict[str, int],
    embedding_dict: Dict[str, np.ndarray],
    embedding_dim: Optional[int] = None,
    random_scale: float = 0.05,
) -> np.ndarray:
    """
    根据 token2id 和 embedding_dict 构造 embedding matrix。
    这个函数主要给后面 victim model 用。
    返回:
        np.ndarray, shape = [vocab_size, embedding_dim]
    """
    if embedding_dim is None:
        embedding_dim = infer_embedding_dim(embedding_dict)

    vocab_size = len(token2id)
    matrix = np.random.uniform(
        low=-random_scale,
        high=random_scale,
        size=(vocab_size, embedding_dim),
    ).astype(np.float32)

    hit = 0
    for token, idx in token2id.items():
        key = token.lower()
        if key in embedding_dict:
            matrix[idx] = embedding_dict[key]
            hit += 1

    print(
        f"[EmbeddingLoader] vocab size={vocab_size}, "
        f"embedding dim={embedding_dim}, matched={hit}"
    )

    return matrix

def load_glove_200d(glove_dir: str) -> Dict[str, np.ndarray]:
    """
    默认加载 glove.6B.200d.txt
    """
    path = Path(glove_dir)
    return load_embedding_as_dict(
        file_path=str(path),
        skip_first_line=False,
        to_lower=True,
    )


def load_counter_fitted(counter_fitted_path: str) -> Dict[str, np.ndarray]:
    """
    加载 counter-fitted-vectors.txt
    """
    return load_embedding_as_dict(
        file_path=counter_fitted_path,
        skip_first_line=False,
        to_lower=True,
    )