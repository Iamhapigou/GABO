from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import os
from pathlib import Path

import numpy as np
import torch

# ==========================================================
# 语义相似度工具
# ==========================================================
_SEMANTIC_BACKEND = "embedding"          # "embedding" | "use"
_USE_CACHE_PATH: Optional[str] = "use_cache"
_FALLBACK_TO_EMBEDDING = False

_USE_MODEL = None
_USE_TF = None
_USE_EAGER = True
_USE_SESS = None
_USE_INPUT = None
_USE_EMB_OP = None
_USE_EMBED_CACHE: Dict[str, np.ndarray] = {}
_USE_INFERENCE_CALLS = 0
_USE_ENCODED_SENTENCES = 0


def configure_semantic_similarity_backend(
    *,
    backend: str = "embedding",
    use_cache_path: Optional[str] = "use_cache",
    fallback_to_embedding: bool = False,
) -> None:
    """
    配置全局语义相似度后端。

    backend:
        - "embedding": 原来的 GloVe/counter-fitted mean pooling cosine
        - "use": Universal Sentence Encoder cosine

    use_cache_path:
        本地 USE SavedModel 路径，可以是包含 saved_model.pb/tfhub_module.pb 的目录，
        也可以是其父目录，函数会递归查找。

    fallback_to_embedding:
        USE 加载失败时是否自动退回 embedding similarity。
    """
    global _SEMANTIC_BACKEND, _USE_CACHE_PATH, _FALLBACK_TO_EMBEDDING
    global _USE_MODEL, _USE_TF, _USE_SESS, _USE_INPUT, _USE_EMB_OP
    backend = str(backend).lower().strip()
    if backend not in {"embedding", "use"}:
        raise ValueError(f"Unsupported semantic similarity backend: {backend}")
    if backend != _SEMANTIC_BACKEND or use_cache_path != _USE_CACHE_PATH:
        clear_semantic_similarity_cache()
    if use_cache_path != _USE_CACHE_PATH:
        if _USE_SESS is not None:
            _USE_SESS.close()
        _USE_MODEL = _USE_TF = _USE_SESS = _USE_INPUT = _USE_EMB_OP = None

    _SEMANTIC_BACKEND = backend
    _USE_CACHE_PATH = use_cache_path
    _FALLBACK_TO_EMBEDDING = bool(fallback_to_embedding)

    if backend == "use":
        _load_use_model(use_cache_path)
        if _USE_MODEL is None:
            _SEMANTIC_BACKEND = "embedding"


def get_semantic_similarity_backend() -> str:
    return _SEMANTIC_BACKEND


def clear_semantic_similarity_cache() -> None:
    """Release candidate sentence embeddings between source samples."""
    _USE_EMBED_CACHE.clear()


def _find_local_use_module(root_dir: Optional[str]) -> Optional[str]:
    if not root_dir:
        return None

    root = Path(str(root_dir))
    if not root.exists():
        return None

    if (root / "saved_model.pb").exists() or (root / "tfhub_module.pb").exists():
        return str(root)

    for p in root.rglob("saved_model.pb"):
        return str(p.parent)
    for p in root.rglob("tfhub_module.pb"):
        return str(p.parent)

    return None


def _load_use_model(use_cache_path: Optional[str]) -> None:
    """
    懒加载 USE。重复调用不会重复加载。
    """
    global _USE_MODEL, _USE_TF, _USE_EAGER, _USE_SESS, _USE_INPUT, _USE_EMB_OP

    if _USE_MODEL is not None:
        return

    try:
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        import tensorflow_hub as hub
    except Exception as e:
        if _FALLBACK_TO_EMBEDDING:
            print(f"[Warn] USE requires tensorflow and tensorflow_hub; fallback to embedding similarity. Error: {e}")
            return
        raise RuntimeError(
            "USE similarity requires tensorflow and tensorflow_hub. "
            "Install them or use --sim-backend embedding."
        ) from e

    local_module = _find_local_use_module(use_cache_path)
    if local_module is None:
        if _FALLBACK_TO_EMBEDDING:
            print(
                f"[Warn] Could not find local USE module under {use_cache_path!r}; "
                "fallback to embedding similarity."
            )
            return
        raise FileNotFoundError(
            f"Could not find a local USE module under use_cache_path={use_cache_path!r}. "
            "Please pass a directory containing saved_model.pb/tfhub_module.pb, "
            "or use --sim-backend embedding."
        )

    print(f"[Info] Loading USE module from: {local_module}")
    _USE_TF = tf
    _USE_MODEL = hub.load(local_module)
    _USE_EAGER = bool(tf.executing_eagerly())

    # 兼容 TF1 graph/session 模式。
    if not _USE_EAGER:
        print("[Info] TensorFlow eager execution is disabled; using Session-based USE inference.")
        _USE_INPUT = tf.compat.v1.placeholder(tf.string, shape=[None], name="use_input_text")
        try:
            _USE_EMB_OP = _USE_MODEL(_USE_INPUT)
        except Exception:
            sigs = getattr(_USE_MODEL, "signatures", {})
            if "default" in sigs:
                out = sigs["default"](_USE_INPUT)
            elif "serving_default" in sigs:
                out = sigs["serving_default"](_USE_INPUT)
            else:
                raise
            if isinstance(out, dict):
                _USE_EMB_OP = next(iter(out.values()))
            else:
                _USE_EMB_OP = out

        _USE_SESS = tf.compat.v1.Session()
        _USE_SESS.run([
            tf.compat.v1.global_variables_initializer(),
            tf.compat.v1.tables_initializer(),
        ])


def _tokens_to_sentence(tokens: Sequence[str]) -> str:
    return " ".join(str(x) for x in tokens)


def _use_embeddings(sentences: List[str]) -> np.ndarray:
    global _USE_INFERENCE_CALLS, _USE_ENCODED_SENTENCES
    if _USE_MODEL is None or _USE_TF is None:
        raise RuntimeError("USE model is not loaded.")

    missing = list(dict.fromkeys(s for s in sentences if s not in _USE_EMBED_CACHE))
    batch_size = int(os.environ.get("GABO_USE_BATCH_SIZE", "32"))
    if batch_size <= 0:
        raise ValueError("GABO_USE_BATCH_SIZE must be positive.")
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        if _USE_EAGER:
            emb = _USE_MODEL(batch)
            if hasattr(emb, "numpy"):
                arr = emb.numpy()
            else:
                arr = np.asarray(_USE_TF.keras.backend.get_value(emb))
        else:
            if _USE_SESS is None or _USE_INPUT is None or _USE_EMB_OP is None:
                raise RuntimeError("Session-based USE graph is not initialized.")
            arr = _USE_SESS.run(_USE_EMB_OP, feed_dict={_USE_INPUT: batch})

        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(batch):
            raise ValueError("USE returned an unexpected embedding batch shape.")
        _USE_INFERENCE_CALLS += 1
        _USE_ENCODED_SENTENCES += len(batch)
        for sent, vec in zip(batch, arr):
            _USE_EMBED_CACHE[sent] = np.asarray(vec, dtype=np.float32)

    return np.asarray([_USE_EMBED_CACHE[s] for s in sentences], dtype=np.float32)


def warm_semantic_similarity_cache(
    original_tokens: Sequence[str],
    candidate_token_batches: Sequence[Sequence[str]],
) -> None:
    """Batch independent USE encodings before the existing scalar scoring loop."""
    if _SEMANTIC_BACKEND != "use" or not candidate_token_batches:
        return
    if _USE_MODEL is None:
        _load_use_model(_USE_CACHE_PATH)
    if _USE_MODEL is None and _FALLBACK_TO_EMBEDDING:
        return
    sentences = [_tokens_to_sentence(original_tokens)]
    sentences.extend(_tokens_to_sentence(tokens) for tokens in candidate_token_batches)
    _use_embeddings(sentences)


def get_semantic_similarity_stats() -> Dict[str, int]:
    return {
        "inference_calls": _USE_INFERENCE_CALLS,
        "encoded_sentences": _USE_ENCODED_SENTENCES,
        "cached_sentences": len(_USE_EMBED_CACHE),
        "batch_size": int(os.environ.get("GABO_USE_BATCH_SIZE", "32")),
    }


def _use_semantic_similarity(
    original_tokens: Sequence[str],
    adv_tokens: Sequence[str],
) -> float:
    sent_a = _tokens_to_sentence(original_tokens)
    sent_b = _tokens_to_sentence(adv_tokens)
    emb = _use_embeddings([sent_a, sent_b])
    if emb.ndim != 2 or emb.shape[0] < 2:
        return 0.0

    v1, v2 = emb[0], emb[1]
    denom = float(np.linalg.norm(v1)) * float(np.linalg.norm(v2)) + 1e-12
    sim = float(np.dot(v1, v2) / denom)
    return float(max(-1.0, min(1.0, sim)))


def mean_pool_embedding(tokens: Sequence[str], embedding_dict: Optional[Dict[str, Any]]) -> Optional[List[float]]:
    if not embedding_dict:
        return None

    vecs: List[Any] = []
    for tok in tokens:
        key = str(tok).lower()
        vec = embedding_dict.get(key)
        if vec is not None:
            vecs.append(vec)

    if len(vecs) == 0:
        return None

    dim = len(vecs[0])
    pooled = [0.0] * dim
    for vec in vecs:
        for i, value in enumerate(vec):
            pooled[i] += float(value)

    inv_n = 1.0 / len(vecs)
    for i in range(dim):
        pooled[i] *= inv_n
    return pooled


def cosine_similarity_from_vectors(
    vec_a: Optional[Sequence[float]],
    vec_b: Optional[Sequence[float]],
) -> float:
    if vec_a is None or vec_b is None:
        return 0.0
    if len(vec_a) != len(vec_b) or len(vec_a) == 0:
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        a = float(a)
        b = float(b)
        dot += a * b
        norm_a += a * a
        norm_b += b * b

    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0

    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def compute_embedding_semantic_similarity(
    original_tokens: Sequence[str],
    adv_tokens: Sequence[str],
    embedding_dict: Optional[Dict[str, Any]],
) -> float:
    orig_vec = mean_pool_embedding(original_tokens, embedding_dict)
    adv_vec = mean_pool_embedding(adv_tokens, embedding_dict)
    return float(cosine_similarity_from_vectors(orig_vec, adv_vec))


def compute_semantic_similarity(
    original_tokens: Sequence[str],
    adv_tokens: Sequence[str],
    embedding_dict: Optional[Dict[str, Any]],
) -> float:
    """
    统一语义相似度入口。

    如果 main.py 中设置 --sim-backend use，则这里返回 USE cosine similarity；
    否则返回原来的 mean word embedding cosine。
    embedding_dict 参数保留，是为了兼容已有调用；USE 模式下不会使用它。
    """
    if _SEMANTIC_BACKEND == "use":
        try:
            if _USE_MODEL is None:
                _load_use_model(_USE_CACHE_PATH)
            if _USE_MODEL is not None:
                return float(_use_semantic_similarity(original_tokens, adv_tokens))
        except Exception as e:
            if not _FALLBACK_TO_EMBEDDING:
                raise
            print(f"[Warn] USE similarity failed; fallback to embedding similarity. Error: {e}")

    return compute_embedding_semantic_similarity(original_tokens, adv_tokens, embedding_dict)


def compute_word_similarity(
    word_a: str,
    word_b: str,
    embedding_dict: Optional[Dict[str, Any]],
) -> float:
    if word_a == word_b:
        return 1.0
    if not embedding_dict:
        return 0.0

    vec_a = embedding_dict.get(str(word_a).lower())
    vec_b = embedding_dict.get(str(word_b).lower())
    return float(cosine_similarity_from_vectors(vec_a, vec_b))


# ==========================================================
# 目标模型 query
# ==========================================================
def query_classification(predictor, tokens: List[str], batch_size: int = 32):
    if predictor.__class__.__name__ == "CNNLSTMPredictor":
        outputs = predictor.predict([tokens], batch_size=batch_size)
    else:
        outputs = predictor.predict([tokens])

    pred = int(outputs["pred_labels"][0])
    conf = float(outputs["confidences"][0])
    probs = outputs["probs"][0]

    if hasattr(probs, "detach"):
        probs = probs.detach().cpu().tolist()

    return pred, conf, probs


def query_nli(predictor, premise_tokens: List[str], hypothesis_tokens: List[str]):
    probs = predictor.text_pred({
        "premises": [premise_tokens],
        "hypotheses": [hypothesis_tokens],
    })

    row = probs[0]
    if hasattr(row, "detach"):
        row_cpu = row.detach().cpu()
        pred = int(torch.argmax(row_cpu).item())
        conf = float(row_cpu[pred].item())
        probs_list = row_cpu.tolist()
    else:
        pred = int(torch.argmax(row).item())
        conf = float(row[pred].item())
        probs_list = row.tolist()

    return pred, conf, probs_list
