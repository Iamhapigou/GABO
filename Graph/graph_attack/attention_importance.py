from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence
from transformers import AutoTokenizer, BertModel
import torch

@dataclass
class AttentionImportanceConfig:
    max_length: int = 256
    aggregation: str = "rollout"          # rollout / raw_last_layer / raw_mean
    head_fusion: str = "mean"             # mean / max
    layer_fusion: str = "mean"            # mean / last
    discard_special_tokens: bool = True
    use_attackable_only: bool = True
    normalize: bool = True
    add_residual: bool = True             # rollout 常见做法：A <- (A + I)
    rollout_start_layer: int = 0

class AttentionImportanceScorer:
    """
    计算基于 Transformer attention 的 token importance。

    输出:
        Dict[int, float]
    其中 key 为原句 token position（与你的词图节点编号保持一致），
    value 为归一化后的 attention importance。
    """
    def __init__(self, model_name: str = 'bert-base-uncased', device: str = "cpu",
                 config: Optional[AttentionImportanceConfig] = None) -> None:
        self.device = torch.device(device)
        self.config = config or AttentionImportanceConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = BertModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def _fuse_heads(self, attn: torch.Tensor) -> torch.Tensor:
        """
        attn: [num_heads, seq_len, seq_len]
        return: [seq_len, seq_len]
        """
        if self.config.head_fusion == "mean":
            return attn.mean(dim=0)
        elif self.config.head_fusion == "max":
            return attn.max(dim=0).values
        else:
            raise ValueError(f"Unsupported head_fusion: {self.config.head_fusion}")

    def _normalize_rows(self, mat: torch.Tensor) -> torch.Tensor:
        row_sum = mat.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return mat / row_sum

    def _compute_rollout(self, attentions: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        attentions: tuple of [1, num_heads, seq_len, seq_len] for each layer
        return:
            rollout matrix [seq_len, seq_len]
        """
        # 去 batch 维，并融合多头
        fused_layers: List[torch.Tensor] = []
        for layer_attn in attentions:
            a = layer_attn[0]                       # [heads, L, L]
            a = self._fuse_heads(a)                # [L, L]

            if self.config.add_residual:
                eye = torch.eye(a.size(0), device=a.device, dtype=a.dtype)
                a = a + eye

            a = self._normalize_rows(a)
            fused_layers.append(a)

        result = fused_layers[self.config.rollout_start_layer]
        for i in range(self.config.rollout_start_layer + 1, len(fused_layers)):
            result = fused_layers[i] @ result

        return result

    def _compute_raw_attention_score(self, attentions: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        返回每个 subword token 的原始 attention 分数 [seq_len]
        用列和表示“被其它 token 关注了多少”。
        """
        fused_per_layer: List[torch.Tensor] = []
        for layer_attn in attentions:
            a = layer_attn[0]                       # [heads, L, L]
            a = self._fuse_heads(a)                # [L, L]
            fused_per_layer.append(a)

        if self.config.aggregation == "raw_last_layer":
            mat = fused_per_layer[-1]
        elif self.config.aggregation == "raw_mean":
            if self.config.layer_fusion == "mean":
                mat = torch.stack(fused_per_layer, dim=0).mean(dim=0)
            elif self.config.layer_fusion == "last":
                mat = fused_per_layer[-1]
            else:
                raise ValueError(f"Unsupported layer_fusion: {self.config.layer_fusion}")
        else:
            raise ValueError(f"Unsupported aggregation for raw score: {self.config.aggregation}")

        # 每个 token 被其它 token 注意到的总量：按列求和
        score = mat.sum(dim=0)
        return score

    def _build_subword_to_word_map(self, encoding, processed) -> Dict[int, int]:
        """
        建立:
            subword_index -> 原句 token index
        优先使用 fast tokenizer 的 word_ids()。
        若不可用，则退化为 offsets + 空格切分近似，不推荐。
        """
        sub2word: Dict[int, int] = {}

        # 方案 1：fast tokenizer 的 word_ids
        if hasattr(encoding, "word_ids"):
            word_ids = encoding.word_ids(batch_index=0)
            for sub_idx, wid in enumerate(word_ids):
                if wid is None:
                    continue
                # 这里默认 tokenizer 输入是 processed.tokens 且 is_split_into_words=True
                sub2word[sub_idx] = int(wid)
            return sub2word

        raise ValueError(
            "Tokenizer encoding does not support word_ids(). "
            "Please use a fast tokenizer and tokenize with is_split_into_words=True."
        )

    def _aggregate_subword_scores_to_word(
        self,
        subword_scores: torch.Tensor,
        sub2word: Dict[int, int],
        processed,
    ) -> Dict[int, float]:
        """
        把 subword 分数聚合到原词位置。
        聚合方式：sum
        """
        word_scores: Dict[int, float] = {}

        for sub_idx, word_idx in sub2word.items():
            if word_idx < 0 or word_idx >= len(processed.tokens):
                continue
            val = float(subword_scores[sub_idx].item())
            word_scores[word_idx] = word_scores.get(word_idx, 0.0) + val

        if self.config.use_attackable_only:
            attackable = set(processed.attackable_token_indices)
            word_scores = {k: v for k, v in word_scores.items() if k in attackable}

        if self.config.normalize and word_scores:
            z = sum(word_scores.values())
            if z > 0:
                word_scores = {k: v / z for k, v in word_scores.items()}

        return word_scores

    # ========= 主函数 =========

    @torch.no_grad()
    def score(self, processed) -> Dict[int, float]:
        """
        processed: 你的 ProcessedText
        return: Dict[token_position, importance]
        """
        # 用原词列表送入 tokenizer，确保 word_ids 能和原词位置对齐
        encoding = self.tokenizer(
            processed.tokens,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
            return_attention_mask=True,
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )

        attentions = outputs.attentions
        if attentions is None:
            raise ValueError("Model did not return attentions. Make sure output_attentions=True.")

        # Hugging Face: attentions 为 tuple，每层一个 [B, H, L, L]
        if self.config.aggregation == "rollout":
            rollout = self._compute_rollout(attentions)   # [L, L]

            # 用列和表示最终输入 token 被全网络传播关注到的程度
            subword_scores = rollout.sum(dim=0)          # [L]
        elif self.config.aggregation in {"raw_last_layer", "raw_mean"}:
            subword_scores = self._compute_raw_attention_score(attentions)
        else:
            raise ValueError(f"Unsupported aggregation: {self.config.aggregation}")

        # 去掉 padding 影响
        valid_len = int(attention_mask[0].sum().item())
        subword_scores = subword_scores[:valid_len]

        sub2word = self._build_subword_to_word_map(encoding, processed)
        word_scores = self._aggregate_subword_scores_to_word(
            subword_scores=subword_scores,
            sub2word=sub2word,
            processed=processed,
        )

        return word_scores