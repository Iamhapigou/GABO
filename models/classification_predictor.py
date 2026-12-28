import os
from typing import List, Optional, Dict, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, SequentialSampler, TensorDataset
from train_classifier import Model
from BERT.tokenization import BertTokenizer
from BERT.modeling import BertForSequenceClassification

def _extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    """
    兼容多种 checkpoint 保存格式：
    1. 纯 state_dict
    2. {'state_dict': ...}
    3. {'model': ...}
    """
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
        if "model" in checkpoint and isinstance(checkpoint["model"], dict):
            return checkpoint["model"]
    return checkpoint

class CNNLSTMPredictor:
    """
    复用 HLBB 的 train_classifier.Model
    支持 CNN / LSTM 分类推理
    输入格式：List[List[str]]
    """
    def __init__(
        self,
        checkpoint_path: str,
        embedding_path: str,
        nclasses: int,
        cnn: bool = False,
        hidden_size: int = 150,
        depth: int = 1,
        dropout: float = 0.3,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cnn = cnn

        self.model = Model(
            embedding=embedding_path,
            hidden_size=hidden_size,
            depth=depth,
            dropout=dropout,
            cnn=cnn,
            nclasses=nclasses,
        ).to(self.device)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = _extract_state_dict(checkpoint)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def text_pred(self, tokenized_texts: List[List[str]], batch_size: int = 32) -> torch.Tensor:
        """
        返回 shape = [N, C] 的概率张量
        """
        with torch.no_grad():
            probs = self.model.text_pred(tokenized_texts, batch_size=batch_size)
        return probs

    def predict(self, tokenized_texts: List[List[str]], batch_size: int = 32) -> Dict[str, Any]:
        probs = self.text_pred(tokenized_texts, batch_size=batch_size)
        confs, preds = torch.max(probs, dim=-1)
        return {
            "probs": probs,
            "pred_labels": preds.cpu().tolist(),
            "confidences": confs.cpu().tolist(),
        }


class InputFeatures(object):
    def __init__(self, input_ids, input_mask, segment_ids):
        self.input_ids = input_ids
        self.input_mask = input_mask
        self.segment_ids = segment_ids

class ClassificationDatasetBERT:
    """
    单句分类版 BERT 数据包装
    逻辑直接参考 HLBB 的 classification_attack.py
    输入格式：List[List[str]]
    """
    def __init__(
        self,
        pretrained_dir: str,
        max_seq_length: int = 128,
        batch_size: int = 32,
        do_lower_case: bool = True,
    ) -> None:
        self.tokenizer = BertTokenizer.from_pretrained(
            pretrained_dir,
            do_lower_case=do_lower_case,
        )
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size

    def convert_examples_to_features(
        self,
        examples: List[List[str]],
        max_seq_length: int,
        tokenizer: BertTokenizer,
    ) -> List[InputFeatures]:
        features = []

        for text_a in examples:
            tokens_a = tokenizer.tokenize(" ".join(text_a))

            if len(tokens_a) > max_seq_length - 2:
                tokens_a = tokens_a[: max_seq_length - 2]

            tokens = ["[CLS]"] + tokens_a + ["[SEP]"]
            segment_ids = [0] * len(tokens)

            input_ids = tokenizer.convert_tokens_to_ids(tokens)
            input_mask = [1] * len(input_ids)

            padding = [0] * (max_seq_length - len(input_ids))
            input_ids += padding
            input_mask += padding
            segment_ids += padding

            assert len(input_ids) == max_seq_length
            assert len(input_mask) == max_seq_length
            assert len(segment_ids) == max_seq_length

            features.append(
                InputFeatures(
                    input_ids=input_ids,
                    input_mask=input_mask,
                    segment_ids=segment_ids,
                )
            )

        return features

    def transform_text(self, data: List[List[str]]) -> DataLoader:
        eval_features = self.convert_examples_to_features(
            data,
            self.max_seq_length,
            self.tokenizer,
        )

        all_input_ids = torch.tensor([f.input_ids for f in eval_features], dtype=torch.long)
        all_input_mask = torch.tensor([f.input_mask for f in eval_features], dtype=torch.long)
        all_segment_ids = torch.tensor([f.segment_ids for f in eval_features], dtype=torch.long)

        eval_data = TensorDataset(all_input_ids, all_input_mask, all_segment_ids)
        eval_sampler = SequentialSampler(eval_data)
        eval_dataloader = DataLoader(
            eval_data,
            sampler=eval_sampler,
            batch_size=self.batch_size,
        )
        return eval_dataloader


class BertClassificationPredictor(nn.Module):
    """
    分类任务 BERT predictor
    复用 HLBB 的 BERT.tokenization / BERT.modeling
    输入格式：List[List[str]]
    """

    def __init__(
        self,
        pretrained_dir: str,
        num_labels: int,
        max_seq_length: int = 128,
        batch_size: int = 32,
        device: Optional[str] = None,
    ) -> None:
        super(BertClassificationPredictor, self).__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size

        self.model = BertForSequenceClassification.from_pretrained(
            pretrained_dir,
            num_labels=num_labels,
        ).to(self.device)

        self.dataset = ClassificationDatasetBERT(
            pretrained_dir=pretrained_dir,
            max_seq_length=max_seq_length,
            batch_size=batch_size,
            do_lower_case=True,
        )

        self.model.eval()

    def text_pred(self, tokenized_texts: List[List[str]]) -> torch.Tensor:
        dataloader = self.dataset.transform_text(tokenized_texts)

        probs_all = []
        self.model.eval()

        with torch.no_grad():
            for input_ids, input_mask, segment_ids in dataloader:
                input_ids = input_ids.to(self.device)
                input_mask = input_mask.to(self.device)
                segment_ids = segment_ids.to(self.device)

                logits = self.model(input_ids, segment_ids, input_mask)
                probs = nn.functional.softmax(logits, dim=-1)
                probs_all.append(probs)

        return torch.cat(probs_all, dim=0)

    def predict(self, tokenized_texts: List[List[str]]) -> Dict[str, Any]:
        probs = self.text_pred(tokenized_texts)
        confs, preds = torch.max(probs, dim=-1)
        return {
            "probs": probs,
            "pred_labels": preds.cpu().tolist(),
            "confidences": confs.cpu().tolist(),
        }

def build_classification_predictor(
    model_type: str,
    checkpoint_path: Optional[str] = None,
    embedding_path: Optional[str] = "resource/glove.6B/glove.6B.200d.txt",
    pretrained_dir: Optional[str] = None,
    nclasses: Optional[int] = None,
    hidden_size: int = 150,
    depth: int = 1,
    dropout: float = 0.3,
    max_seq_length: int = 128,
    batch_size: int = 32,
    device: Optional[str] = None,
):
    model_type = model_type.lower()

    if model_type == "cnn":
        if checkpoint_path is None or embedding_path is None or nclasses is None:
            raise ValueError("CNN 需要 checkpoint_path / embedding_path / nclasses")
        return CNNLSTMPredictor(
            checkpoint_path=checkpoint_path,
            embedding_path=embedding_path,
            nclasses=nclasses,
            cnn=True,
            hidden_size=hidden_size,
            depth=depth,
            dropout=dropout,
            device=device,
        )

    elif model_type == "lstm":
        if checkpoint_path is None or embedding_path is None or nclasses is None:
            raise ValueError("LSTM 需要 checkpoint_path / embedding_path / nclasses")
        return CNNLSTMPredictor(
            checkpoint_path=checkpoint_path,
            embedding_path=embedding_path,
            nclasses=nclasses,
            cnn=False,
            hidden_size=hidden_size,
            depth=depth,
            dropout=dropout,
            device=device,
        )

    elif model_type == "bert":
        if pretrained_dir is None or nclasses is None:
            raise ValueError("BERT 需要 pretrained_dir / nclasses")
        return BertClassificationPredictor(
            pretrained_dir=pretrained_dir,
            num_labels=nclasses,
            max_seq_length=max_seq_length,
            batch_size=batch_size,
            device=device,
        )

    else:
        raise ValueError(f"Unsupported model_type: {model_type}")