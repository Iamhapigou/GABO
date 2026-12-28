from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import joblib
import lightgbm as lgb
import pandas as pd

DEFAULT_GBM_PARAMS: Dict[str, Any] = {
    "boosting_type": "gbdt",
    "objective": "binary",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}

@dataclass
class LightGBMSurrogate:
    model: lgb.LGBMClassifier
    feature_columns: List[str]
    model_dir: Path
    model_path: Path
    feature_columns_path: Path
    summary_path: Path
    init_train_csv: Optional[Path] = None
    model_params: Dict[str, Any] = field(default_factory=dict)
    base_train_df: Optional[pd.DataFrame] = None
    online_buffer: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        init_train_csv: Optional[str | Path] = None,
    ) -> "LightGBMSurrogate":
        model_dir = Path(model_dir)
        model_path = model_dir / "lightgbm_model.joblib"
        feature_columns_path = model_dir / "feature_columns.json"
        summary_path = model_dir / "train_summary.json"

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not feature_columns_path.exists():
            raise FileNotFoundError(f"Feature columns file not found: {feature_columns_path}")

        model = joblib.load(model_path)
        with open(feature_columns_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, dict) and "feature_columns" in payload:
            feature_columns = payload["feature_columns"]
        elif isinstance(payload, list):
            feature_columns = payload
        else:
            raise ValueError("feature_columns.json format is invalid")

        model_params = dict(DEFAULT_GBM_PARAMS)
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            if isinstance(summary, dict):
                model_params.update(summary.get("model_params", {}))

        base_train_df = None
        init_train_path = None
        if init_train_csv is not None:
            init_train_path = Path(init_train_csv)
            if init_train_path.exists():
                base_train_df = pd.read_csv(init_train_path)
                required = [c for c in feature_columns if c in base_train_df.columns] + ["label"]
                base_train_df = base_train_df.dropna(subset=required).reset_index(drop=True)
                base_train_df["label"] = base_train_df["label"].astype(int)

        return cls(
            model=model,
            feature_columns=feature_columns,
            model_dir=model_dir,
            model_path=model_path,
            feature_columns_path=feature_columns_path,
            summary_path=summary_path,
            init_train_csv=init_train_path,
            model_params=model_params,
            base_train_df=base_train_df,
        )

    def predict_proba(self, feature_rows: Sequence[Dict[str, Any]] | pd.DataFrame) -> List[float]:
        if isinstance(feature_rows, pd.DataFrame):
            df = feature_rows.copy()
        else:
            df = pd.DataFrame(feature_rows)

        missing = [col for col in self.feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns for prediction: {missing}")

        X = df[self.feature_columns]
        prob = self.model.predict_proba(X)[:, 1]
        return [float(x) for x in prob]

    def observe(
        self,
        labeled_rows: List[Dict[str, Any]],
        *,
        online_update: bool,
        update_every: int,
        persist_updated_model: bool,
    ) -> bool:
        if not online_update or len(labeled_rows) == 0:
            return False

        self.online_buffer.extend(labeled_rows)

        if update_every <= 0:
            return False
        if self.base_train_df is None:
            return False
        if len(self.online_buffer) < update_every:
            return False

        online_df = pd.DataFrame(self.online_buffer)
        required_cols = self.feature_columns + ["label"]
        for col in required_cols:
            if col not in online_df.columns:
                raise ValueError(f"Online update row missing required column: {col}")

        train_df = pd.concat(
            [self.base_train_df[required_cols], online_df[required_cols]],
            axis=0,
            ignore_index=True,
        )
        train_df = train_df.dropna(subset=required_cols).reset_index(drop=True)
        train_df["label"] = train_df["label"].astype(int)

        new_model = lgb.LGBMClassifier(**self.model_params)
        new_model.fit(train_df[self.feature_columns], train_df["label"])

        self.model = new_model
        self.base_train_df = train_df
        self.online_buffer = []

        if persist_updated_model:
            joblib.dump(self.model, self.model_path)

        return True


__all__ = [
    "DEFAULT_GBM_PARAMS",
    "LightGBMSurrogate",
]

# 基础工具
def replace_token(tokens: Sequence[str], idx: int, new_word: str) -> List[str]:
    adv = list(tokens)
    adv[idx] = new_word
    return adv

def diff_tokens_to_changes(
    original_tokens: Sequence[str],
    adv_tokens: Sequence[str],
) -> List[Tuple[int, str, str]]:
    changes: List[Tuple[int, str, str]] = []
    n = min(len(original_tokens), len(adv_tokens))
    for idx in range(n):
        old_word = str(original_tokens[idx])
        new_word = str(adv_tokens[idx])
        if old_word != new_word:
            changes.append((idx, old_word, new_word))
    return changes

def make_importance_map(ranked_scores: Sequence[Tuple[int, float]]) -> Dict[int, float]:
    return {int(idx): float(score) for idx, score in ranked_scores}

def get_attackable_count(processed: Any) -> int:
    if hasattr(processed, "attackable_token_indices") and processed.attackable_token_indices is not None:
        return len(processed.attackable_token_indices)
    return 0

def get_attackable_indices(processed: Any) -> List[int]:
    if hasattr(processed, "attackable_token_indices") and processed.attackable_token_indices is not None:
        return [int(x) for x in processed.attackable_token_indices]
    return []

