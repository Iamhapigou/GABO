from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import spacy
from spacy.tokens import Doc

from data.sample import RawSample, ProcessedSample, ProcessedText

class TextPreprocessor:
    """
    1. Tokenization
    2. Lowercase conversion
    3. POS tagging
    4. Dependency parsing
    5. POS-based syntactic filtering
    """
    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        allowed_pos: Optional[Sequence[str]] = None,
        min_token_len: int = 2,
        filter_stopwords: bool = True,
        filter_punct: bool = True,
        filter_num: bool = True,
        filter_propn: bool = False,
    ) -> None:
        self.allowed_pos = set(allowed_pos or ["NOUN", "VERB", "ADJ", "ADV", "PROPN"])
        self.min_token_len = min_token_len
        self.filter_stopwords = filter_stopwords
        self.filter_punct = filter_punct
        self.filter_num = filter_num
        self.filter_propn = filter_propn

        try:
            self.nlp = spacy.load(spacy_model)
        except OSError as e:
            raise OSError(
                f"Cannot load spaCy model: {spacy_model}. "
                f"Run: python -m spacy download {spacy_model}"
            ) from e

    def _is_attackable_token(self, tok) -> bool:
        text = tok.text.strip()

        if not text:
            return False
        if tok.is_space:
            return False
        if self.filter_punct and tok.is_punct:
            return False
        if self.filter_num and (tok.like_num or tok.pos_ == "NUM"):
            return False
        if self.filter_stopwords and tok.is_stop:
            return False
        if self.filter_propn and tok.pos_ == "PROPN":
            return False
        if len(text) < self.min_token_len:
            return False
        if not tok.is_alpha:
            return False
        if tok.pos_ not in self.allowed_pos:
            return False
        return True

    def _build_processed_text(self, doc) -> ProcessedText:
        tokens = [tok.text for tok in doc]
        lower_tokens = [tok.text.lower() for tok in doc]
        lemmas = [tok.lemma_.lower() for tok in doc]
        pos_tags = [tok.pos_ for tok in doc]
        dep_tags = [tok.dep_ for tok in doc]
        head_ids = [tok.head.i for tok in doc]
        is_alpha = [tok.is_alpha for tok in doc]
        is_stop = [tok.is_stop for tok in doc]
        attackable_mask = [self._is_attackable_token(tok) for tok in doc]
        attackable_token_indices = [
            i for i, flag in enumerate(attackable_mask) if flag
        ]

        return ProcessedText(
            raw_text=doc.text,
            tokens=tokens,
            lower_tokens=lower_tokens,
            lemmas=lemmas,
            pos_tags=pos_tags,
            dep_tags=dep_tags,
            head_ids=head_ids,
            is_alpha=is_alpha,
            is_stop=is_stop,
            attackable_mask=attackable_mask,
            attackable_token_indices=attackable_token_indices,
        )

    def _run_pipeline_on_doc(self, doc):
        for pipe_name in self.nlp.pipe_names:
            pipe = self.nlp.get_pipe(pipe_name)
            doc = pipe(doc)
        return doc

    def process_text(self, text: str) -> ProcessedText:
        doc = self.nlp(text)
        return self._build_processed_text(doc)

    def process_tokens(self, tokens: Sequence[str]) -> ProcessedText:
        doc = Doc(self.nlp.vocab, words=list(tokens))
        doc = self._run_pipeline_on_doc(doc)
        return self._build_processed_text(doc)

    def process_sample(self, sample: RawSample) -> ProcessedSample:
        processed = self.process_text(sample.text)
        return ProcessedSample(
            sample_id=sample.sample_id,
            text=sample.text,
            label=sample.label,
            task_type=sample.task_type,
            processed=processed,
            meta=sample.meta,
        )

    def process_samples(
        self,
        samples: Iterable[RawSample],
        batch_size: int = 32,
    ) -> List[ProcessedSample]:
        samples = list(samples)
        texts = [s.text for s in samples]

        processed_docs = [
            self._build_processed_text(doc)
            for doc in self.nlp.pipe(texts, batch_size=batch_size)
        ]

        outputs: List[ProcessedSample] = []
        for sample, processed in zip(samples, processed_docs):
            outputs.append(
                ProcessedSample(
                    sample_id=sample.sample_id,
                    text=sample.text,
                    label=sample.label,
                    task_type=sample.task_type,
                    processed=processed,
                    meta=sample.meta,
                )
            )
        return outputs