"""Byte-level BPE tokenizer used by both experiment representations."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


UNK = "<|unknown|>"
BOS = "<|document|>"
EOS = "<|endoftext|>"


class TextTokenizer:
    """Train, persist, and use the shared baseline tokenizer.

    The tokenizer is byte-level BPE, so any UTF-8 text can be represented
    without an application-specific vocabulary. Coordinate compression is
    applied to the resulting token IDs; it never changes the tokenizer's
    decoding semantics.

    Args:
        tokenizer: Backing Hugging Face ``tokenizers.Tokenizer`` instance.
    """

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        # User text may literally spell a boundary. Only encode() inserts
        # control IDs, so decoding can remove them without dropping that text.
        self._tokenizer.encode_special_tokens = True
        self._validate_special_tokens()

    @classmethod
    def train(
        cls,
        documents: Iterable[str],
        *,
        vocab_size: int,
        min_frequency: int = 2,
        use_regex: bool = True,
    ) -> "TextTokenizer":
        """Train a byte-level BPE tokenizer.

        Args:
            documents: Training documents. The iterable is consumed once.
            vocab_size: Requested maximum vocabulary size.
            min_frequency: Minimum pair frequency accepted by BPE training.
            use_regex: Split into ByteLevel pieces before learning merges.
                Disable to allow merges anywhere within each document.

        Returns:
            A tokenizer ready for document encoding and exact text decoding.
        """

        tokenizer = Tokenizer(BPE(unk_token=UNK))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=use_regex)
        tokenizer.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=[UNK, BOS, EOS],
            initial_alphabet=ByteLevel.alphabet(),
        )
        tokenizer.train_from_iterator(documents, trainer=trainer)
        return cls(tokenizer)

    @classmethod
    def load(cls, path: str | Path) -> "TextTokenizer":
        """Load a tokenizer artifact created by :meth:`save`."""

        return cls(Tokenizer.from_file(str(path)))

    @property
    def vocab_size(self) -> int:
        """Return the complete tokenizer vocabulary size."""

        return self._tokenizer.get_vocab_size()

    @property
    def bos_id(self) -> int:
        """Return the beginning-of-document token ID."""

        return self._require_id(BOS)

    @property
    def eos_id(self) -> int:
        """Return the end-of-document token ID."""

        return self._require_id(EOS)

    def encode(self, text: str, *, boundaries: bool = True) -> list[int]:
        """Encode text into BPE IDs.

        Args:
            text: Unicode text to encode.
            boundaries: Add document start and end IDs when true.

        Returns:
            Integer token IDs accepted by the baseline model.
        """

        ids = self._tokenizer.encode(text).ids
        if boundaries:
            return [self.bos_id, *ids, self.eos_id]
        return ids

    def decode(self, ids: Sequence[int], *, remove_boundaries: bool = True) -> str:
        """Decode BPE IDs back to text.

        Args:
            ids: IDs produced by this tokenizer or a decoded coordinate stream.
            remove_boundaries: Remove BOS and EOS IDs before text decoding.

        Returns:
            Human-readable Unicode text.
        """

        values = list(ids)
        if remove_boundaries:
            boundaries = {self.bos_id, self.eos_id}
            values = [token_id for token_id in values if token_id not in boundaries]
        return self._tokenizer.decode(values, skip_special_tokens=False)

    def save(self, path: str | Path) -> None:
        """Write the tokenizer JSON artifact to ``path``."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(destination))

    def _require_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"tokenizer is missing required special token {token!r}")
        return token_id

    def _validate_special_tokens(self) -> None:
        self._require_id(UNK)
        self._require_id(BOS)
        self._require_id(EOS)
