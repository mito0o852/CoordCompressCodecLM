"""Preprocessing and saved dictionary readers for the TinyStories experiment."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Callable, Sequence

from tokenizers import Tokenizer

BOS = "<|story|>"
EOS = "<|endoftext|>"


def clean_story(text: str, *, max_chars: int) -> str:
    text = text.replace("\r\n", "\n").strip()
    markers = [
        "\nQuestion:",
        "\nAnswer:",
        "\nThe moral",
        "\nMoral",
        "\nHow would you",
        "\nAnswered by:",
        "\nWhat is the best",
        "\nThe question is:",
    ]
    lower = text.lower()
    cut = len(text)
    for marker in markers:
        index = lower.find(marker.lower())
        if index != -1:
            cut = min(cut, index)
    text = text[:cut].strip()
    text = re.sub(r"(?:\s*The End\.\s*){2,}", "\nThe End.", text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].strip()
    if text and not text.endswith((".", "!", "?", '"')):
        text += "."
    return text + "\n"


def split_train_val(documents: Sequence[str], train_ratio: float) -> tuple[list[str], list[str]]:
    split_index = max(1, min(len(documents) - 1, int(len(documents) * train_ratio)))
    return list(documents[:split_index]), list(documents[split_index:])


def bpe_encode_story(tokenizer: Tokenizer, text: str) -> list[int]:
    return [
        tokenizer.token_to_id(BOS),
        *tokenizer.encode(text).ids,
        tokenizer.token_to_id(EOS),
    ]


@dataclass(frozen=True)
class Pair:
    ids: list[int]
    prefix_len: int
    response_bytes: int


def split_ids_for_response(ids: Sequence[int], *, prompt_fraction: float, min_prompt_tokens: int, min_response_tokens: int) -> tuple[list[int], list[int]]:
    if len(ids) < min_prompt_tokens + min_response_tokens:
        midpoint = max(1, len(ids) // 2)
    else:
        midpoint = int(len(ids) * prompt_fraction)
        midpoint = max(min_prompt_tokens, min(midpoint, len(ids) - min_response_tokens))
    return list(ids[:midpoint]), list(ids[midpoint:])


def make_pairs(
    bpe_docs: Sequence[Sequence[int]],
    *,
    encode_side: Callable[[Sequence[int]], list[int]],
    tokenizer,
    prompt_fraction: float,
    min_prompt_tokens: int,
    min_response_tokens: int,
    max_sequence_tokens: int,
) -> list[Pair]:
    pairs: list[Pair] = []
    eos_id = tokenizer.token_to_id(EOS)
    for ids in bpe_docs:
        prompt_bpe, response_bpe = split_ids_for_response(
            ids,
            prompt_fraction=prompt_fraction,
            min_prompt_tokens=min_prompt_tokens,
            min_response_tokens=min_response_tokens,
        )
        if len(prompt_bpe) >= max_sequence_tokens - min_response_tokens:
            prompt_bpe = prompt_bpe[: max_sequence_tokens - min_response_tokens]
        response_bpe = response_bpe[: max_sequence_tokens - len(prompt_bpe)]
        if len(response_bpe) < 2:
            continue
        if response_bpe[-1] != eos_id and ids[-1] == eos_id and len(response_bpe) == max_sequence_tokens - len(prompt_bpe):
            response_bpe[-1] = eos_id
        prompt = encode_side(prompt_bpe)
        response = encode_side(response_bpe)
        if len(prompt) < 1 or len(response) < 2:
            continue
        max_response = max_sequence_tokens - len(prompt)
        if max_response < 2:
            continue
        if len(response) > max_response:
            response = response[:max_response]
            if eos_id not in response:
                response[-1] = eos_id
        response_text_ids = [token_id for token_id in response_bpe if token_id != eos_id]
        response_text = tokenizer.decode(response_text_ids, skip_special_tokens=True)
        pairs.append(Pair(ids=prompt + response, prefix_len=len(prompt), response_bytes=len(response_text.encode("utf-8", errors="replace"))))
    return pairs


@dataclass(frozen=True)
class IdNode:
    node_id: int
    expansion: tuple[int, ...]
    frequency: int


class IdCoordinateUniverse:
    def __init__(self, base_vocab_size: int, nodes: list[IdNode]) -> None:
        self.base_vocab_size = base_vocab_size
        self.nodes = nodes
        self.by_id = {node.node_id: node for node in nodes}
        self.by_expansion = {node.expansion: node for node in nodes}
        self.lengths = sorted({len(node.expansion) for node in nodes}, reverse=True)

    def encode_ids(self, ids: Sequence[int]) -> list[int]:
        output: list[int] = []
        index = 0
        while index < len(ids):
            matched: IdNode | None = None
            for length in self.lengths:
                if index + length > len(ids):
                    continue
                matched = self.by_expansion.get(tuple(ids[index:index + length]))
                if matched is not None:
                    break
            if matched is None:
                output.append(ids[index])
                index += 1
            else:
                output.append(matched.node_id)
                index += len(matched.expansion)
        return output

    def expand_id(self, token_id: int, output: list[int]) -> None:
        node = self.by_id.get(token_id)
        if node is None:
            output.append(token_id)
            return
        for child_id in node.expansion:
            self.expand_id(child_id, output)

    def decode_ids(self, ids: Sequence[int]) -> list[int]:
        output: list[int] = []
        for token_id in ids:
            self.expand_id(token_id, output)
        return output


def load_universe(path: Path) -> IdCoordinateUniverse:
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodes = [
        IdNode(
            node_id=int(node["node_id"]),
            expansion=tuple(int(value) for value in node["expansion"]),
            frequency=int(node["frequency"]),
        )
        for node in payload["nodes"]
    ]
    return IdCoordinateUniverse(base_vocab_size=int(payload["base_vocab_size"]), nodes=nodes)
