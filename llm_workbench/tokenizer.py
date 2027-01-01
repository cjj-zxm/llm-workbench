"""
encode(text) → ID 列表。把故事或提示词变成模型可以读取的数字。
decode(token_ids) → 文本。把生成出来的 ID 转回可阅读文字。训练和生成使用同一份分词器。
先接现成分词器跑通。之后增加 train_bpe(texts, vocab_size) → 词表和合并规则，再用自己写的 encode、
decode 替换。
"""

from collections import Counter


def train_bpe(texts: list[str], vocab_size: int):
    vocab = {i: bytes([i]) for i in range(256)}

    word_freq = Counter()
    for text in texts:
        ids = tuple(text.encode("utf-8"))
        if ids:
            word_freq[ids] += 1

    next_id = 256
    merges = []

    while next_id < vocab_size:
        pair_freq = Counter()
        for ids, freq in word_freq.items():
            for i in range(len(ids) - 1):
                pair_freq[(ids[i], ids[i + 1])] += freq
        if not pair_freq:
            break
        best_pair = max(pair_freq, key=lambda p: (pair_freq[p], p))
        a, b = best_pair
        new_id = next_id
        merges.append((a, b, new_id))
        vocab[new_id] = vocab[a] + vocab[b]
        next_id += 1

        new_word_freq = Counter()
        for ids, freq in word_freq.items():
            merged = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            new_word_freq[tuple(merged)] += freq
        word_freq = new_word_freq

    return vocab, merges


def encode(text: str, vocab: dict[int, bytes], merges: list[tuple[int, int, int]]):
    rank = {}
    byte2id = {}
    for i, (a, b, new_id) in enumerate(merges):
        rank[(a, b)] = (i, new_id)
    for id_, b in vocab.items():
        if len(b) == 1:
            byte2id[b[0]] = id_
    ids = [byte2id[b] for b in text.encode("utf-8")]
    while len(ids) > 1:
        best_rank = float("inf")
        new_id = -1
        best_i = -1
        for i in range(len(ids) - 1):
            entry = rank.get((ids[i], ids[i + 1]))
            if entry is not None and best_rank > entry[0]:
                best_rank, new_id = entry
                best_i = i
        if best_i == -1:
            break
        ids[best_i : best_i + 2] = [new_id]
    return ids


def decode(token_ids: list[int], vocab: dict[int, bytes]):
    byte_list = [vocab[t] for t in token_ids]
    byte_list = b"".join(byte_list)
    return byte_list.decode("utf-8")
