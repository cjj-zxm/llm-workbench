"""
负责把已经分好词的 token ID 切成模型训练用的样本。
给定 token 列表、起始位置和长度，返回一组输入和标签。 单条样本切对了，再把多条样本堆成一个 batch。
"""

from random import randint
import torch


def get_training_sample(token_ids, start, seq_len):
    """
    reutrn (input_ids, labels)
    """
    return token_ids[start : start + seq_len], token_ids[
        start + 1 : start + 1 + seq_len
    ]


def get_batch(token_ids, batch_size, seq_len):
    inputs = []
    labels = []
    for i in range(batch_size):
        index = randint(0, len(token_ids) - seq_len - 1)
        x, y = get_training_sample(token_ids, index, seq_len)
        inputs.append(x)
        labels.append(y)
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(
        labels, dtype=torch.long
    )
