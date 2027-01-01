"""
负责把已经分好词的 token ID 切成模型训练用的样本。
给定 token 列表、起始位置和长度，返回一组输入和标签。 单条样本切对了，再把多条样本堆成一个 batch。
"""


def get_training_sample(token_ids, start, seq_len):
    """
    reutrn (input_ids, labels)
    """
    return token_ids[start : start + seq_len], token_ids[
        start + 1 : start + 1 + seq_len
    ]
