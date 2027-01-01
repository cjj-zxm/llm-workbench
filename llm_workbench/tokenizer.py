"""
encode(text) → ID 列表。把故事或提示词变成模型可以读取的数字。
decode(token_ids) → 文本。把生成出来的 ID 转回可阅读文字。训练和生成使用同一份分词器。
先接现成分词器跑通。之后增加 train_bpe(texts, vocab_size) → 词表和合并规则，再用自己写的 encode、
decode 替换。
"""
