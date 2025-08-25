import re

def sentence_split_converter(examples):
    """バッチ単位でセンテンス分割を行い、新しいサンプル群を返す。

    Args:
        examples (dict[str, list]): ``{"source": [...], "target": [...]}``

    Returns:
        dict[str, list]: フィルタ後の ``source`` と ``target``
    """

    new_sources = []
    new_targets = []

    for src, tgt in zip(examples["en"], examples["ja"]):
        # 英語側のセンテンス分割
        en_sentences = [s.strip() for s in re.split(r"\.\s+", src) if s.strip()]

        # 日本語側のセンテンス分割
        ja_sentences = [s.strip() for s in tgt.split("。") if s.strip()]

        # 分割数が一致しない場合はそのまま追加
        if len(en_sentences) != len(ja_sentences):
            new_sources.append(src)
            new_targets.append(tgt)

        # 新しいサンプルとして追加。句点を付与し直す
        for en, ja in zip(en_sentences, ja_sentences):
            new_sources.append(en + ".")
            new_targets.append(ja + "。")

    return {"en": new_sources, "ja": new_targets}


# ChatML 形式への変換関数
def convert_to_chatml(example):
    return {
        "conversations": [
            {"role": "system", "content": "translate below to Japanese"},
            {"role": "user", "content": example["en"]},
            {"role": "assistant", "content": example["ja"]},
        ]
    }
