from .common import common
from datasets import load_dataset

def load_dataset_with(dataset_name):
    if dataset_name == "wmt24pp":
        return get_wmt24pp_dataset()
    elif dataset_name == "amni":
        return get_amni_dataset()
    elif dataset_name == "bsd":
        return get_bsd_dataset()
    elif dataset_name == "hpprc/alt-parallel-en-ja":
        return get_alt_parallel_en_ja_dataset()
    elif dataset_name == "NilanE/ParallelFiction-Ja_En-100k":
        return get_narou_dataset()
    elif dataset_name == "nntsuzu/TEDtalk-en-ja":
        return get_ted_talk_dataset()
    else:
        raise ValueError(f"Invalid dataset name: {dataset_name}")
    

def get_alt_parallel_en_ja_dataset():
    dataset = load_dataset("hpprc/alt-parallel-en-ja")


    dataset = dataset.map(common.convert_to_chatml)

    dataset_train = dataset["train"]
    dataset_eval = dataset["validation"]

    return dataset_train, dataset_eval

def get_amni_dataset():
    dataset = load_dataset("Amani27/massive_translation_dataset")

    # rename columns to "en" and "ja"
    dataset = dataset.rename_column("en_US", "en")
    dataset = dataset.rename_column("ja_JP", "ja")

    print(dataset["train"][0])

    dataset = dataset.map(common.convert_to_chatml)

    dataset_train = dataset["train"].select(range(11000))
    dataset_eval = dataset["validation"].select(range(2000))

    return dataset_train, dataset_eval

def get_bsd_dataset():
    dataset = load_dataset("ryo0634/bsd_ja_en")

    dataset = dataset.rename_column("en_sentence", "en")
    dataset = dataset.rename_column("ja_sentence", "ja")

    dataset = dataset.map(common.convert_to_chatml)

    dataset_train = dataset["train"]
    dataset_eval = dataset["validation"]

    return dataset_train, dataset_eval

def get_wmt24pp_dataset():
    dataset = load_dataset("google/wmt24pp", "en-ja_JP")

    dataset = dataset.map(
    common.sentence_split_converter,
        batched=True,
        remove_columns=list(dataset["train"].column_names),
    )

    dataset = dataset.map(common.convert_to_chatml)

    dataset_train = dataset["train"].select(range(1500))
    dataset_eval = dataset["train"].select(range(1500, 1500 + 149))

    return dataset_train, dataset_eval

def get_narou_dataset():
    dataset = load_dataset("NilanE/ParallelFiction-Ja_En-100k")

    dataset = dataset["train"].select(range(20000))
    dataset = dataset.rename_column("trg", "en")
    dataset = dataset.rename_column("src", "ja")
    dataset = dataset.map(common.sentence_split_converter, batched=True, remove_columns=list(dataset.column_names))
    # remove data that starts with "Chapter"
    dataset = dataset.filter(lambda x: not x["en"].startswith("Chapter"))
    # remove first and end double quotes if they exist just two
    def check_two_quotes(example):
        if example["en"].startswith('"') and example["en"].endswith('"'):
            example["en"] = example["en"][1:-1]
        if example["ja"].startswith('「') and example["ja"].endswith('」'):
            example["ja"] = example["ja"][1:-2]
        return example
    dataset = dataset.map(check_two_quotes)

    dataset = dataset.map(common.convert_to_chatml)

    dataset_train = dataset.select(range(48000))
    dataset_eval = dataset.select(range(48000, 50000))

    return dataset_train, dataset_eval



def get_ted_talk_dataset():
    dataset = load_dataset("nntsuzu/TEDtalk-en-ja")
    dataset = dataset["train"]
    print(dataset[0])

    dataset = dataset.map(lambda x: {"en": x["translation"]["en"], "ja": x["translation"]["ja"]})

    dataset = dataset.map(common.convert_to_chatml)

    dataset_train = dataset.select(range(10000))
    dataset_eval = dataset.select(range(10000, 10000 + 1000))

    return dataset_train, dataset_eval