import pandas as pd
import numpy as np
import sys
print("PYTHON:", sys.executable)

VALID_INDICATORS = {"t", "a", "v", "ta", "tv", "av", "tav"}


def normalize_indicator(value):
    """
    Convert raw indicator strings like:
      't a v', 't a ', ' a v', 't', ''
    into canonical forms:
      'tav', 'ta', 'av', 't', None

    Rules:
    - empty / NaN -> None
    - remove spaces
    - lowercase
    - deduplicate letters
    - sort in canonical t-a-v order
    """
    if pd.isna(value):
        return None

    s = str(value).strip().lower()
    if s == "":
        return None

    # remove all spaces
    s = s.replace(" ", "")

    # keep only t/a/v
    chars = [ch for ch in s if ch in {"t", "a", "v"}]
    if len(chars) == 0:
        return None

    # deduplicate while forcing canonical order t -> a -> v
    char_set = set(chars)
    ordered = "".join([ch for ch in ["t", "a", "v"] if ch in char_set])

    if ordered not in VALID_INDICATORS:
        raise ValueError(f"Invalid normalized indicator: raw={value!r}, normalized={ordered!r}")

    return ordered


def clean_csv(input_csv, output_csv):
    df = pd.read_csv(input_csv)

    # rename columns
    rename_map = {
        "certainty_1": "certainty",
        "certainty_2": "indicator",
    }
    df = df.rename(columns=rename_map)

    # make sure required columns exist
    required = ["id", "sarcasm_label", "certainty", "indicator", "speaker", "gender", "transcription"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after renaming: {missing}")

    # normalize indicator
    df["indicator"] = df["indicator"].apply(normalize_indicator)

    # normalize certainty
    # keep certainty only for sarcastic rows; non-sarcasm can stay empty
    def clean_certainty(row):
        y = row["sarcasm_label"]
        c = row["certainty"]

        if pd.isna(y):
            return np.nan

        y = float(y)

        if y == 0.0:
            return np.nan  # leave empty for non-sarcasm
        else:
            if pd.isna(c):
                return np.nan
            return float(c)

    df["certainty"] = df.apply(clean_certainty, axis=1)

    # optional consistency checks
    # 1) sarcastic rows should have certainty
    bad_cert = df[(df["sarcasm_label"] == 1) & (df["certainty"].isna())]
    if len(bad_cert) > 0:
        print(f"Warning: {len(bad_cert)} sarcastic rows have missing certainty")

    # 2) sarcastic rows should have indicator
    bad_ind = df[(df["sarcasm_label"] == 1) & (df["indicator"].isna())]
    if len(bad_ind) > 0:
        print(f"Warning: {len(bad_ind)} sarcastic rows have missing indicator")

    # save cleaned CSV
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"Saved cleaned CSV to: {output_csv}")
    print("Column names:", list(df.columns))
    print("\nIndicator value counts:")
    print(df["indicator"].value_counts(dropna=False))
    print("\nPreview:")
    print(df.head(10))


if __name__ == "__main__":
    input_csv = "raw_data.csv"                  # change this
    output_csv = "raw_data_cleaned.csv"         # change this if you want
    clean_csv(input_csv, output_csv)