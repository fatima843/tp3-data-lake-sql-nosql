
import os
import io
import glob
import argparse
import pandas as pd
import boto3
from botocore.config import Config


def _read_split_files(split_dir: str) -> pd.DataFrame:
    """
    Reads all files in a split directory and returns a DataFrame with one 'text' column.
    Supports:
      - CSV files with a 'text' column, OR a single unnamed column
      - TXT files (each line becomes one row)
    """
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    # Accept common formats; Wikitext might be stored as csv or txt depending on how you exported it
    patterns = [
        os.path.join(split_dir, "*.csv"),
        os.path.join(split_dir, "*.txt"),
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))

    if not files:
        raise FileNotFoundError(
            f"No .csv or .txt files found in {split_dir}. "
            f"Put your split files under train/dev/test as instructed. "
        )

    dfs = []
    for fp in sorted(files):
        ext = os.path.splitext(fp)[1].lower()
        if ext == ".csv":
            df = pd.read_csv(fp)

            # If it has a 'text' column (common when exported from HF datasets), use it
            if "text" in df.columns:
                df = df[["text"]]
            else:
                # Otherwise, assume first column contains text
                first_col = df.columns[0]
                df = df[[first_col]].rename(columns={first_col: "text"})

        elif ext == ".txt":
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                lines = [line.rstrip("\n") for line in f]
            df = pd.DataFrame({"text": lines})
        else:
            continue

        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)

    # Basic cleanup: remove empty/whitespace-only rows
    out["text"] = out["text"].astype(str)
    out["text"] = out["text"].str.strip()
    out = out[out["text"] != ""].reset_index(drop=True)

    return out


def unpack_to_raw(input_dir: str, bucket_name: str, output_file_name: str):
    """
    Combines train/dev/test split files from input_dir and uploads a single combined CSV
    to the raw bucket in LocalStack S3.

    Exercise requirement: Combine the train, test, and dev files and upload to raw bucket :contentReference[oaicite:1]{index=1}
    """
    train_dir = os.path.join(input_dir, "train")
    dev_dir = os.path.join(input_dir, "dev")
    test_dir = os.path.join(input_dir, "test")

    print(f"[INFO] Reading splits from: {input_dir}")

    train_df = _read_split_files(train_dir)
    train_df["split"] = "train"

    dev_df = _read_split_files(dev_dir)
    dev_df["split"] = "dev"

    test_df = _read_split_files(test_dir)
    test_df["split"] = "test"

    combined = pd.concat([train_df, dev_df, test_df], ignore_index=True)

    print("[INFO] Combined dataset:")
    print(f"  train rows: {len(train_df):,}")
    print(f"  dev rows:   {len(dev_df):,}")
    print(f"  test rows:  {len(test_df):,}")
    print(f"  total rows: {len(combined):,}")

    # LocalStack S3 client (explicit creds for reliability)
    s3 = boto3.client(
        "s3",
        endpoint_url="http://localhost:4566",
        aws_access_key_id="root",
        aws_secret_access_key="root",
        region_name="us-east-1",
        config=Config(signature_version="s3v4"),
    )

    # Write to bytes then upload (no need to write a big local file unless you want)
    csv_bytes = combined.to_csv(index=False).encode("utf-8")
    s3.put_object(Bucket=bucket_name, Key=output_file_name, Body=csv_bytes)

    print(f"[INFO] Uploaded combined file to s3://{bucket_name}/{output_file_name} (LocalStack)")


def main():
    parser = argparse.ArgumentParser(
        description="Combine WikiText V2 train/dev/test files and upload to LocalStack S3 raw bucket"
    )
    parser.add_argument("--input_dir", required=True, help="Path to data/raw (must contain train/dev/test subfolders)")
    parser.add_argument("--bucket_name", required=True, help="Target S3 bucket name (e.g., raw)")
    parser.add_argument("--output_file_name", required=True, help="Output filename in S3 (e.g., combined_raw.csv)")
    args = parser.parse_args()

    unpack_to_raw(args.input_dir, args.bucket_name, args.output_file_name)


if __name__ == "__main__":
    main()


os.makedirs("artifacts", exist_ok=True)
with open("artifacts/unpack_done.txt", "w") as f:
    f.write("Uploaded combined_raw.csv to raw bucket\n")
