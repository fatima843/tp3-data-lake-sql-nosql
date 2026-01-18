import argparse
import io
from datetime import datetime, timezone
import os
import boto3
from botocore.config import Config
import pandas as pd
import pymysql


def _s3_client():
    # LocalStack S3 client (explicit creds for reliability)
    return boto3.client(
        "s3",
        endpoint_url="http://localhost:4566",
        aws_access_key_id="root",
        aws_secret_access_key="root",
        region_name="us-east-1",
        config=Config(signature_version="s3v4"),
    )


def _download_raw_csv(bucket_raw: str, key: str) -> pd.DataFrame:
    s3 = _s3_client()
    print(f"[INFO] Downloading s3://{bucket_raw}/{key} (LocalStack) ...")
    obj = s3.get_object(Bucket=bucket_raw, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Required cleaning (per TP): remove duplicates and empty lines. :contentReference[oaicite:2]{index=2}
    Assumes input contains at least a text column (usually 'text').
    """
    # Find a text column
    if "text" in df.columns:
        text_col = "text"
    else:
        # fallback: use first column
        text_col = df.columns[0]
        df = df.rename(columns={text_col: "text"})
        text_col = "text"

    out = df.copy()

    # Normalize
    out[text_col] = out[text_col].astype(str).str.replace("\r\n", "\n").str.strip()

    # Remove empty lines
    out = out[out[text_col] != ""]
    out = out[out[text_col].notna()]

    # Remove duplicates by text
    out = out.drop_duplicates(subset=[text_col])

    # Optional split column if exists (from your unpack step)
    if "split" not in out.columns:
        out["split"] = None

    out = out[["text", "split"]].reset_index(drop=True)
    return out


def _mysql_connect(host: str, user: str, password: str, db_name: str, port: int):
    return pymysql.connect(
        host=host,
        user=user,
        password=password,
        database=db_name,
        port=port,
        charset="utf8mb4",
        autocommit=False,
        cursorclass=pymysql.cursors.Cursor,
    )


def _create_table_if_not_exists(conn):
    """
    Create texts table if it doesn’t exist (required). :contentReference[oaicite:3]{index=3}
    """
    create_sql = """
    CREATE TABLE IF NOT EXISTS texts (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        text LONGTEXT NOT NULL,
        split_name VARCHAR(16) NULL,
        inserted_at DATETIME NOT NULL
    ) CHARACTER SET utf8mb4;
    """
    with conn.cursor() as cur:
        cur.execute(create_sql)
    conn.commit()


def _insert_rows(conn, df: pd.DataFrame, batch_size: int = 2000):
    """
    Insert cleaned data into texts table (required). :contentReference[oaicite:4]{index=4}
    Uses batch inserts for speed.
    """
    insert_sql = """
    INSERT INTO texts (text, split_name, inserted_at)
    VALUES (%s, %s, %s)
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None)

    total = len(df)
    print(f"[INFO] Inserting {total:,} rows into MySQL in batches of {batch_size} ...")

    with conn.cursor() as cur:
        for start in range(0, total, batch_size):
            chunk = df.iloc[start:start + batch_size]
            values = [(row["text"], row["split"], now) for _, row in chunk.iterrows()]
            cur.executemany(insert_sql, values)
            conn.commit()
            if start == 0 or (start + batch_size) % (batch_size * 10) == 0:
                print(f"[INFO] Inserted {min(start + batch_size, total):,}/{total:,} rows")


def _validate(conn):
    """
    Verification query (required example). :contentReference[oaicite:5]{index=5}
    """
    query = "SELECT COUNT(*) FROM texts WHERE text IS NOT NULL;"
    with conn.cursor() as cur:
        cur.execute(query)
        (count,) = cur.fetchone()
    print(f"[INFO] Validation: Number of valid rows in texts = {count:,}")


def preprocess_to_staging(
    bucket_raw: str,
    input_file: str,
    db_host: str,
    db_user: str,
    db_password: str,
    db_name: str,
    db_port: int,
    batch_size: int,
    max_rows: int | None,
    truncate_table: bool,
):
    # 1) Download from raw bucket :contentReference[oaicite:6]{index=6}
    raw_df = _download_raw_csv(bucket_raw, input_file)
    print(f"[INFO] Raw rows: {len(raw_df):,}")

    # 2) Clean duplicates + empty lines :contentReference[oaicite:7]{index=7}
    cleaned = _clean_dataframe(raw_df)
    print(f"[INFO] Cleaned rows (after de-dup + empty removal): {len(cleaned):,}")

    # Optional: demo speed
    if max_rows is not None:
        cleaned = cleaned.head(max_rows).reset_index(drop=True)
        print(f"[INFO] Using max_rows={max_rows:,}. Rows now: {len(cleaned):,}")

    # 3) Connect to MySQL (remote DB) :contentReference[oaicite:8]{index=8}
    print(f"[INFO] Connecting to MySQL: host={db_host} port={db_port} db={db_name} user={db_user}")
    conn = _mysql_connect(db_host, db_user, db_password, db_name, db_port)

    try:
        # 4) Create texts table if needed :contentReference[oaicite:9]{index=9}
        _create_table_if_not_exists(conn)

        # Optional: truncate for repeatable runs
        if truncate_table:
            print("[WARN] Truncating texts table (as requested)...")
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE texts;")
            conn.commit()

        # 5) Insert cleaned data :contentReference[oaicite:10]{index=10}
        _insert_rows(conn, cleaned, batch_size=batch_size)

        # 6) Validate insertion with query :contentReference[oaicite:11]{index=11}
        _validate(conn)

    finally:
        conn.close()
        print("[INFO] MySQL connection closed.")


def main():
    parser = argparse.ArgumentParser(
        description="Exercise 3: Download from raw bucket, clean, and load into MySQL staging table 'texts'."
    )
    parser.add_argument("--bucket_raw", required=True, help="Raw S3 bucket name (LocalStack), e.g. raw")
    parser.add_argument("--input_file", default="combined_raw.csv", help="Key in raw bucket, e.g. combined_raw.csv")

    parser.add_argument("--db_host", required=True, help="MySQL host, e.g. localhost")
    parser.add_argument("--db_user", required=True, help="MySQL user, e.g. root")
    parser.add_argument("--db_password", required=True, help="MySQL password, e.g. root")
    parser.add_argument("--db_name", required=True, help="MySQL database, e.g. staging")
    parser.add_argument("--db_port", type=int, default=3306, help="MySQL port, default 3306")

    parser.add_argument("--batch_size", type=int, default=2000, help="Insert batch size")
    parser.add_argument("--max_rows", type=int, default=None, help="Demo: limit number of rows loaded into MySQL")
    parser.add_argument("--truncate_table", action="store_true", help="If set, TRUNCATE texts table before insert")

    args = parser.parse_args()
    print("Starting preprocessing to staging...")
    print(f"Input file: {args.input_file}, Database: {args.db_name}")

    preprocess_to_staging(
        bucket_raw=args.bucket_raw,
        input_file=args.input_file,
        db_host=args.db_host,
        db_user=args.db_user,
        db_password=args.db_password,
        db_name=args.db_name,
        db_port=args.db_port,
        batch_size=args.batch_size,
        max_rows=args.max_rows,
        truncate_table=args.truncate_table,
        
    )


if __name__ == "__main__":
    main()



os.makedirs("artifacts", exist_ok=True)
with open("artifacts/staging_done.txt", "w") as f:
    f.write("Loaded cleaned data into MySQL staging.texts\n")
