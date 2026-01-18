import os
import argparse
from datetime import datetime, timezone

import pymysql
from pymongo import MongoClient
from transformers import AutoTokenizer


def fetch_texts_from_mysql(
    host: str,
    user: str,
    password: str,
    db_name: str,
    port: int,
    max_rows: int | None,
):
    """
    Fetch cleaned texts from MySQL staging database.
    """
    print("[INFO] Connecting to MySQL staging database...")
    conn = pymysql.connect(
        host=host,
        user=user,
        password=password,
        database=db_name,
        port=port,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )

    try:
        with conn.cursor() as cur:
            sql = "SELECT id, text, split_name FROM texts WHERE text IS NOT NULL"
            if max_rows is not None:
                sql += f" LIMIT {max_rows}"

            cur.execute(sql)
            rows = cur.fetchall()

        print(f"[INFO] Retrieved {len(rows):,} rows from MySQL.")
        return rows

    finally:
        conn.close()
        print("[INFO] MySQL connection closed.")


def tokenize_and_insert(
    rows,
    mongo_uri: str,
    mongo_db: str,
    mongo_collection: str,
    model_name: str,
    max_length: int,
):
    """
    Tokenize text and insert documents into MongoDB curated collection.
    """
    print("[INFO] Connecting to MongoDB curated database...")
    mongo_client = MongoClient(mongo_uri)
    db = mongo_client[mongo_db]
    collection = db[mongo_collection]

    print(f"[INFO] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

# GPT-2 has no pad token by default; use EOS token for padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    inserted = 0
    now = datetime.now(timezone.utc)

    documents = []

    for row in rows:
        text = row["text"]

        tokens = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_attention_mask=True,
        )

        doc = {
            "source_id": row["id"],
            "text": text,
            "tokens": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "split": row.get("split_name"),
            "metadata": {
                "tokenizer": model_name,
                "processed_at": now,
                "source": "mysql_staging",
            },
        }

        documents.append(doc)
        inserted += 1

        # Insert in chunks to avoid memory issues
        if len(documents) >= 500:
            collection.insert_many(documents)
            documents.clear()

    if documents:
        collection.insert_many(documents)

    print(f"[INFO] Inserted {inserted:,} documents into MongoDB collection '{mongo_collection}'.")
    mongo_client.close()


def preprocess_to_curated(
    db_host: str,
    db_user: str,
    db_password: str,
    db_name: str,
    db_port: int,
    mongo_uri: str,
    mongo_db: str,
    mongo_collection: str,
    model_name: str,
    max_length: int,
    max_rows: int | None,
):
    """
    Exercise 4 main pipeline:
    SQL (MySQL) → tokenize → NoSQL (MongoDB)
    """
    # 1) Fetch from MySQL
    rows = fetch_texts_from_mysql(
        host=db_host,
        user=db_user,
        password=db_password,
        db_name=db_name,
        port=db_port,
        max_rows=max_rows,
    )

    if not rows:
        raise RuntimeError("No rows fetched from MySQL. Stopping pipeline.")

    # 2) Tokenize and insert into MongoDB
    tokenize_and_insert(
        rows=rows,
        mongo_uri=mongo_uri,
        mongo_db=mongo_db,
        mongo_collection=mongo_collection,
        model_name=model_name,
        max_length=max_length,
    )

    print("[INFO] Curated zone creation completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Exercise 4: Load data from MySQL staging, tokenize, and store in MongoDB curated zone."
    )

    # MySQL (staging)
    parser.add_argument("--db_host", required=True, help="MySQL host (e.g. localhost)")
    parser.add_argument("--db_user", required=True, help="MySQL user (e.g. root)")
    parser.add_argument("--db_password", required=True, help="MySQL password (e.g. root)")
    parser.add_argument("--db_name", required=True, help="MySQL database name (e.g. staging)")
    parser.add_argument("--db_port", type=int, default=3306, help="MySQL port (default: 3306)")

    # MongoDB (curated)
    parser.add_argument("--mongo_uri", required=True, help="MongoDB URI (e.g. mongodb://localhost:27017)")
    parser.add_argument("--mongo_db", required=True, help="MongoDB database name (e.g. curated)")
    parser.add_argument("--mongo_collection", required=True, help="MongoDB collection name (e.g. wikitext)")

    # Tokenization
    parser.add_argument(
        "--model_name",
        default="gpt2",
        help="HuggingFace tokenizer model (default: gpt2)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Maximum token length per text",
    )

    # Demo / performance
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Limit number of rows processed (for demo/performance)",
    )

    args = parser.parse_args()

    preprocess_to_curated(
        db_host=args.db_host,
        db_user=args.db_user,
        db_password=args.db_password,
        db_name=args.db_name,
        db_port=args.db_port,
        mongo_uri=args.mongo_uri,
        mongo_db=args.mongo_db,
        mongo_collection=args.mongo_collection,
        model_name=args.model_name,
        max_length=args.max_length,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()



os.makedirs("artifacts", exist_ok=True)
with open("artifacts/curated_done.txt", "w") as f:
    f.write("Inserted tokenized documents into MongoDB curated.wikitext\n")
