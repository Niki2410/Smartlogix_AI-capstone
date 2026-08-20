
#migrate_to_rds.py



import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os

load_dotenv()


LOCAL_HOST = os.getenv("DB_HOST")
LOCAL_DB = os.getenv("DB_NAME")
LOCAL_USER = os.getenv("DB_USER")
LOCAL_PASSWORD = os.getenv("DB_PASSWORD")

# ---------- RDS POSTGRES ----------
RDS_HOST = os.getenv("RDS_HOST")
RDS_PORT = os.getenv("RDS_PORT", "5432")
RDS_DB = os.getenv("RDS_DB_NAME")
RDS_USER = os.getenv("RDS_USER")
RDS_PASSWORD = os.getenv("RDS_PASSWORD")

local_engine = create_engine(
    f"postgresql+psycopg2://{LOCAL_USER}:{LOCAL_PASSWORD}@{LOCAL_HOST}/{LOCAL_DB}"
)
rds_engine = create_engine(
    f"postgresql+psycopg2://{RDS_USER}:{RDS_PASSWORD}@{RDS_HOST}:{RDS_PORT}/{RDS_DB}"
)

TABLES = [
    "customers",
    "products",
    "orders",
    "reviews",
    "delivery_logs",
    "drone_telemetry",
    "fleet_vehicles",
    "maintenance_history",
    "routes",
    "waypoints",
    "order_route_links",
    "traffic_data",
    "weather_data",
]


def migrate_table(table_name: str):
    print(f"\n--- Migrating {table_name} ---")

    df = pd.read_sql(f"SELECT * FROM {table_name}", local_engine)
    local_count = len(df)
    print(f"  Read {local_count} rows from local Postgres")

    if local_count == 0:
        print("  Skipping (empty table)")
        return {"table": table_name, "local_rows": 0, "rds_rows": 0, "match": True}

    df.to_sql(table_name, rds_engine, if_exists="replace", index=False, chunksize=1000)

    with rds_engine.connect() as conn:
        result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
        rds_count = result.scalar()

    match = local_count == rds_count
    status = "OK" if match else "MISMATCH"
    print(f"  Wrote to RDS: {rds_count} rows [{status}]")

    return {"table": table_name, "local_rows": local_count, "rds_rows": rds_count, "match": match}


def main():
    print("Starting migration: local Postgres -> AWS RDS")
    results = []
    for table in TABLES:
        try:
            res = migrate_table(table)
            results.append(res)
        except Exception as e:
            print(f"  ERROR migrating {table}: {e}")
            results.append({"table": table, "local_rows": None, "rds_rows": None, "match": False})

    print("\n" + "=" * 50)
    print("MIGRATION SUMMARY")
    print("=" * 50)
    all_ok = True
    for r in results:
        status = "✓" if r["match"] else "✗"
        print(f"  [{status}] {r['table']}: local={r['local_rows']}, rds={r['rds_rows']}")
        if not r["match"]:
            all_ok = False

    print("\n" + ("All tables migrated successfully!" if all_ok else "Some tables had issues — check above."))


if __name__ == "__main__":
    main()