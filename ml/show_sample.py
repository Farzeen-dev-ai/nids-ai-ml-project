
import sqlite3
import pandas as pd

conn = sqlite3.connect("data/nids_train.db")

df = pd.read_sql_query(
    "SELECT * FROM network_flows LIMIT 1",
    conn
)

conn.close()

print(df.T.to_string())
