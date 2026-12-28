import duckdb
con = duckdb.connect()

# Build full ESG + forward return dataset for FY2015-FY2023
# For each FY, anchor = first trading day on/after March 15 of FY+1
# fwd_return_63d = close[anchor+63] / close[anchor] - 1

con.execute("""
    CREATE OR REPLACE TABLE esg_with_returns AS
    WITH esg AS (
        SELECT *, CAST(REPLACE("Financial Period Absolute", 'FY', '') AS INT) as fy
        FROM read_parquet('/home/kunal/hardik/ai_training_dataset_clean/2_ESG_Data.parquet')
        WHERE "Financial Period Absolute" LIKE 'FY%'
          AND CAST(REPLACE("Financial Period Absolute", 'FY', '') AS INT) BETWEEN 2015 AND 2023
    ),
    -- For each symbol+fy, get all trading days in the anchor window
    daily_numbered AS (
        SELECT symbol, date, close,
               EXTRACT(YEAR FROM date) - 1 as target_fy,
               ROW_NUMBER() OVER (PARTITION BY symbol, EXTRACT(YEAR FROM date) ORDER BY date) as day_num
        FROM read_parquet('/home/kunal/hardik/ai_training_dataset_clean/4_Market_Daily_Series.parquet')
        WHERE EXTRACT(MONTH FROM date) >= 3  -- March onwards
          AND close > 0
          AND date BETWEEN '2016-03-01' AND '2024-12-31'
    ),
    anchors AS (
        SELECT symbol, target_fy, date as anchor_date, close as anchor_price, day_num
        FROM daily_numbered
        WHERE day_num BETWEEN 10 AND 15  -- ~March 15th (10th-15th trading day of March+)
    ),
    anchor_first AS (
        SELECT symbol, target_fy, 
               FIRST(anchor_date ORDER BY day_num) as anchor_date,
               FIRST(anchor_price ORDER BY day_num) as anchor_price,
               FIRST(day_num ORDER BY day_num) as anchor_day_num
        FROM anchors
        GROUP BY symbol, target_fy
    ),
    fwd_prices AS (
        SELECT d.symbol, a.target_fy, a.anchor_date, a.anchor_price, d.close as fwd_price
        FROM anchor_first a
        JOIN daily_numbered d 
            ON a.symbol = d.symbol 
            AND a.target_fy = d.target_fy
            AND d.day_num = a.anchor_day_num + 63
    )
    SELECT e.symbol, e.fy as year, f.anchor_date,
           (f.fwd_price / f.anchor_price) - 1 as fwd_return_63d,
           e.* EXCLUDE (symbol, fy, "Financial Period Absolute", "Critical Country 1", "Instrument", symbol_1)
    FROM esg e
    INNER JOIN fwd_prices f ON e.symbol = f.symbol AND e.fy = f.target_fy
""")

r = con.execute("""
    SELECT year, COUNT(*) as n, 
           ROUND(AVG(fwd_return_63d), 4) as avg_ret,
           ROUND(STDDEV(fwd_return_63d), 4) as std_ret
    FROM esg_with_returns
    GROUP BY year ORDER BY year
""").fetchdf()
print("=== Full ESG + Returns Dataset ===")
print(r.to_string(index=False))
print(f"\nTotal rows: {r['n'].sum()}")

# Save it
con.execute("""
    COPY esg_with_returns TO '/home/kunal/hardik/EXP4/ESG_Full_Dataset.parquet' (FORMAT PARQUET)
""")
print("Saved: ESG_Full_Dataset.parquet")
