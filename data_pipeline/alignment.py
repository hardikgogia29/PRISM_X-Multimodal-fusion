import duckdb
import pandas as pd

def calculate_alignment():
    con = duckdb.connect()

    query = """
    WITH
    esg AS (
        SELECT DISTINCT symbol, CAST(REGEXP_EXTRACT("Financial Period Absolute", '\d{4}') AS INT) AS year
        FROM '/home/kunal/hardik/ai_training_dataset_clean/2_ESG_Data.parquet'
        WHERE "Financial Period Absolute" IS NOT NULL AND "Financial Period Absolute" != ''
    ),
    fundamentals AS (
        SELECT DISTINCT symbol, CAST(fiscalYear AS INT) AS year
        FROM '/home/kunal/hardik/ai_training_dataset_clean/3_Fundamentals_Master.parquet'
        WHERE fiscalYear IS NOT NULL
    ),
    market_daily AS (
        SELECT DISTINCT symbol, YEAR(CAST(date AS DATE)) AS year
        FROM '/home/kunal/hardik/ai_training_dataset_clean/4_Market_Daily_Series.parquet'
        WHERE date IS NOT NULL
    ),
    market_intraday AS (
        SELECT DISTINCT symbol, YEAR(CAST(date AS TIMESTAMP)) AS year
        FROM '/home/kunal/hardik/ai_training_dataset_clean/5_Market_Intraday_Series.parquet'
        WHERE date IS NOT NULL
    ),
    news AS (
        SELECT DISTINCT symbol, YEAR(CAST(publishedDate AS TIMESTAMP)) AS year
        FROM '/home/kunal/hardik/ai_training_dataset_clean/6_News_NLP_Corpus.parquet'
        WHERE publishedDate IS NOT NULL
    ),
    ten_k AS (
        SELECT DISTINCT symbol, CAST(fiscal_year AS INT) AS year
        FROM '/home/kunal/hardik/NEW DATA/parsed_10k_data.parquet'
        WHERE fiscal_year IS NOT NULL AND fiscal_year != ''
    ),
    metadata AS (
        SELECT DISTINCT symbol
        FROM '/home/kunal/hardik/ai_training_dataset_clean/1_Company_Metadata.parquet'
    ),
    all_symbols_years AS (
        SELECT symbol, year FROM esg
        UNION
        SELECT symbol, year FROM fundamentals
        UNION
        SELECT symbol, year FROM market_daily
        UNION
        SELECT symbol, year FROM market_intraday
        UNION
        SELECT symbol, year FROM news
        UNION
        SELECT symbol, year FROM ten_k
    )
    SELECT 
        a.symbol,
        a.year,
        CASE WHEN e.symbol IS NOT NULL THEN 1 ELSE 0 END AS has_esg,
        CASE WHEN f.symbol IS NOT NULL THEN 1 ELSE 0 END AS has_fundamentals,
        CASE WHEN md.symbol IS NOT NULL THEN 1 ELSE 0 END AS has_market_daily,
        CASE WHEN mi.symbol IS NOT NULL THEN 1 ELSE 0 END AS has_market_intraday,
        CASE WHEN n.symbol IS NOT NULL THEN 1 ELSE 0 END AS has_news,
        CASE WHEN tk.symbol IS NOT NULL THEN 1 ELSE 0 END AS has_10k,
        CASE WHEN m.symbol IS NOT NULL THEN 1 ELSE 0 END AS has_metadata
    FROM all_symbols_years a
    LEFT JOIN esg e ON a.symbol = e.symbol AND a.year = e.year
    LEFT JOIN fundamentals f ON a.symbol = f.symbol AND a.year = f.year
    LEFT JOIN market_daily md ON a.symbol = md.symbol AND a.year = md.year
    LEFT JOIN market_intraday mi ON a.symbol = mi.symbol AND a.year = mi.year
    LEFT JOIN news n ON a.symbol = n.symbol AND a.year = n.year
    LEFT JOIN ten_k tk ON a.symbol = tk.symbol AND a.year = tk.year
    LEFT JOIN metadata m ON a.symbol = m.symbol
    """

    df = con.execute(query).df()
    
    df['total_modalities'] = df[['has_esg', 'has_fundamentals', 'has_market_daily', 'has_market_intraday', 'has_news', 'has_10k', 'has_metadata']].sum(axis=1)
    
    print("Alignment Summary:")
    print(df['total_modalities'].value_counts().sort_index(ascending=False))
    
    print("\nTotal Unique Companies:", df['symbol'].nunique())
    print("Total (Company, Year) Pairs:", len(df))
    
    # Save the full alignment matrix
    df.to_parquet('/home/kunal/hardik/alignment_matrix.parquet')
    print("\nSaved full alignment matrix to alignment_matrix.parquet")

if __name__ == "__main__":
    calculate_alignment()
