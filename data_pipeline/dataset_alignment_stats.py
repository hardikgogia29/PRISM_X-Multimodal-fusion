import duckdb
import pandas as pd

def analyze_alignment():
    print("Starting alignment analysis...")
    con = duckdb.connect()

    # Create views for each modality to extract symbol and year
    con.execute("""
    CREATE OR REPLACE VIEW esg AS 
    SELECT DISTINCT symbol, CAST(REGEXP_EXTRACT("Financial Period Absolute", '\d{4}') AS INT) AS year
    FROM '/home/kunal/hardik/ai_training_dataset_clean/2_ESG_Data.parquet'
    WHERE "Financial Period Absolute" IS NOT NULL AND "Financial Period Absolute" != '';
    """)

    con.execute("""
    CREATE OR REPLACE VIEW fundamentals AS 
    SELECT DISTINCT symbol, CAST(fiscalYear AS INT) AS year
    FROM '/home/kunal/hardik/ai_training_dataset_clean/3_Fundamentals_Master.parquet'
    WHERE fiscalYear IS NOT NULL;
    """)

    con.execute("""
    CREATE OR REPLACE VIEW market_daily AS 
    SELECT DISTINCT symbol, YEAR(CAST(date AS DATE)) AS year
    FROM '/home/kunal/hardik/ai_training_dataset_clean/4_Market_Daily_Series.parquet'
    WHERE date IS NOT NULL;
    """)

    con.execute("""
    CREATE OR REPLACE VIEW market_intraday AS 
    SELECT DISTINCT symbol, YEAR(CAST(date AS TIMESTAMP)) AS year
    FROM '/home/kunal/hardik/ai_training_dataset_clean/5_Market_Intraday_Series.parquet'
    WHERE date IS NOT NULL;
    """)

    con.execute("""
    CREATE OR REPLACE VIEW news AS 
    SELECT DISTINCT "Stock_symbol" AS symbol, YEAR(CAST("Date" AS TIMESTAMP)) AS year
    FROM '/home/kunal/hardik/fnspid/Stock_news/fnspid_news.parquet'
    WHERE "Date" IS NOT NULL;
    """)

    con.execute("""
    CREATE OR REPLACE VIEW ten_k AS 
    SELECT DISTINCT symbol, CAST(fiscal_year AS INT) AS year
    FROM '/home/kunal/hardik/NEW DATA/parsed_10k_data.parquet'
    WHERE fiscal_year IS NOT NULL AND fiscal_year != '';
    """)

    con.execute("""
    CREATE OR REPLACE VIEW metadata AS 
    SELECT DISTINCT symbol
    FROM '/home/kunal/hardik/ai_training_dataset_clean/1_Company_Metadata.parquet';
    """)

    # Combine to get all unique (symbol, year) pairs
    con.execute("""
    CREATE OR REPLACE VIEW all_symbols_years AS 
    SELECT symbol, year FROM esg
    UNION SELECT symbol, year FROM fundamentals
    UNION SELECT symbol, year FROM market_daily
    UNION SELECT symbol, year FROM market_intraday
    UNION SELECT symbol, year FROM news
    UNION SELECT symbol, year FROM ten_k;
    """)

    # Join everything to create the alignment matrix
    query = """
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
    
    modalities = ['has_esg', 'has_fundamentals', 'has_market_daily', 'has_market_intraday', 'has_news', 'has_10k']
    df['total_temporal_modalities'] = df[modalities].sum(axis=1)
    df['has_metadata'] = df['has_metadata'].astype(bool)
    
    # Save to parquet for later use
    df.to_parquet('dataset_alignment.parquet')
    
    # Generate Report
    report = []
    report.append("# Dataset Alignment Report\n")
    
    report.append("## 1. Overall Statistics")
    report.append(f"- **Total Unique Companies across all data**: {df['symbol'].nunique():,}")
    report.append(f"- **Total (Company, Year) Pairs**: {len(df):,}\n")
    
    report.append("## 2. Modality Presence (Company-Year pairs)")
    for mod in modalities + ['has_metadata']:
        count = df[mod].sum()
        pct = (count / len(df)) * 100
        report.append(f"- **{mod.replace('has_', '').replace('_', ' ').title()}**: {count:,} ({pct:.1f}%)")
    report.append("\n")
    
    report.append("## 3. Year Ranges per Modality")
    for mod, view in zip(modalities, ['esg', 'fundamentals', 'market_daily', 'market_intraday', 'news', 'ten_k']):
        try:
            stats = con.execute(f"SELECT MIN(year) as min_y, MAX(year) as max_y FROM {view}").df()
            report.append(f"- **{mod.replace('has_', '').title()}**: {stats['min_y'][0]} - {stats['max_y'][0]}")
        except:
            pass
    report.append("\n")
    
    report.append("## 4. Overlap Distribution (Temporal Modalities)")
    overlap_counts = df['total_temporal_modalities'].value_counts().sort_index(ascending=False)
    for num, count in overlap_counts.items():
        report.append(f"- **{num} Modalities**: {count:,} pairs")
    report.append("\n")
    
    report.append("## 5. Top Combinations (>= 3 Modalities)")
    report.append("```text")
    
    # Create a string representation of combinations
    grouped = df[df['total_temporal_modalities'] >= 3].groupby(modalities).size().reset_index(name='count')
    grouped = grouped.sort_values('count', ascending=False)
    
    # Format beautifully
    header = " | ".join([m.replace('has_', '')[:4] for m in modalities]) + " | Count"
    report.append(header)
    report.append("-" * len(header))
    
    for _, row in grouped.head(15).iterrows():
        cols = [str(int(row[m])) for m in modalities]
        row_str = "    | ".join(cols) + f"    | {row['count']:,}"
        report.append(row_str)
        
    report.append("```\n")
    
    report.append("## 6. Findings & Recommendations")
    report.append("- **Historical Coverage**: With the fnspid dataset, News coverage extends historically, allowing for much deeper overlaps with ESG and Fundamentals data.")
    
    with open('alignment_report.md', 'w') as f:
        f.write('\n'.join(report))
        
    print("Report saved to alignment_report.md")

if __name__ == "__main__":
    analyze_alignment()
