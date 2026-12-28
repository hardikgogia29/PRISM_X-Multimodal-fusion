import duckdb
import pandas as pd
import json

def get_aligned_snapshots(target_symbols, target_date_str):
    """
    Uses DuckDB ASOF JOIN to perfectly align asynchronous time series,
    fundamentals, and SEC filings to a specific anchor date.
    This creates the unified data required for generating the text anchors.
    """
    con = duckdb.connect()
    
    symbols_list = ', '.join([f"'{s}'" for s in target_symbols])
    
    query = f"""
    WITH TargetDates AS (
        SELECT symbol, CAST('{target_date_str}' AS DATE) as target_date
        FROM (SELECT unnest([{symbols_list}]) AS symbol)
    ),
    Fund AS (
        SELECT symbol, CAST(filingDate AS DATE) as filingDate, 
               revenue, netIncome, grossProfitMargin, debtToEquityRatio, operatingIncome
        FROM '/home/kunal/hardik/ai_training_dataset_clean/3_Fundamentals_Master.parquet'
    ),
    Price AS (
        SELECT symbol, CAST(date AS DATE) as date, 
               close, volume, changePercent
        FROM '/home/kunal/hardik/ai_training_dataset_clean/4_Market_Daily_Series.parquet'
    ),
    SEC AS (
        SELECT symbol, CAST(filed_date AS DATE) as filed_date, 
               Item_1A_Risk_Factors, Item_7_MDA
        FROM '/home/kunal/hardik/NEW DATA/parsed_10k_data.parquet'
    )
    SELECT 
        t.symbol, 
        t.target_date,
        p.close AS price_close, 
        p.changePercent AS price_daily_change,
        f.revenue, 
        f.netIncome, 
        f.grossProfitMargin, 
        f.debtToEquityRatio,
        s.Item_1A_Risk_Factors,
        s.Item_7_MDA
    FROM TargetDates t
    ASOF LEFT JOIN Price p ON t.symbol = p.symbol AND p.date <= t.target_date
    ASOF LEFT JOIN Fund f ON t.symbol = f.symbol AND f.filingDate <= t.target_date
    ASOF LEFT JOIN SEC s ON t.symbol = s.symbol AND s.filed_date <= t.target_date
    """
    
    return con.execute(query).df()


def generate_anchor_prompts(df):
    """
    Converts the aligned numerical and tabular data into the exact prompt
    that will be fed to Qwen to generate the Cross-Modal Contrastive Text Anchors.
    """
    prompts = []
    for _, row in df.iterrows():
        # Truncate SEC text to avoid blowing up context window during anchor generation
        risk_factors = str(row['Item_1A_Risk_Factors'])[:1000] + "..." if pd.notnull(row['Item_1A_Risk_Factors']) else "N/A"
        mda = str(row['Item_7_MDA'])[:1000] + "..." if pd.notnull(row['Item_7_MDA']) else "N/A"
        
        prompt = f"""You are a quantitative financial analyst. I am providing you with the aligned fundamental, price, and filing data for {row['symbol']} on {row['target_date']}.
        
Data:
- Close Price: ${row['price_close']}
- Daily Change: {row['price_daily_change']}%
- Revenue: ${row['revenue']}
- Net Income: ${row['netIncome']}
- Gross Profit Margin: {row['grossProfitMargin']}
- Debt-to-Equity Ratio: {row['debtToEquityRatio']}

SEC MD&A Excerpt:
{mda}

Task: Write a concise, highly analytical 3-sentence summary synthesizing this company's financial state, operational momentum, and risk profile. 
This summary will be embedded into the model's latent space to align numerical encoders. Do not output anything other than the 3 sentences.
"""
        prompts.append({'symbol': row['symbol'], 'prompt': prompt})
        
    return prompts

def mock_qwen_generation(prompts):
    """
    In production, this loops through the Qwen-3 model pipeline.
    For this build script, we mock the generated text anchors.
    """
    anchors = []
    for p in prompts:
        # MOCK LLM OUTPUT
        sym = p['symbol']
        anchor_text = f"{sym} demonstrates robust operational momentum evidenced by stable gross profit margins and solid revenue generation, though highly leveraged with significant debt-to-equity. Market pricing reflects cautious optimism, balancing recent daily price changes against long-term operational resilience. Key risks outlined in MD&A indicate supply chain vulnerabilities that could threaten future net income stability."
        anchors.append({'symbol': sym, 'text_anchor': anchor_text})
    return anchors

if __name__ == "__main__":
    print("Step 1.1: Running DuckDB ASOF Joins to unify time-series...")
    symbols_to_test = ['AAPL', 'MSFT', 'TSLA']
    target_date = '2023-12-31'
    
    df_aligned = get_aligned_snapshots(symbols_to_test, target_date)
    print(f"Successfully aligned {len(df_aligned)} companies.")
    print(df_aligned[['symbol', 'price_close', 'revenue', 'debtToEquityRatio']].head())
    
    print("\nStep 1.2: Formatting Prompts for Text Anchor Generation...")
    prompts = generate_anchor_prompts(df_aligned)
    print(f"Generated prompt for {prompts[0]['symbol']}:\n{prompts[0]['prompt'][:500]}...\n")
    
    print("Step 1.3: Generating Semantic Anchors via Qwen-3 (Mocked for testing)...")
    anchors = mock_qwen_generation(prompts)
    for a in anchors:
        print(f"[{a['symbol']}] Anchor: {a['text_anchor']}\n")
        
    # In production: extract token embeddings for `anchors` using frozen Qwen embedding layer
    # torch.save(embeddings, "text_anchors.pt")
    print("Phase 1 Complete. Text anchors are ready for Contrastive Pre-training (Phase 3).")
