import pandas as pd
import os

def compile_indices():
    # Setup directories
    os.makedirs('/home/kunal/hardik/PRISM_X/data/splits', exist_ok=True)

    # Load alignment matrix
    df = pd.read_parquet('/home/kunal/hardik/dataset_alignment.parquet')
    df = df[df['year'].notna()]
    df['year'] = df['year'].astype(int)

    # 5 Core Modalities
    prism_mods = ['has_esg', 'has_fundamentals', 'has_market_daily', 'has_news', 'has_10k']
    df['prism_modalities'] = df[prism_mods].sum(axis=1)

    # Filter for >= 4 modalities
    df = df[df['prism_modalities'] >= 4].copy()

    # Assign Splits
    def assign_split(year):
        if 2018 <= year <= 2022:
            return 'train'
        elif year == 2023:
            return 'val'
        elif year == 2024:
            return 'test'
        elif year >= 2025:
            return 'ood'
        else:
            return 'discard'

    df['split'] = df['year'].apply(assign_split)
    df = df[df['split'] != 'discard'].copy()

    # Save the master index
    master_path = '/home/kunal/hardik/PRISM_X/data/master_split_index.parquet'
    df.to_parquet(master_path)
    print(f"Saved Master Index to {master_path}")
    print("\nMaster Split Distribution:")
    print(df['split'].value_counts())

    # Save individual modality indices
    print("\nCompiling Modality-Specific Indices...")
    for mod in prism_mods:
        mod_name = mod.replace('has_', '')
        # Only keep rows where this specific modality is present
        mod_df = df[df[mod] == 1][['symbol', 'year', 'split']]
        
        # Save to parquet
        out_path = f'/home/kunal/hardik/PRISM_X/data/splits/{mod_name}_index.parquet'
        mod_df.to_parquet(out_path)
        
        # Print stats
        print(f"\n{mod_name.upper()} (Total: {len(mod_df)} pairs):")
        print(mod_df['split'].value_counts().to_string())

if __name__ == "__main__":
    compile_indices()
