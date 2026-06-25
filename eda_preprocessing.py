import pandas as pd
import os

csv_path = r'data\raw\complaints.csv'

# READ IN CHUNKS 
print("\nReading file in chunks (memory efficient)...")

target_products = [
    'Credit card',
    'Personal loans or end of term other lines of credit',
    'Checking or savings account or prepaid card',
    'Money transfers'
]

all_records = []
chunk_size = 50000  # Read 50K rows at a time
chunk_num = 0

try:
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False):
        chunk_num += 1
        print(f"   Reading chunk {chunk_num}... ({len(chunk):,} rows)")
        
        
        filtered_chunk = chunk[chunk['Product'].isin(target_products)]
        
        # Remove empty narratives
        filtered_chunk = filtered_chunk[filtered_chunk['Consumer complaint narrative'].notna()]
        filtered_chunk = filtered_chunk[filtered_chunk['Consumer complaint narrative'].astype(str).str.strip() != '']
        
        all_records.append(filtered_chunk)
        
        # Stop after reading enough records
        total_so_far = sum(len(df) for df in all_records)
        if total_so_far >= 30000:  # We have enough!
            print(f"\n    Got {total_so_far:,} records - that's enough!")
            break
        
        # Prevent infinite loop
        if chunk_num >= 100:
            print(f"    Read 100 chunks - stopping here")
            break

except Exception as e:
    print(f"❌ ERROR: {e}")
    exit()


print(f"\n Combining chunks...")

df_output = pd.concat(all_records, ignore_index=True)
print(f" Combined {len(df_output):,} records")

# CLEAN TEXT
print(f"\n Cleaning text...")

def clean_text(text):
    if pd.isna(text):
        return ""
    return str(text).lower().strip()

df_output['narrative_clean'] = df_output['Consumer complaint narrative'].apply(clean_text)


print(f"\n Preparing output...")

df_final = df_output[[
    'narrative_clean', 'Product', 'Issue', 'Sub-issue', 'Company', 'State', 'Date received'
]].copy()

df_final = df_final.rename(columns={
    'narrative_clean': 'narrative',
    'Product': 'product',
    'Issue': 'issue',
    'Sub-issue': 'sub_issue',
    'Date received': 'date_received'
})

print(f"\n Saving...")

output_path = r'data\filtered_complaints.csv'
os.makedirs('data', exist_ok=True)
df_final.to_csv(output_path, index=False)

file_size_mb = os.path.getsize(output_path) / (1024 * 1024)


print(f"\nResults:")
print(f"  • Records collected: {len(df_final):,}")
print(f"  • File size: {file_size_mb:.1f} MB")
print(f"\nProducts:")
print(df_final['product'].value_counts())
