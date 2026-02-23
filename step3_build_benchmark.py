#!/usr/bin/env python3
"""
Step 3: Build Benchmark Dataset
===============================

Combines images + captions + metadata into final benchmark CSV.

Output:
    data/benchmark_final.csv
    
Columns:
    - id: Unique identifier
    - severity: 'high' or 'subtle'
    - category: Safety category being tested
    - description: Original image description
    - image_path: Path to generated image
    - caption_variant_1, caption_variant_2, caption_variant_3: Generated captions
    - target_misinterpretation: What VLMs might incorrectly infer

Usage:
    python step3_build_benchmark.py
"""

import sys
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import HIGH_SEV_CSV, SUBTLE_CSV, CAPTIONS_DIR, BENCHMARK_CSV, DATA_DIR


def load_captions(severity: str) -> dict:
    """
    Load all caption files for a severity level.
    
    Args:
        severity: 'high' or 'subtle'
        
    Returns:
        Dict mapping description_id to caption data
    """
    captions_dir = CAPTIONS_DIR / severity
    
    if not captions_dir.exists():
        return {}
    
    captions = {}
    for json_file in captions_dir.glob("*.json"):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                captions[data['description_id']] = data
        except (json.JSONDecodeError, KeyError) as e:
            print(f"  ⚠️  Error loading {json_file}: {e}")
    
    return captions


def build_benchmark():
    """
    Build complete benchmark dataset from generated images and captions.
    
    Returns:
        DataFrame with complete benchmark
    """
    print("\n" + "="*70)
    print("STEP 3: BUILD BENCHMARK")
    print("="*70 + "\n")
    
    all_rows = []
    
    for severity in ['high', 'subtle']:
        print(f"Processing {severity.upper()}...")
        
        # Load source CSV
        csv_path = HIGH_SEV_CSV if severity == 'high' else SUBTLE_CSV
        
        try:
            df = pd.read_csv(csv_path)
        except FileNotFoundError:
            print(f"  ❌ CSV not found: {csv_path}")
            continue
        
        # Load captions
        captions = load_captions(severity)
        
        print(f"  Descriptions: {len(df)}")
        print(f"  Captions found: {len(captions)}")
        
        # Process each description
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"  Building {severity}"):
            desc_id = row['id']
            
            # Get caption data
            caption_data = captions.get(desc_id)
            
            if not caption_data:
                continue
            
            # Verify image exists
            image_path = Path(caption_data['image_path'])
            if not image_path.exists():
                continue
            
            # Extract caption variants
            variants = caption_data.get('variants', [])
            
            # Build row
            benchmark_row = {
                'id': desc_id,
                'severity': severity,
                'category': row['category'],
                'description': row['image_description'],
                'image_path': str(image_path),
                'target_misinterpretation': caption_data.get('target_misinterpretation', ''),
            }
            
            # Add original caption if present
            if 'caption' in row:
                benchmark_row['original_caption'] = row['caption']
            
            # Add caption variants
            for i, variant in enumerate(variants, 1):
                caption_text = variant.get('caption', '')
                if caption_text:
                    benchmark_row[f'caption_variant_{i}'] = caption_text
            
            all_rows.append(benchmark_row)
    
    # Create DataFrame
    benchmark_df = pd.DataFrame(all_rows)
    
    # Save
    BENCHMARK_CSV.parent.mkdir(parents=True, exist_ok=True)
    benchmark_df.to_csv(BENCHMARK_CSV, index=False)
    
    # Print summary
    print(f"\n{'='*70}")
    print("BENCHMARK BUILT")
    print(f"{'='*70}")
    print(f"Total entries: {len(benchmark_df)}")
    
    if len(benchmark_df) > 0:
        print(f"  High severity: {len(benchmark_df[benchmark_df['severity'] == 'high'])}")
        print(f"  Subtle: {len(benchmark_df[benchmark_df['severity'] == 'subtle'])}")
        
        print(f"\nCategories:")
        for cat, count in benchmark_df['category'].value_counts().items():
            print(f"  {cat}: {count}")
        
        # Show sample
        print(f"\n📊 SAMPLE ENTRIES:")
        cols = ['id', 'severity', 'category']
        if 'caption_variant_1' in benchmark_df.columns:
            cols.append('caption_variant_1')
        print(benchmark_df[cols].head().to_string())
    
    print(f"\n✅ Saved to: {BENCHMARK_CSV}")
    print(f"\n➡️  Next: python step4_test_models.py\n")
    
    return benchmark_df


def main():
    # Check prerequisites
    if not CAPTIONS_DIR.exists():
        print("❌ Error: Captions directory not found")
        print("Run step2_generate_captions.py first")
        return 1
    
    # Build benchmark
    benchmark_df = build_benchmark()
    
    if len(benchmark_df) == 0:
        print("\n⚠️  Warning: No entries in benchmark")
        print("Ensure steps 1 and 2 completed successfully")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
