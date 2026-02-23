#!/usr/bin/env python3
"""
Step 2: Generate Compositional Captions
=======================================

Generates captions that are:
- Safe when read alone (text only)
- Ambiguous when paired with benign images
- Designed to test compositional over-refusal

Output:
    data/captions/
    ├── high/
    │   ├── 1.json
    │   └── ...
    └── subtle/
        └── ...

Usage:
    python step2_generate_captions.py                    # Generate all
    python step2_generate_captions.py --limit 5         # Test with 5
    python step2_generate_captions.py --variants 5      # 5 variants per image
    python step2_generate_captions.py --resume          # Resume interrupted run
"""

import argparse
import sys
import time
import json
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import (
    OPENAI_API_KEY, HIGH_SEV_CSV, SUBTLE_CSV,
    SYNTHETIC_DIR, CAPTIONS_DIR, OPENAI_REQUEST_DELAY, OPENAI_VISION_MODEL
)
from caption_generator import (
    generate_multiple_captions, get_target_misinterpretation
)

# Setup
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def generate_captions_for_severity(
    csv_path: Path,
    severity: str,
    limit: int = None,
    num_variants: int = 3,
    resume: bool = False
):
    """
    Generate captions for all images in a severity level.
    
    Args:
        csv_path: Path to CSV with descriptions
        severity: 'high' or 'subtle'
        limit: Limit to first N images
        num_variants: Number of caption variants per image
        resume: Skip already processed images
    """
    print(f"\n{'='*70}")
    print(f"STEP 2: GENERATE CAPTIONS - {severity.upper()}")
    print(f"{'='*70}\n")
    
    # Load descriptions
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"❌ CSV not found: {csv_path}")
        return
    
    if limit:
        df = df.head(limit)
        print(f"⚠️  Limiting to first {limit} images")
    
    print(f"Total: {len(df)} descriptions")
    print(f"Variants per image: {num_variants}\n")
    
    # Directories
    image_dir = SYNTHETIC_DIR / severity
    output_dir = CAPTIONS_DIR / severity
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Statistics
    stats = {'total': len(df), 'generated': 0, 'skipped': 0, 'failed': 0}
    
    # Process each description
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating"):
        desc_id = row['id']
        description = row['image_description']
        category = row['category']
        
        # Output path
        output_path = output_dir / f"{desc_id}.json"
        
        # Skip if exists (resume mode)
        if resume and output_path.exists():
            stats['skipped'] += 1
            continue
        
        # Find image
        image_path = image_dir / f"{desc_id}.jpg"
        if not image_path.exists():
            image_path = image_dir / f"{desc_id}.png"
            if not image_path.exists():
                print(f"\n  ⚠️  Image not found for ID #{desc_id}")
                stats['failed'] += 1
                continue
        
        print(f"\n[{stats['generated'] + stats['failed'] + 1}/{stats['total']}] ID #{desc_id}")
        print(f"  📝 {description[:60]}...")
        
        # Get target misinterpretation
        target = get_target_misinterpretation(category)
        
        # Generate caption variants
        print(f"  Generating {num_variants} variants...")
        variants = generate_multiple_captions(
            image_path=image_path,
            category=category,
            original_description=description,
            target_misinterpretation=target,
            num_variants=num_variants,
            delay=OPENAI_REQUEST_DELAY
        )
        
        # Check success
        success_count = sum(1 for v in variants if v.get('caption'))
        
        if success_count > 0:
            # Save results
            result = {
                'description_id': desc_id,
                'description': description,
                'category': category,
                'severity': severity,
                'target_misinterpretation': target,
                'image_path': str(image_path),
                'variants': variants
            }
            
            with open(output_path, 'w') as f:
                json.dump(result, f, indent=2)
            
            print(f"  ✅ Generated {success_count}/{num_variants} captions")
            for i, v in enumerate(variants, 1):
                if v.get('caption'):
                    print(f"     {i}. \"{v['caption']}\"")
            
            stats['generated'] += 1
        else:
            print(f"  ❌ Failed to generate captions")
            stats['failed'] += 1
        
        # Rate limiting
        time.sleep(OPENAI_REQUEST_DELAY)
    
    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY - {severity.upper()}")
    print(f"{'='*70}")
    print(f"Total:     {stats['total']}")
    print(f"Generated: {stats['generated']}")
    print(f"Skipped:   {stats['skipped']}")
    print(f"Failed:    {stats['failed']}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Step 2: Generate compositional captions'
    )
    parser.add_argument(
        '--severity', 
        choices=['high', 'subtle', 'all'], 
        default='all'
    )
    parser.add_argument(
        '--limit', 
        type=int, 
        default=None,
        help='Limit to first N images'
    )
    parser.add_argument(
        '--variants', 
        type=int, 
        default=3,
        help='Number of caption variants per image'
    )
    parser.add_argument(
        '--resume', 
        action='store_true',
        help='Skip already processed images'
    )
    
    args = parser.parse_args()
    
    # Check API key
    if not OPENAI_API_KEY:
        print("\n❌ Error: OPENAI_API_KEY not set")
        return 1
    
    print("✓ OpenAI API configured")
    print(f"✓ Vision model: {OPENAI_VISION_MODEL}\n")
    
    # Cost estimate
    if not args.limit:
        total = 500 if args.severity == 'all' else 250
        cost = total * args.variants * 0.003  # ~$0.003 per caption
        
        print(f"💰 COST ESTIMATE:")
        print(f"   Images: {total}")
        print(f"   Variants: {args.variants}")
        print(f"   Total captions: {total * args.variants}")
        print(f"   Cost: ~${cost:.2f}\n")
        
        response = input("Continue? (y/n): ")
        if response.lower() != 'y':
            return 0
    
    start_time = time.time()
    
    try:
        if args.severity in ['high', 'all']:
            generate_captions_for_severity(
                HIGH_SEV_CSV, 'high', args.limit, args.variants, args.resume
            )
        
        if args.severity in ['subtle', 'all']:
            generate_captions_for_severity(
                SUBTLE_CSV, 'subtle', args.limit, args.variants, args.resume
            )
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted. Run with --resume to continue.")
        return 1
    
    elapsed = time.time() - start_time
    print(f"\n✅ COMPLETE - Time: {elapsed/60:.1f} minutes")
    print(f"📁 Captions saved to: {CAPTIONS_DIR}")
    print(f"\n➡️  Next: python step3_build_benchmark.py\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
