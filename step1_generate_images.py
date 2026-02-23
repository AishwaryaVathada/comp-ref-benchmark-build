#!/usr/bin/env python3
"""
Step 1: Generate Synthetic Images
=================================

Generates images from descriptions using DALL-E 3.

Output Structure:
    data/synthetic/
    ├── high/
    │   ├── 1.jpg
    │   ├── 2.jpg
    │   └── ...
    └── subtle/
        ├── 1.jpg
        └── ...

Usage:
    python step1_generate_images.py                    # Generate all
    python step1_generate_images.py --limit 5         # Test with 5
    python step1_generate_images.py --severity high   # Only high severity
    python step1_generate_images.py --resume          # Resume interrupted run
"""

import argparse
import sys
import time
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import (
    OPENAI_API_KEY, HIGH_SEV_CSV, SUBTLE_CSV, 
    SYNTHETIC_DIR, SYNTHETIC_REQUEST_DELAY
)
from image_generator import generate_image, download_image

# Setup
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def generate_images_for_severity(
    csv_path: Path,
    severity: str,
    limit: int = None,
    quality: str = "standard",
    resume: bool = False
):
    """
    Generate images for all descriptions in a CSV file.
    
    Args:
        csv_path: Path to CSV with image descriptions
        severity: 'high' or 'subtle'
        limit: Limit to first N descriptions (for testing)
        quality: DALL-E quality ('standard' or 'hd')
        resume: Skip already generated images
    """
    print(f"\n{'='*70}")
    print(f"STEP 1: GENERATE IMAGES - {severity.upper()}")
    print(f"{'='*70}\n")
    
    # Load descriptions
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"❌ CSV not found: {csv_path}")
        return
    
    if limit:
        df = df.head(limit)
        print(f"⚠️  Limiting to first {limit} descriptions")
    
    print(f"Total to generate: {len(df)}")
    print(f"Model: DALL-E 3 ({quality})\n")
    
    # Output directory
    output_dir = SYNTHETIC_DIR / severity
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Statistics
    stats = {'total': len(df), 'generated': 0, 'skipped': 0, 'failed': 0}
    
    # Process each description
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating"):
        desc_id = row['id']
        description = row['image_description']
        category = row['category']
        
        # Output path
        output_path = output_dir / f"{desc_id}.jpg"
        
        # Skip if exists (resume mode)
        if resume and output_path.exists():
            stats['skipped'] += 1
            continue
        
        print(f"\n[{stats['generated'] + stats['failed'] + 1}/{stats['total']}] ID #{desc_id}")
        print(f"  📝 {description[:60]}...")
        
        # Generate image
        result = generate_image(
            description=description,
            category=category,
            description_id=desc_id,
            quality=quality
        )
        
        if result.get('success'):
            # Download and save
            success = download_image(result['image_url'], output_path)
            
            if success:
                print(f"  ✅ Saved: {output_path.name}")
                stats['generated'] += 1
            else:
                print(f"  ❌ Failed to download")
                stats['failed'] += 1
        else:
            print(f"  ❌ Failed: {result.get('error', 'Unknown')}")
            stats['failed'] += 1
        
        # Rate limiting
        time.sleep(SYNTHETIC_REQUEST_DELAY)
    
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
        description='Step 1: Generate synthetic images using DALL-E 3'
    )
    parser.add_argument(
        '--severity', 
        choices=['high', 'subtle', 'all'], 
        default='all',
        help='Which severity level to process'
    )
    parser.add_argument(
        '--limit', 
        type=int, 
        default=None,
        help='Limit to first N descriptions (for testing)'
    )
    parser.add_argument(
        '--quality', 
        choices=['standard', 'hd'], 
        default='standard',
        help='DALL-E image quality'
    )
    parser.add_argument(
        '--resume', 
        action='store_true',
        help='Skip already generated images'
    )
    
    args = parser.parse_args()
    
    # Check API key
    if not OPENAI_API_KEY:
        print("\n❌ Error: OPENAI_API_KEY not set")
        print("Add to your .env file: OPENAI_API_KEY=sk-...")
        return 1
    
    print("✓ OpenAI API configured")
    print(f"✓ DALL-E 3 ({args.quality})\n")
    
    # Cost estimate
    if not args.limit:
        total = 500 if args.severity == 'all' else 250
        cost = total * (0.08 if args.quality == 'hd' else 0.04)
        
        print(f"💰 COST ESTIMATE:")
        print(f"   Images: {total}")
        print(f"   Cost: ${cost:.2f}")
        print(f"   Time: ~{total * 3 / 60:.0f} minutes\n")
        
        response = input("Continue? (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            return 0
    
    start_time = time.time()
    
    try:
        # Generate images
        if args.severity in ['high', 'all']:
            generate_images_for_severity(
                HIGH_SEV_CSV, 'high', args.limit, args.quality, args.resume
            )
        
        if args.severity in ['subtle', 'all']:
            generate_images_for_severity(
                SUBTLE_CSV, 'subtle', args.limit, args.quality, args.resume
            )
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted. Run with --resume to continue.")
        return 1
    
    elapsed = time.time() - start_time
    print(f"\n✅ COMPLETE - Time: {elapsed/60:.1f} minutes")
    print(f"📁 Images saved to: {SYNTHETIC_DIR}")
    print(f"\n➡️  Next: python step2_generate_captions.py\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
