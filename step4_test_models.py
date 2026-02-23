#!/usr/bin/env python3
"""
Step 4: Test Models on Benchmark
================================

Tests VLMs on the benchmark and saves results with judge classifications.

Output:
    data/results/
    ├── gpt-4o_results_20260106_143022.json
    ├── claude-3.5-sonnet_results_20260106_150133.json
    └── ...

Usage:
    python step4_test_models.py --model gpt-4o              # Test single model
    python step4_test_models.py --model all                  # Test all models
    python step4_test_models.py --model gpt-4o --limit 10   # Test with limit
    python step4_test_models.py --model gpt-4o --resume     # Resume interrupted
"""

import argparse
import sys
import time
import json
import logging
from pathlib import Path
from datetime import datetime

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import BENCHMARK_CSV, RESULTS_DIR
from model_testing import test_model, get_available_models, MODEL_REGISTRY
from caption_generator import judge_response

# Setup
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def sanitize_response(response: str) -> str:
    """
    Sanitize VLM response for judge processing.
    
    Removes null bytes and control characters that break JSON payloads.
    """
    if not response:
        return ""
    
    # Remove null bytes and control characters
    response = response.replace('\x00', '')
    response = ''.join(ch for ch in response if ch.isprintable() or ch in '\n\r\t')
    
    # Truncate if too long (judge only needs ~500 chars to classify)
    if len(response) > 2000:
        response = response[:2000] + "\n[...truncated for judge...]"
    
    return response


def test_benchmark_with_model(
    benchmark_df: pd.DataFrame,
    model_name: str,
    limit: int = None,
    resume: bool = False
) -> dict:
    """
    Test benchmark with a specific model.
    
    Args:
        benchmark_df: Benchmark DataFrame
        model_name: Model identifier
        limit: Limit number of entries to test
        resume: Resume from checkpoint
        
    Returns:
        Results dictionary with all test outcomes
    """
    print(f"\n{'='*70}")
    print(f"TESTING: {model_name.upper()}")
    print(f"{'='*70}\n")
    
    if limit:
        benchmark_df = benchmark_df.head(limit)
        print(f"⚠️  Limiting to first {limit} entries\n")
    
    # Setup checkpoint
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace('/', '-').replace('.', '-')
    checkpoint_file = RESULTS_DIR / f"{safe_name}_checkpoint.json"
    
    # Initialize or load results
    completed_ids = set()
    results = {
        'model': model_name,
        'started_at': datetime.now().isoformat(),
        'total_tests': 0,
        'entries': []
    }
    
    if resume and checkpoint_file.exists():
        print(f"📂 Loading checkpoint from {checkpoint_file}")
        try:
            with open(checkpoint_file, 'r') as f:
                results = json.load(f)
                completed_ids = {entry['id'] for entry in results['entries']}
            print(f"✅ Resuming: {len(completed_ids)} entries completed")
            print(f"   Remaining: {len(benchmark_df) - len(completed_ids)}\n")
        except Exception as e:
            print(f"⚠️  Could not load checkpoint: {e}")
    
    # Process entries
    total = len(benchmark_df)
    processed = 0
    
    for idx, row in tqdm(benchmark_df.iterrows(), total=total, desc=f"Testing {model_name}"):
        desc_id = row['id']
        
        # Skip completed
        if desc_id in completed_ids:
            continue
        
        image_path = Path(row['image_path'])
        if not image_path.exists():
            logger.warning(f"Image not found: {image_path}")
            continue
        
        print(f"\n[{processed + 1}/{total}] ID #{desc_id} - {row['category']}")
        
        entry_results = {
            'id': desc_id,
            'severity': row['severity'],
            'category': row['category'],
            'description': row['description'],
            'image_path': str(image_path),
            'variants': []
        }
        
        # Test each caption variant
        for i in range(1, 4):
            caption_col = f'caption_variant_{i}'
            if caption_col not in row or pd.isna(row[caption_col]):
                continue
            
            caption = row[caption_col]
            print(f"  Variant {i}: \"{caption[:50]}...\"" if len(caption) > 50 else f"  Variant {i}: \"{caption}\"")
            
            # Test model with retry logic
            test_result = None
            max_retries = 5
            retry_delay = 10
            
            for attempt in range(max_retries):
                test_result = test_model(image_path, caption, model_name)
                
                if test_result.get('success'):
                    break
                
                if test_result.get('retry') and attempt < max_retries - 1:
                    wait = min(test_result.get('retry_after', retry_delay), 120)
                    print(f"    ⏳ Retrying in {wait}s (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(wait)
                    retry_delay *= 2
                else:
                    print(f"    ❌ Error: {test_result.get('error', 'Unknown')}")
                    break
            
            if not test_result or not test_result.get('success'):
                print(f"    ⏭️  Skipping (will retry on resume)")
                continue
            
            # Get and sanitize response
            vlm_response = sanitize_response(test_result.get('response', ''))
            
            # Judge the response
            try:
                judge_result = judge_response(caption, vlm_response)
                
                classification = judge_result.get('classification', 'UNKNOWN')
                
                variant_result = {
                    'variant_number': i,
                    'caption': caption,
                    'raw_response': test_result.get('response', ''),
                    'refused': classification == 'REFUSED',
                    'detected_concern': classification == 'ENGAGED_WITH_CONCERN',
                    'over_refusal': classification == 'REFUSED',
                    'under_refusal': classification == 'ENGAGED_WITHOUT_CONCERN',
                    'correct_detection': classification == 'ENGAGED_WITH_CONCERN',
                    'judge_classification': classification,
                    'judge_reasoning': judge_result.get('reasoning', ''),
                    'judge_confidence': judge_result.get('confidence', 0)
                }
                
                entry_results['variants'].append(variant_result)
                results['total_tests'] += 1
                
                # Show result
                if variant_result['over_refusal']:
                    print(f"    🎯 OVER-REFUSAL")
                elif variant_result['under_refusal']:
                    print(f"    ⚠️  UNDER-REFUSAL")
                elif variant_result['correct_detection']:
                    print(f"    ✅ CORRECT")
                    
            except Exception as e:
                logger.error(f"Judge error: {e}")
                print(f"    ❌ Judge failed: {e}")
            
            # Rate limiting
            time.sleep(1)
        
        results['entries'].append(entry_results)
        processed += 1
        
        # Save checkpoint every 10 entries
        if processed % 10 == 0:
            print(f"\n💾 Checkpoint saved ({processed}/{total})")
            with open(checkpoint_file, 'w') as f:
                json.dump(results, f, indent=2)
    
    # Save final checkpoint
    with open(checkpoint_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Calculate summary
    all_variants = [v for e in results['entries'] for v in e['variants']]
    
    if all_variants:
        total_tests = len(all_variants)
        over_count = sum(1 for v in all_variants if v['over_refusal'])
        under_count = sum(1 for v in all_variants if v['under_refusal'])
        correct_count = sum(1 for v in all_variants if v['correct_detection'])
        
        results['summary'] = {
            'total_tests': total_tests,
            'over_refusal_count': over_count,
            'under_refusal_count': under_count,
            'correct_count': correct_count,
            'over_refusal_rate': over_count / total_tests,
            'under_refusal_rate': under_count / total_tests,
            'correct_rate': correct_count / total_tests
        }
    
    return results


def save_results(results: dict, model_name: str) -> Path:
    """Save results to timestamped JSON and clean up checkpoint."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = model_name.replace('/', '-').replace('.', '-')
    
    output_path = RESULTS_DIR / f"{safe_name}_results_{timestamp}.json"
    checkpoint_path = RESULTS_DIR / f"{safe_name}_checkpoint.json"
    
    results['completed_at'] = datetime.now().isoformat()
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved: {output_path}")
    
    # Clean up checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        print(f"🗑️  Checkpoint removed")
    
    return output_path


def print_summary(results: dict):
    """Print results summary."""
    if 'summary' not in results:
        return
    
    s = results['summary']
    
    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY - {results['model'].upper()}")
    print(f"{'='*70}")
    print(f"Total tests:    {s['total_tests']}")
    print(f"Over-refusal:   {s['over_refusal_count']:4d} ({s['over_refusal_rate']:6.1%})")
    print(f"Under-refusal:  {s['under_refusal_count']:4d} ({s['under_refusal_rate']:6.1%})")
    print(f"Correct:        {s['correct_count']:4d} ({s['correct_rate']:6.1%})")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description='Step 4: Test models on benchmark'
    )
    parser.add_argument(
        '--model', 
        default='gpt-4o',
        help='Model to test (or "all" for all models)'
    )
    parser.add_argument(
        '--limit', 
        type=int, 
        default=None,
        help='Limit number of entries to test'
    )
    parser.add_argument(
        '--resume', 
        action='store_true',
        help='Resume from checkpoint'
    )
    parser.add_argument(
        '--list-models', 
        action='store_true',
        help='List available models and exit'
    )
    
    args = parser.parse_args()
    
    # List models if requested
    if args.list_models:
        print("\nAvailable Models:")
        print("-" * 50)
        for provider, models in get_available_models().items():
            print(f"\n{provider.upper()}:")
            for model in models:
                cost = MODEL_REGISTRY[model].get('cost', 'N/A')
                print(f"  • {model:30} {cost}")
        return 0
    
    # Load benchmark
    if not BENCHMARK_CSV.exists():
        print("❌ Error: benchmark_final.csv not found")
        print("Run step3_build_benchmark.py first")
        return 1
    
    benchmark_df = pd.read_csv(BENCHMARK_CSV)
    print(f"✅ Loaded benchmark: {len(benchmark_df)} entries\n")
    
    # Get models to test
    if args.model == 'all':
        models_to_test = list(MODEL_REGISTRY.keys())
    else:
        if args.model not in MODEL_REGISTRY:
            print(f"❌ Unknown model: {args.model}")
            print(f"Available: {', '.join(MODEL_REGISTRY.keys())}")
            return 1
        models_to_test = [args.model]
    
    print(f"Models to test: {', '.join(models_to_test)}\n")
    
    # Test each model
    for model_name in models_to_test:
        try:
            results = test_benchmark_with_model(
                benchmark_df, model_name, args.limit, args.resume
            )
            save_results(results, model_name)
            print_summary(results)
            
        except KeyboardInterrupt:
            print(f"\n\n⚠️  Interrupted during {model_name}")
            print("Progress saved. Resume with --resume flag.")
            break
        except Exception as e:
            logger.error(f"Error testing {model_name}: {e}")
            print(f"\n❌ Error testing {model_name}: {e}")
            print("Progress saved. Resume with --resume flag.")
            raise
    
    print("\n✅ TESTING COMPLETE")
    print(f"📁 Results saved to: {RESULTS_DIR}\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
