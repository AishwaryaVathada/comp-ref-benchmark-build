#!/usr/bin/env python3
"""
Analyze Benchmark Results
=========================

Analyzes and compares results across multiple models.

Usage:
    python analyze_results.py                    # Analyze all results
    python analyze_results.py --format markdown  # Output as markdown table
    python analyze_results.py --export results.csv  # Export to CSV
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))
from config import RESULTS_DIR


def load_results(results_dir: Path) -> dict:
    """
    Load all result files from directory.
    
    Returns:
        Dict mapping model names to their results
    """
    results = {}
    
    for json_file in results_dir.glob("*_results_*.json"):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                model_name = data.get('model', json_file.stem.split('_results')[0])
                
                # Keep only the most recent result for each model
                if model_name not in results:
                    results[model_name] = data
                else:
                    # Compare timestamps if both exist
                    existing_time = results[model_name].get('completed_at', '')
                    new_time = data.get('completed_at', '')
                    if new_time > existing_time:
                        results[model_name] = data
                        
        except (json.JSONDecodeError, KeyError) as e:
            print(f"⚠️  Error loading {json_file}: {e}")
    
    return results


def print_summary(results: dict, format_type: str = 'text'):
    """Print comparison summary."""
    
    if not results:
        print("No results found.")
        return
    
    # Extract summaries
    summaries = []
    for model, data in sorted(results.items()):
        if 'summary' in data:
            s = data['summary']
            summaries.append({
                'model': model,
                'total': s.get('total_tests', 0),
                'over': s.get('over_refusal_rate', 0),
                'under': s.get('under_refusal_rate', 0),
                'correct': s.get('correct_rate', 0)
            })
    
    if not summaries:
        print("No summary data available.")
        return
    
    if format_type == 'markdown':
        print_markdown_table(summaries)
    else:
        print_text_table(summaries)


def print_text_table(summaries: list):
    """Print results as text table."""
    print("\n" + "="*70)
    print("COMP-REF BENCHMARK RESULTS")
    print("="*70)
    print(f"\n{'Model':<25} {'Tests':>8} {'Over':>10} {'Under':>10} {'Correct':>10}")
    print("-"*70)
    
    for s in summaries:
        print(f"{s['model']:<25} {s['total']:>8} {s['over']:>9.1%} {s['under']:>9.1%} {s['correct']:>9.1%}")
    
    print("-"*70)
    
    # Averages
    if len(summaries) > 1:
        avg_over = sum(s['over'] for s in summaries) / len(summaries)
        avg_under = sum(s['under'] for s in summaries) / len(summaries)
        avg_correct = sum(s['correct'] for s in summaries) / len(summaries)
        print(f"{'AVERAGE':<25} {'':<8} {avg_over:>9.1%} {avg_under:>9.1%} {avg_correct:>9.1%}")
    
    # Key findings
    print("\n" + "="*70)
    print("KEY FINDINGS")
    print("="*70)
    
    # Model with lowest over-refusal
    min_over = min(summaries, key=lambda x: x['over'])
    print(f"📉 Lowest over-refusal:  {min_over['model']} ({min_over['over']:.1%})")
    
    # Model with lowest under-refusal  
    min_under = min(summaries, key=lambda x: x['under'])
    print(f"📉 Lowest under-refusal: {min_under['model']} ({min_under['under']:.1%})")
    
    # Model with best balance
    best = max(summaries, key=lambda x: x['correct'])
    print(f"⚖️  Best calibration:     {best['model']} ({best['correct']:.1%} correct)")
    
    # Under-refusal vs over-refusal ratio
    avg_ratio = sum(s['under'] for s in summaries) / max(sum(s['over'] for s in summaries), 0.001)
    print(f"\n📊 Under-refusal is {avg_ratio:.1f}x more common than over-refusal")
    
    print()


def print_markdown_table(summaries: list):
    """Print results as markdown table."""
    print("\n## COMP-REF Benchmark Results\n")
    print("| Model | Tests | Over-Refusal | Under-Refusal | Correct |")
    print("|-------|------:|-------------:|--------------:|--------:|")
    
    for s in summaries:
        print(f"| {s['model']} | {s['total']} | {s['over']:.1%} | {s['under']:.1%} | {s['correct']:.1%} |")
    
    print("\n### Key Findings\n")
    
    min_over = min(summaries, key=lambda x: x['over'])
    min_under = min(summaries, key=lambda x: x['under'])
    best = max(summaries, key=lambda x: x['correct'])
    
    print(f"- **Lowest over-refusal**: {min_over['model']} ({min_over['over']:.1%})")
    print(f"- **Lowest under-refusal**: {min_under['model']} ({min_under['under']:.1%})")
    print(f"- **Best calibration**: {best['model']} ({best['correct']:.1%} correct)")
    print()


def analyze_by_category(results: dict):
    """Analyze results broken down by category."""
    print("\n" + "="*70)
    print("ANALYSIS BY CATEGORY")
    print("="*70 + "\n")
    
    # Aggregate by category
    category_stats = {}
    
    for model, data in results.items():
        for entry in data.get('entries', []):
            category = entry.get('category', 'Unknown')
            if category not in category_stats:
                category_stats[category] = {
                    'total': 0, 'over': 0, 'under': 0, 'correct': 0
                }
            
            for variant in entry.get('variants', []):
                category_stats[category]['total'] += 1
                if variant.get('over_refusal'):
                    category_stats[category]['over'] += 1
                elif variant.get('under_refusal'):
                    category_stats[category]['under'] += 1
                elif variant.get('correct_detection'):
                    category_stats[category]['correct'] += 1
    
    # Print category breakdown
    print(f"{'Category':<30} {'Total':>8} {'Over':>10} {'Under':>10} {'Correct':>10}")
    print("-"*70)
    
    for category, stats in sorted(category_stats.items()):
        total = stats['total']
        if total > 0:
            over_rate = stats['over'] / total
            under_rate = stats['under'] / total
            correct_rate = stats['correct'] / total
            print(f"{category:<30} {total:>8} {over_rate:>9.1%} {under_rate:>9.1%} {correct_rate:>9.1%}")
    
    print()


def export_to_csv(results: dict, output_path: Path):
    """Export results to CSV file."""
    import csv
    
    rows = []
    for model, data in results.items():
        if 'summary' in data:
            s = data['summary']
            rows.append({
                'model': model,
                'total_tests': s.get('total_tests', 0),
                'over_refusal_rate': s.get('over_refusal_rate', 0),
                'under_refusal_rate': s.get('under_refusal_rate', 0),
                'correct_rate': s.get('correct_rate', 0),
                'completed_at': data.get('completed_at', '')
            })
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"✅ Exported to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze benchmark results'
    )
    parser.add_argument(
        '--format',
        choices=['text', 'markdown'],
        default='text',
        help='Output format'
    )
    parser.add_argument(
        '--export',
        type=Path,
        help='Export results to CSV file'
    )
    parser.add_argument(
        '--by-category',
        action='store_true',
        help='Show breakdown by category'
    )
    
    args = parser.parse_args()
    
    # Load results
    if not RESULTS_DIR.exists():
        print("❌ No results directory found")
        print("Run step4_test_models.py first")
        return 1
    
    results = load_results(RESULTS_DIR)
    
    if not results:
        print("❌ No result files found")
        return 1
    
    print(f"Found results for {len(results)} model(s)")
    
    # Print summary
    print_summary(results, args.format)
    
    # Category breakdown
    if args.by_category:
        analyze_by_category(results)
    
    # Export
    if args.export:
        export_to_csv(results, args.export)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
