"""Reporting functions for model comparison results"""
import os
import time
import pandas as pd
from typing import Dict, List, Any


def generate_comparison_csv(results: List[Dict[str, Any]], results_dir: str) -> str:
    """Generate a side-by-side comparison CSV"""
    comparison_data = []
    
    for result in results:
        lesson_data = result['lesson_data']
        gemini_result = result['gemini_result']
        openai_result = result['openai_result']
        gemini_evaluations = result['gemini_evaluations']
        openai_evaluations = result['openai_evaluations']
        
        # Extract metrics for both models
        row = {
            'cefr_level': lesson_data['cefr_level'],
            'idx': lesson_data['idx'],
            'topic': lesson_data['topic'],
            'n_sentences_expected': lesson_data['n_sentences'],
            'max_words': lesson_data['max_words'],
            
            # Gemini metrics
            'gemini_success': gemini_result['success'],
            'gemini_sentences_count': len(gemini_result['sentences']) if gemini_result['success'] else 0,
            'gemini_repetitiveness': gemini_evaluations.get('repetitiveness', {}).get('repetitiveness_score', None),
            'gemini_structure_correct': gemini_evaluations.get('structure', {}).get('is_correct_structure', None),
            'gemini_structure_wo_count': gemini_evaluations.get('structure_wo_count', {}).get('is_correct_structure_wo_count', None),
            'gemini_length_correct': gemini_evaluations.get('length_correct', {}).get('sentences_length', None),
            'gemini_length_share': gemini_evaluations.get('length_share', {}).get('sentences_length_share', None),
            
            # OpenAI metrics
            'openai_success': openai_result['success'],
            'openai_sentences_count': len(openai_result['sentences']) if openai_result['success'] else 0,
            'openai_repetitiveness': openai_evaluations.get('repetitiveness', {}).get('repetitiveness_score', None),
            'openai_structure_correct': openai_evaluations.get('structure', {}).get('is_correct_structure', None),
            'openai_structure_wo_count': openai_evaluations.get('structure_wo_count', {}).get('is_correct_structure_wo_count', None),
            'openai_length_correct': openai_evaluations.get('length_correct', {}).get('sentences_length', None),
            'openai_length_share': openai_evaluations.get('length_share', {}).get('sentences_length_share', None),
        }
        
        comparison_data.append(row)
    
    # Create DataFrame and save to CSV in the results directory
    df = pd.DataFrame(comparison_data)
    os.makedirs(results_dir, exist_ok=True)
    csv_filename = f"{results_dir}/model_comparison_results_{int(time.time())}.csv"
    df.to_csv(csv_filename, index=False)
    
    return csv_filename


def save_summary_to_file(results: List[Dict[str, Any]], csv_filename: str, results_dir: str,
                         gemini_stats: Dict, openai_stats: Dict,
                         gemini_token_stats: Dict = None, openai_token_stats: Dict = None) -> str:
    """Save the model comparison summary to a text file"""
    os.makedirs(results_dir, exist_ok=True)
    
    # Create summary content
    summary_content = []
    summary_content.append("MODEL COMPARISON SUMMARY")
    summary_content.append("=" * 60)
    summary_content.append("OpenAI: main_prompt.txt (Ground Truth)")
    summary_content.append(f"Gemini: {os.path.basename(results_dir.replace('_results', ''))}.txt")
    summary_content.append("=" * 60)
    
    if not results:
        summary_content.append("No results to summarize")
    else:
        # Separate successful results for each model
        gemini_successful = [r for r in results if r['gemini_result']['success']]
        openai_successful = [r for r in results if r['openai_result']['success']]
        
        # Gemini summary
        if gemini_successful:
            summary_content.append("\nGEMINI RESULTS:")
            summary_content.append(f"Successful generations: {len(gemini_successful)}/{len(results)}")
            
            # Calculate averages
            gemini_repetitiveness_scores = [r['gemini_evaluations'].get('repetitiveness', {}).get('repetitiveness_score', 0) 
                                          for r in gemini_successful 
                                          if r['gemini_evaluations'].get('repetitiveness', {}).get('repetitiveness_score') is not None]
            if gemini_repetitiveness_scores:
                avg_repetitiveness = sum(gemini_repetitiveness_scores) / len(gemini_repetitiveness_scores)
                summary_content.append(f" Average Repetitiveness Score: {avg_repetitiveness:.2f}")
            
            # Structure correctness
            structure_correct = sum(1 for r in gemini_successful 
                                  if r['gemini_evaluations'].get('structure', {}).get('is_correct_structure', False))
            summary_content.append(f" Structure Correct: {structure_correct}/{len(gemini_successful)} ({structure_correct/len(gemini_successful)*100:.1f}%)")
        else:
            summary_content.append("\nGEMINI: No successful generations")
        
        summary_content.append("\n" + "-" * 60)
        
        # OpenAI summary
        if openai_successful:
            summary_content.append("\nOPENAI RESULTS:")
            summary_content.append(f"Successful generations: {len(openai_successful)}/{len(results)}")
            
            # Calculate averages
            openai_repetitiveness_scores = [r['openai_evaluations'].get('repetitiveness', {}).get('repetitiveness_score', 0) 
                                           for r in openai_successful 
                                           if r['openai_evaluations'].get('repetitiveness', {}).get('repetitiveness_score') is not None]
            if openai_repetitiveness_scores:
                avg_repetitiveness = sum(openai_repetitiveness_scores) / len(openai_repetitiveness_scores)
                summary_content.append(f" Average Repetitiveness Score: {avg_repetitiveness:.2f}")
            
            # Structure correctness
            structure_correct = sum(1 for r in openai_successful 
                                  if r['openai_evaluations'].get('structure', {}).get('is_correct_structure', False))
            summary_content.append(f" Structure Correct: {structure_correct}/{len(openai_successful)} ({structure_correct/len(openai_successful)*100:.1f}%)")
        else:
            summary_content.append("\nOPENAI: No successful generations")
    
    # Add latency statistics
    summary_content.append("\n" + "=" * 60)
    summary_content.append("LATENCY STATISTICS:")
    summary_content.append("-" * 30)
    
    summary_content.append(f"Gemini: {gemini_stats['calls']} calls")
    summary_content.append(f"  Average: {gemini_stats['avg_latency']:.2f}s")
    summary_content.append(f"  Min: {gemini_stats['min_latency']:.2f}s")
    summary_content.append(f"  Max: {gemini_stats['max_latency']:.2f}s")
    summary_content.append(f"  Total time: {gemini_stats['total_time']:.2f}s")
    
    summary_content.append(f"\nOpenAI: {openai_stats['calls']} calls")
    summary_content.append(f"  Average: {openai_stats['avg_latency']:.2f}s")
    summary_content.append(f"  Min: {openai_stats['min_latency']:.2f}s")
    summary_content.append(f"  Max: {openai_stats['max_latency']:.2f}s")
    summary_content.append(f"  Total time: {openai_stats['total_time']:.2f}s")
    
    # Performance comparison
    if gemini_stats['calls'] > 0 and openai_stats['calls'] > 0:
        speed_ratio = openai_stats['avg_latency'] / gemini_stats['avg_latency']
        if speed_ratio > 1:
            summary_content.append(f"\nPerformance: OpenAI is {speed_ratio:.2f}x faster than Gemini")
        else:
            summary_content.append(f"\nPerformance: Gemini is {1/speed_ratio:.2f}x faster than OpenAI")
    
    # Add token usage statistics
    summary_content.append("\n" + "=" * 60)
    summary_content.append("TOKEN USAGE STATISTICS:")
    summary_content.append("-" * 30)
    
    if gemini_token_stats:
        summary_content.append(f"\nGemini:")
        if 'input_mean' in gemini_token_stats:
            summary_content.append(f"  Input Tokens:   Mean: {gemini_token_stats['input_mean']:.0f}, Total: {gemini_token_stats['input_total']:,}")
        if 'output_mean' in gemini_token_stats:
            summary_content.append(f"  Output Tokens:  Mean: {gemini_token_stats['output_mean']:.0f}, Total: {gemini_token_stats['output_total']:,}")
        if 'thinking_mean' in gemini_token_stats:
            summary_content.append(f"  Thinking Tokens: Mean: {gemini_token_stats['thinking_mean']:.0f}, Total: {gemini_token_stats['thinking_total']:,}")
        if 'total_mean' in gemini_token_stats:
            summary_content.append(f"  Total Tokens:   Mean: {gemini_token_stats['total_mean']:.0f}, Total: {gemini_token_stats['total_total']:,}")
    
    if openai_token_stats:
        summary_content.append(f"\nOpenAI:")
        if 'input_mean' in openai_token_stats:
            summary_content.append(f"  Input Tokens:   Mean: {openai_token_stats['input_mean']:.0f}, Total: {openai_token_stats['input_total']:,}")
        if 'output_mean' in openai_token_stats:
            summary_content.append(f"  Output Tokens:  Mean: {openai_token_stats['output_mean']:.0f}, Total: {openai_token_stats['output_total']:,}")
        if 'total_mean' in openai_token_stats:
            summary_content.append(f"  Total Tokens:   Mean: {openai_token_stats['total_mean']:.0f}, Total: {openai_token_stats['total_total']:,}")
    
    summary_content.append("\n" + "=" * 60)
    if csv_filename:
        summary_content.append(f" Comparison CSV: {csv_filename}")
    summary_content.append(f" Individual JSON files saved to: {results_dir}/")
    summary_content.append(f" Detailed results JSON saved to: {results_dir}/detailed_results_*.json")
    summary_content.append(f" Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Save to file
    summary_filename = f"{results_dir}/model_comparison_summary_{int(time.time())}.txt"
    with open(summary_filename, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_content))
    
    return summary_filename


def print_summary(results: List[Dict[str, Any]]):
    """Print summary statistics for both models"""
    if not results:
        print("No results to summarize")
        return
    
    # Separate successful results for each model
    gemini_successful = [r for r in results if r['gemini_result']['success']]
    openai_successful = [r for r in results if r['openai_result']['success']]
    
    print(f"\n{'='*60}")
    print("MODEL COMPARISON SUMMARY")
    print("OpenAI: main_prompt.txt (Ground Truth)")
    print("Gemini: main_prompt_gemini_claude.txt (Claude-optimized)")
    print(f"{'='*60}")
    
    # Gemini summary
    if gemini_successful:
        _print_model_summary("GEMINI", gemini_successful)
    else:
        print("GEMINI: No successful generations")
    
    print("\n" + "-"*60)
    
    # OpenAI summary
    if openai_successful:
        _print_model_summary("OPENAI", openai_successful)
    else:
        print("OPENAI: No successful generations")
    
    print(f"{'='*60}")
    
    # Add repetitiveness comparison summary
    if gemini_successful and openai_successful:
        gemini_repetitiveness = _calculate_model_repetitiveness(gemini_successful, "gemini")
        openai_repetitiveness = _calculate_model_repetitiveness(openai_successful, "openai")
        
        print(f"\n🎯 REPETITIVENESS COMPARISON:")
        print(f"Gemini average: {gemini_repetitiveness:.2f}")
        print(f"OpenAI average: {openai_repetitiveness:.2f}")
        if gemini_repetitiveness > openai_repetitiveness:
            print("🏆 Gemini has LESS repetition (better)")
        elif openai_repetitiveness > gemini_repetitiveness:
            print("🏆 OpenAI has LESS repetition (better)")
        else:
            print("🤝 Both models have similar repetition levels")


def _print_model_summary(model_name: str, successful_results: List[Dict[str, Any]]):
    """Print summary for a specific model"""
    print(f"\n{model_name} RESULTS:")
    
    # Calculate metrics
    structure_correct_count = 0
    structure_wo_count_correct_count = 0
    length_correct_count = 0
    length_share_sum = 0
    repetitiveness_scores = []
    
    for r in successful_results:
        if model_name == "GEMINI":
            evals = r['gemini_evaluations']
        else:
            evals = r['openai_evaluations']
        
        # Structure evaluations
        if 'structure' in evals and 'is_correct_structure' in evals['structure']:
            if evals['structure']['is_correct_structure']:
                structure_correct_count += 1
        
        if 'structure_wo_count' in evals and 'is_correct_structure_wo_count' in evals['structure_wo_count']:
            if evals['structure_wo_count']['is_correct_structure_wo_count']:
                structure_wo_count_correct_count += 1
        
        # Length evaluations
        if 'length_correct' in evals and 'sentences_length' in evals['length_correct']:
            if evals['length_correct']['sentences_length']:
                length_correct_count += 1
        
        if 'length_share' in evals and 'sentences_length_share' in evals['length_share']:
            length_share_sum += evals['length_share']['sentences_length_share']
        
        # Repetitiveness evaluation
        if 'repetitiveness' in evals and 'repetitiveness_score' in evals['repetitiveness']:
            score = evals['repetitiveness']['repetitiveness_score']
            if score is not None:
                repetitiveness_scores.append(score)
    
    # Calculate decimal metrics
    total_tests = len(successful_results)
    is_correct_structure = structure_correct_count / total_tests if total_tests > 0 else 0
    is_correct_structure_wo_count = structure_wo_count_correct_count / total_tests if total_tests > 0 else 0
    sentences_length_correct = length_correct_count / total_tests if total_tests > 0 else 0
    sentences_length_share = length_share_sum / total_tests if total_tests > 0 else 0
    repetitiveness_score = sum(repetitiveness_scores) / len(repetitiveness_scores) if repetitiveness_scores else 0
    
    # Display results with repetitiveness highlighted
    print(f"Data rows tested: {total_tests}")
    print(f"🎯 repetitiveness_score: {repetitiveness_score:.2f} (1=High repetition, 2=Moderate, 3=No repetition)")
    print(f"is_correct_structure: {is_correct_structure:.2f}")
    print(f"is_correct_structure_wo_count: {is_correct_structure_wo_count:.2f}")
    print(f"sentences_length_correct: {sentences_length_correct:.2f}")
    print(f"sentences_length_share: {sentences_length_share:.2f}")


def _calculate_model_repetitiveness(successful_results: List[Dict[str, Any]], model_name: str) -> float:
    """Calculate average repetitiveness score for a model"""
    repetitiveness_scores = []
    
    for r in successful_results:
        if model_name == "gemini":
            evals = r['gemini_evaluations']
        else:
            evals = r['openai_evaluations']
        
        if 'repetitiveness' in evals and 'repetitiveness_score' in evals['repetitiveness']:
            score = evals['repetitiveness']['repetitiveness_score']
            if score is not None:
                repetitiveness_scores.append(score)
    
    return sum(repetitiveness_scores) / len(repetitiveness_scores) if repetitiveness_scores else 0

