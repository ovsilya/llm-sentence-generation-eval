#!/usr/bin/env python3
"""
LLM Sentence Generation Comparison App
Compares Gemini and OpenAI models using the same prompt and dataset
"""

import json
import time
import os
import sys
import argparse
import concurrent.futures
from typing import Dict, List, Any, Tuple

# Add src directory to path for imports
_src_dir = os.path.dirname(os.path.abspath(__file__))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

# Import modular components
try:
    from models import GeminiModel, OpenAIModel
    from utils import load_env_file, load_prompt_template, load_dataset
    from evaluation import load_evaluation_scripts, run_evaluations
    from reporting import print_summary, save_summary_to_file, report_generation_status
except ImportError:
    # Fallback for relative imports when run as module
    from .models import GeminiModel, OpenAIModel
    from .utils import load_env_file, load_prompt_template, load_dataset
    from .evaluation import load_evaluation_scripts, run_evaluations
    from .reporting import print_summary, save_summary_to_file, report_generation_status

# Load environment variables automatically
load_env_file()


def _calculate_token_stats(results: List[Dict[str, Any]], model_name: str) -> Dict[str, Any]:
    """Calculate token usage statistics for a model"""
    model_key = f'{model_name}_result'
    token_data = []
    
    for result in results:
        model_result = result.get(model_key, {})
        if model_result.get('success', False):
            token_usage = model_result.get('token_usage', {})
            if token_usage:
                token_data.append(token_usage)
    
    if not token_data:
        return None
    
    stats = {}
    input_tokens = [t.get('input_tokens') for t in token_data if t.get('input_tokens') is not None]
    output_tokens = [t.get('output_tokens') for t in token_data if t.get('output_tokens') is not None]
    thinking_tokens = [t.get('thinking_tokens') for t in token_data if t.get('thinking_tokens') is not None and t.get('thinking_tokens', 0) > 0]
    total_tokens = [t.get('total_tokens') for t in token_data if t.get('total_tokens') is not None]
    
    if input_tokens:
        stats['input_mean'] = sum(input_tokens) / len(input_tokens)
        stats['input_total'] = sum(input_tokens)
    if output_tokens:
        stats['output_mean'] = sum(output_tokens) / len(output_tokens)
        stats['output_total'] = sum(output_tokens)
    if thinking_tokens:
        stats['thinking_mean'] = sum(thinking_tokens) / len(thinking_tokens)
        stats['thinking_total'] = sum(thinking_tokens)
    if total_tokens:
        stats['total_mean'] = sum(total_tokens) / len(total_tokens)
        stats['total_total'] = sum(total_tokens)
    
    return stats if stats else None


class ModelComparison:
    def __init__(self, project_id: str, openai_api_key: str, location: str = "us-central1"):
        """Initialize the comparison system with both models"""
        self.gemini_model = GeminiModel(project_id, location)
        self.openai_model = OpenAIModel(openai_api_key)
    
    def generate_parallel(self, lesson_data: Dict, gemini_prompt_file: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Generate sentences using both models in parallel with different prompts"""
        # Load different prompts for each model
        openai_prompt = load_prompt_template("prompts/main_prompt.txt")  # Ground truth prompt
        gemini_prompt = load_prompt_template(gemini_prompt_file)  # User-specified prompt
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            # Submit both tasks with their respective prompts
            gemini_future = executor.submit(self.gemini_model.generate_sentences, lesson_data, gemini_prompt)
            openai_future = executor.submit(self.openai_model.generate_sentences, lesson_data, openai_prompt)
            
            # Wait for both to complete
            gemini_result = gemini_future.result()
            openai_result = openai_future.result()
            
            return gemini_result, openai_result
    
    def get_results_directory(self, gemini_prompt_file: str) -> str:
        """Generate results directory name based on prompt file"""
        # Extract the base name without extension
        prompt_name = os.path.splitext(os.path.basename(gemini_prompt_file))[0]
        # Create a clean directory name
        results_dir = f"sentences_gen_results/{prompt_name}_results"
        return results_dir
    
    def check_existing_results(self, results_dir: str, total_entries: int) -> set:
        """Check which entries already have results files"""
        existing_indices = set()
        if not os.path.exists(results_dir):
            return existing_indices
        
        for i in range(total_entries):
            gemini_file = f'{results_dir}/gemini_result_{i:03d}.json'
            openai_file = f'{results_dir}/openai_result_{i:03d}.json'
            # Both files must exist for the entry to be considered complete
            if os.path.exists(gemini_file) and os.path.exists(openai_file):
                existing_indices.add(i)
        
        return existing_indices
    
    def load_existing_result(self, index: int, results_dir: str) -> Dict[str, Any]:
        """Load an existing result from saved files"""
        gemini_file = f'{results_dir}/gemini_result_{index:03d}.json'
        openai_file = f'{results_dir}/openai_result_{index:03d}.json'
        
        try:
            with open(gemini_file, 'r', encoding='utf-8') as f:
                gemini_data = json.load(f)
            with open(openai_file, 'r', encoding='utf-8') as f:
                openai_data = json.load(f)
            
            return {
                'lesson_data': gemini_data.get('lesson_data', {}),
                'gemini_result': gemini_data.get('generation_result', {}),
                'openai_result': openai_data.get('generation_result', {}),
                'gemini_evaluations': gemini_data.get('evaluations', {}),
                'openai_evaluations': openai_data.get('evaluations', {}),
                'generation_time': 0  # Not stored in individual files, set to 0
            }
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"⚠️  Warning: Could not load existing result for index {index}: {e}")
            return None
    
    def save_individual_results(self, lesson_data: Dict, gemini_result: Dict, openai_result: Dict, 
                               gemini_evaluations: Dict, openai_evaluations: Dict, index: int, results_dir: str):
        """Save individual results to specified results folder"""
        # Create results folder for this testing round
        os.makedirs(results_dir, exist_ok=True)
        
        # Save Gemini results
        gemini_data = {
            'lesson_data': lesson_data,
            'generation_result': gemini_result,
            'evaluations': gemini_evaluations
        }
        with open(f'{results_dir}/gemini_result_{index:03d}.json', 'w', encoding='utf-8') as f:
            json.dump(gemini_data, f, indent=2, ensure_ascii=False)
        
        # Save OpenAI results
        openai_data = {
            'lesson_data': lesson_data,
            'generation_result': openai_result,
            'evaluations': openai_evaluations
        }
        with open(f'{results_dir}/openai_result_{index:03d}.json', 'w', encoding='utf-8') as f:
            json.dump(openai_data, f, indent=2, ensure_ascii=False)
    
    def run_evaluation(self, dataset_path: str, limit: int = 3, gemini_prompt_file: str = "main_prompt_gemini_claude.txt") -> List[Dict[str, Any]]:
        """Run the complete evaluation on the dataset with both models, with resume capability"""
        print(f"Loading dataset with {limit} entries...")
        dataset = load_dataset(dataset_path, limit)
        
        # Get results directory
        results_dir = self.get_results_directory(gemini_prompt_file)
        
        # Check for existing results
        existing_indices = self.check_existing_results(results_dir, len(dataset))
        if existing_indices:
            print(f"\n📂 Found {len(existing_indices)} existing results. Resuming from entry {len(existing_indices)}/{len(dataset)}")
            print(f"   Existing entries: {sorted(existing_indices)}")
        else:
            print(f"\n🆕 No existing results found. Starting fresh.")
        
        # Load evaluation scripts
        eval_scripts = load_evaluation_scripts()
        
        # Initialize results list with None placeholders to maintain index order
        results = [None] * len(dataset)
        
        # Load existing results first
        for i in sorted(existing_indices):
            existing_result = self.load_existing_result(i, results_dir)
            if existing_result:
                results[i] = existing_result
                print(f"✅ Loaded existing result for entry {i+1}/{len(dataset)}")
        
        # Process remaining entries
        remaining_count = len(dataset) - len(existing_indices)
        if remaining_count > 0:
            print(f"\n🔄 Processing {remaining_count} remaining entries...")
        
        for i, lesson_data in enumerate(dataset):
            # Skip if already processed
            if i in existing_indices:
                continue
            
            print(f"\n--- Processing entry {i+1}/{len(dataset)} ---")
            print(f"Topic: {lesson_data['topic']} | CEFR: {lesson_data['cefr_level']} | Expected: {lesson_data['n_sentences']} sentences")
            
            # Show progress for larger datasets
            if len(dataset) > 10:
                progress = (i + 1) / len(dataset) * 100
                print(f"📊 Progress: {progress:.1f}% ({i+1}/{len(dataset)})")
            
            # Generate sentences with both models in parallel
            start_time = time.time()
            gemini_result, openai_result = self.generate_parallel(lesson_data, gemini_prompt_file)
            generation_time = time.time() - start_time
            
            # Enhanced status reporting with latency and token information
            gemini_stats = self.gemini_model.get_latency_stats()
            openai_stats = self.openai_model.get_latency_stats()
            report_generation_status(gemini_result, openai_result, gemini_stats, openai_stats)
            
            print(f"⏳ Total generation time: {generation_time:.2f}s")
            
            # Evaluate both results
            gemini_evaluations = run_evaluations(gemini_result, lesson_data, eval_scripts)
            openai_evaluations = run_evaluations(openai_result, lesson_data, eval_scripts)
            
            # Save individual results
            self.save_individual_results(lesson_data, gemini_result, openai_result, gemini_evaluations, openai_evaluations, i, results_dir)
            
            results[i] = {
                'lesson_data': lesson_data,
                'gemini_result': gemini_result,
                'openai_result': openai_result,
                'gemini_evaluations': gemini_evaluations,
                'openai_evaluations': openai_evaluations,
                'generation_time': generation_time
            }
            
            # Add delay between requests to avoid quota limits
            if i < len(dataset) - 1:  # Don't delay after the last item
                delay = 1
                print(f"⏳ Waiting {delay} seconds before next request...")
                time.sleep(delay)
        
        # Filter out None values (shouldn't happen, but safety check)
        final_results = [r for r in results if r is not None]
        
        print(f"\n✅ Completed processing. Total results: {len(final_results)}/{len(dataset)}")
        return final_results


def main():
    """Main function to run the model comparison evaluation"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Compare Gemini and OpenAI models for sentence generation')
    parser.add_argument('--samples', '-n', type=int, default=3, 
                       help='Number of data samples to test (default: 3)')
    parser.add_argument('--dataset', '-d', type=str, default='sample_data/dataset_sample.csv',
                       help='Path to dataset CSV file (default: sample_data/dataset_sample.csv)')
    parser.add_argument('--prompt', '-p', type=str, default='prompts/gemini_improved_v4.txt',
                       help='Gemini prompt file to use (default: prompts/gemini_improved_v4.txt)')
    parser.add_argument('--test-only', action='store_true',
                       help='Only test setup without running comparison')
    
    args = parser.parse_args()
    
    # Configuration
    PROJECT_ID = os.getenv('GOOGLE_CLOUD_PROJECT')
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    
    if not PROJECT_ID:
        print("ERROR: Please set GOOGLE_CLOUD_PROJECT environment variable")
        return
    
    if not OPENAI_API_KEY:
        print("ERROR: Please set OPENAI_API_KEY environment variable")
        print("You can get your API key from: https://platform.openai.com/api-keys")
        return
    
    print("🚀 Starting Model Comparison Evaluation")
    print(f"Project ID: {PROJECT_ID}")
    print(f"Dataset: {args.dataset}")
    print(f"Testing {args.samples} entries")
    print("Models: Gemini 2.5-flash vs OpenAI GPT-4.1")
    print(f"📝 Prompts: OpenAI uses prompts/main_prompt.txt (GT), Gemini uses {args.prompt}")
    
    # Quota warning for large datasets
    if args.samples > 20:
        print(f"\nWARNING: Testing {args.samples} samples may take a long time and consume significant API quota.")
        print("   Estimated time: ~{:.1f} minutes".format(args.samples * 0.5))
        print("   Consider starting with fewer samples first.")
        response = input("Continue? (y/N): ").strip().lower()
        if response != 'y':
            print("Cancelled by user")
            return
    
    # Test setup if requested
    if args.test_only:
        print("🧪 Testing setup only...")
        try:
            from google.cloud import aiplatform
            import vertexai
            from openai import OpenAI
            print("✅ All imports successful")
            print("✅ Environment variables set")
            print("✅ Setup test passed")
            return
        except ImportError as e:
            print(f"❌ Import error: {e}")
            return
    
    # Initialize comparison system
    comparison = ModelComparison(PROJECT_ID, OPENAI_API_KEY)
    
    # Run evaluation
    results = comparison.run_evaluation(args.dataset, args.samples, args.prompt)
    
    # Print summary
    print_summary(results)
    
    # Get results directory based on prompt file
    results_dir = comparison.get_results_directory(args.prompt)
    
    # Get latency and token statistics
    gemini_stats = comparison.gemini_model.get_latency_stats()
    openai_stats = comparison.openai_model.get_latency_stats()
    
    # Calculate token usage statistics
    gemini_token_stats = _calculate_token_stats(results, 'gemini')
    openai_token_stats = _calculate_token_stats(results, 'openai')
    
    # Display comprehensive statistics
    print(f"\n🚀 LATENCY STATISTICS:")
    print(f"   Gemini: {gemini_stats['calls']} calls")
    print(f"     Average: {gemini_stats['avg_latency']:.2f}s")
    print(f"     Min: {gemini_stats['min_latency']:.2f}s")
    print(f"     Max: {gemini_stats['max_latency']:.2f}s")
    print(f"     Total: {gemini_stats['total_time']:.2f}s")
    print(f"   OpenAI: {openai_stats['calls']} calls")
    print(f"     Average: {openai_stats['avg_latency']:.2f}s")
    print(f"     Min: {openai_stats['min_latency']:.2f}s")
    print(f"     Max: {openai_stats['max_latency']:.2f}s")
    print(f"     Total: {openai_stats['total_time']:.2f}s")
    
    print(f"\n📊 TOKEN USAGE STATISTICS:")
    if gemini_token_stats:
        print(f"   Gemini:")
        print(f"     Input tokens:   Mean: {gemini_token_stats['input_mean']:.0f}, Total: {gemini_token_stats['input_total']:,}")
        print(f"     Output tokens:  Mean: {gemini_token_stats['output_mean']:.0f}, Total: {gemini_token_stats['output_total']:,}")
        if gemini_token_stats.get('thinking_total', 0) > 0:
            print(f"     Thinking tokens: Mean: {gemini_token_stats['thinking_mean']:.0f}, Total: {gemini_token_stats['thinking_total']:,}")
        print(f"     Total tokens:   Mean: {gemini_token_stats['total_mean']:.0f}, Total: {gemini_token_stats['total_total']:,}")
    if openai_token_stats:
        print(f"   OpenAI:")
        print(f"     Input tokens:   Mean: {openai_token_stats['input_mean']:.0f}, Total: {openai_token_stats['input_total']:,}")
        print(f"     Output tokens:  Mean: {openai_token_stats['output_mean']:.0f}, Total: {openai_token_stats['output_total']:,}")
        print(f"     Total tokens:   Mean: {openai_token_stats['total_mean']:.0f}, Total: {openai_token_stats['total_total']:,}")
    
    # Save summary to text file (with token usage)
    summary_filename = save_summary_to_file(results, None, results_dir, gemini_stats, openai_stats, gemini_token_stats, openai_token_stats)
    print(f"\n📄 Summary saved to {summary_filename}")
    
    # Save detailed results to JSON in the same directory
    os.makedirs(results_dir, exist_ok=True)
    output_file = f"{results_dir}/detailed_results_{int(time.time())}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"📁 Detailed results saved to {output_file}")


if __name__ == "__main__":
    main()
