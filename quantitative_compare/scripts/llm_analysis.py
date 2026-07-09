#!/usr/bin/env python3

import json
import os
import glob
import pandas as pd
import numpy as np
import re
import warnings
from typing import List, Dict, Tuple, Optional
from collections import Counter

# NLP libraries
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag

# ML libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data
def download_nltk_data():
    """Download required NLTK data if not already present."""
    import ssl
    
    # Fix SSL certificate issues
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
    
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK punkt tokenizer...")
        nltk.download('punkt', quiet=True)
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        print("Downloading NLTK stopwords...")
        nltk.download('stopwords', quiet=True)
    
    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except LookupError:
        print("Downloading NLTK POS tagger...")
        nltk.download('averaged_perceptron_tagger', quiet=True)
    
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        print("Downloading NLTK WordNet...")
        nltk.download('wordnet', quiet=True)

# Initialize NLTK components
download_nltk_data()

# Create fallback stopwords if NLTK download fails
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    print("Warning: Using fallback stopwords list")
    stop_words = {
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
        'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
        'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
        'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
        'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
        'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
        'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 'after',
        'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
        'further', 'then', 'once'
    }

try:
    lemmatizer = WordNetLemmatizer()
except LookupError:
    print("Warning: WordNet not available, using simple lemmatization")
    lemmatizer = None

class LLMAnalyzer:
    """Main class for analyzing LLM sentence generation results."""
    
    def __init__(self, json_folder: str):
        """
        Initialize the analyzer with the path to JSON files.
        
        Args:
            json_folder: Path to folder containing JSON files
        """
        self.json_folder = json_folder
        self.data = []
        self.corpus = []
        self.tfidf_vectorizer = None
        
    def load_json_files(self) -> pd.DataFrame:
        """
        Load all JSON files from the specified folder.
        
        Returns:
            pandas.DataFrame: DataFrame with loaded data
        """
        print(f"Loading JSON files from: {self.json_folder}")
        
        # Find all JSON files
        json_files = glob.glob(os.path.join(self.json_folder, "*.json"))
        json_files = [f for f in json_files if not f.endswith('detailed_results.json')]
        
        print(f"Found {len(json_files)} JSON files")
        
        data_list = []
        corpus_documents = []
        
        for file_path in json_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Extract relevant information
                lesson_data = data.get('lesson_data', {})
                generation_result = data.get('generation_result', {})
                
                # Skip if no sentences or error
                if not generation_result.get('success', False):
                    print(f"Skipping {os.path.basename(file_path)}: Generation failed")
                    continue
                
                sentences = generation_result.get('sentences', [])
                if not sentences:
                    print(f"Skipping {os.path.basename(file_path)}: No sentences")
                    continue
                
                # Extract data
                file_id = os.path.basename(file_path)
                model = generation_result.get('model', 'unknown')
                cefr_level = lesson_data.get('cefr_level', 'unknown')
                topic = lesson_data.get('topic', '')
                lesson_summary = lesson_data.get('lesson_summary', '')
                
                # Extract latency and token usage
                latency_seconds = generation_result.get('latency_seconds', None)
                token_usage = generation_result.get('token_usage', {})
                input_tokens = token_usage.get('input_tokens', None) if token_usage else None
                output_tokens = token_usage.get('output_tokens', None) if token_usage else None
                thinking_tokens = token_usage.get('thinking_tokens', None) if token_usage else None
                total_tokens = token_usage.get('total_tokens', None) if token_usage else None
                
                # Allow missing lesson_summary (use empty string for analysis)
                if not lesson_summary:
                    lesson_summary = ''
                
                # Skip if topic is missing
                if not topic or topic.strip() == '':
                    print(f"Skipping {os.path.basename(file_path)}: Missing topic")
                    continue
                
                # Create document for corpus (sentences + summary)
                document_text = ' '.join(sentences) + ' ' + lesson_summary
                corpus_documents.append(document_text)
                
                data_list.append({
                    'file_id': file_id,
                    'model': model,
                    'cefr_level': cefr_level,
                    'topic': topic,
                    'lesson_summary': lesson_summary,
                    'sentences': sentences,
                    'n_sentences': len(sentences),
                    'latency_seconds': latency_seconds,
                    'input_tokens': input_tokens,
                    'output_tokens': output_tokens,
                    'thinking_tokens': thinking_tokens,
                    'total_tokens': total_tokens
                })
                
            except Exception as e:
                print(f"Error loading {file_path}: {str(e)}")
                continue
        
        self.data = pd.DataFrame(data_list)
        self.corpus = corpus_documents
        
        print(f"Successfully loaded {len(self.data)} files")
        print(f"Models: {self.data['model'].value_counts().to_dict()}")
        print(f"CEFR levels: {self.data['cefr_level'].value_counts().to_dict()}")
        
        return self.data
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for analysis: lowercase, remove stopwords, lemmatize.
        
        Args:
            text: Input text
            
        Returns:
            str: Preprocessed text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters but keep spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if token not in stop_words and len(token) > 1:
                try:
                    if lemmatizer is not None:
                        lemmatized = lemmatizer.lemmatize(token)
                    else:
                        # Simple lemmatization fallback
                        lemmatized = token
                    processed_tokens.append(lemmatized)
                except:
                    processed_tokens.append(token)
        
        return ' '.join(processed_tokens)
    
    def compute_tfidf_relevance(self, row: pd.Series) -> float:
        """
        Compute TF-IDF relevance score for a file's sentences.
        
        Args:
            row: DataFrame row containing file data
            
        Returns:
            float: TF-IDF relevance score (0-1)
        """
        try:
            # Preprocess sentences
            sentences_text = ' '.join(row['sentences'])
            sentences_processed = self.preprocess_text(sentences_text)
            
            # Create reference text (topic + lesson_summary)
            reference_text = row['topic'] + ' ' + row['lesson_summary']
            reference_processed = self.preprocess_text(reference_text)
            
            # Fit TF-IDF vectorizer on corpus if not already done
            if self.tfidf_vectorizer is None:
                processed_corpus = [self.preprocess_text(doc) for doc in self.corpus]
                self.tfidf_vectorizer = TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.8
                )
                self.tfidf_vectorizer.fit(processed_corpus)
            
            # Transform sentences and reference
            sentences_vector = self.tfidf_vectorizer.transform([sentences_processed])
            reference_vector = self.tfidf_vectorizer.transform([reference_processed])
            
            # Compute cosine similarity
            similarity = cosine_similarity(sentences_vector, reference_vector)[0][0]
            
            return float(similarity)
            
        except Exception as e:
            print(f"Error computing TF-IDF for {row['file_id']}: {str(e)}")
            return 0.0
    
    def compute_ttr(self, sentences: List[str]) -> float:
        """
        Compute Type-Token Ratio (TTR) for lexical diversity.
        
        Args:
            sentences: List of sentences
            
        Returns:
            float: TTR score (0-1)
        """
        try:
            # Combine all sentences
            text = ' '.join(sentences)
            
            # Preprocess
            processed_text = self.preprocess_text(text)
            
            # Tokenize
            tokens = word_tokenize(processed_text)
            
            if len(tokens) == 0:
                return 0.0
            
            # Compute TTR
            unique_tokens = len(set(tokens))
            total_tokens = len(tokens)
            
            return unique_tokens / total_tokens if total_tokens > 0 else 0.0
            
        except Exception as e:
            print(f"Error computing TTR: {str(e)}")
            return 0.0
    
    def compute_pos_variety(self, sentences: List[str]) -> float:
        """
        Compute POS variety score for sentence structure diversity.
        Uses a simplified approach based on sentence patterns and word types.
        
        Args:
            sentences: List of sentences
            
        Returns:
            float: POS variety score (0-1)
        """
        try:
            # Simple pattern-based approach since NLTK POS tagging failed
            patterns = []
            
            for sentence in sentences:
                # Basic sentence pattern analysis
                words = sentence.lower().split()
                if len(words) == 0:
                    continue
                
                # Create simple patterns based on word characteristics
                pattern = []
                for word in words:
                    # Simple word type classification
                    if word.endswith(('ing', 'ed', 'en')):
                        pattern.append('V')  # Verb-like
                    elif word.endswith(('ly')):
                        pattern.append('ADV')  # Adverb-like
                    elif word.endswith(('er', 'est', 'ful', 'less')):
                        pattern.append('ADJ')  # Adjective-like
                    elif word.endswith(('s', 'es')):
                        pattern.append('N')  # Noun-like
                    elif word in ['the', 'a', 'an']:
                        pattern.append('DET')  # Determiner
                    elif word in ['and', 'or', 'but']:
                        pattern.append('CONJ')  # Conjunction
                    elif word in ['in', 'on', 'at', 'by', 'for', 'with']:
                        pattern.append('PREP')  # Preposition
                    else:
                        pattern.append('OTHER')
                
                if len(pattern) >= 2:
                    # Create bigrams
                    bigrams = [f"{pattern[i]}_{pattern[i+1]}" 
                              for i in range(len(pattern)-1)]
                    patterns.extend(bigrams)
                
                if len(pattern) >= 3:
                    # Create trigrams
                    trigrams = [f"{pattern[i]}_{pattern[i+1]}_{pattern[i+2]}" 
                               for i in range(len(pattern)-2)]
                    patterns.extend(trigrams)
            
            if len(patterns) == 0:
                return 0.0
            
            # Compute variety as unique patterns / total patterns
            unique_patterns = len(set(patterns))
            total_patterns = len(patterns)
            
            return unique_patterns / total_patterns if total_patterns > 0 else 0.0
            
        except Exception as e:
            print(f"Error computing POS variety: {str(e)}")
            return 0.0
    
    def compute_metrics(self) -> pd.DataFrame:
        """
        Compute all metrics for the loaded data.
        
        Returns:
            pandas.DataFrame: DataFrame with computed metrics
        """
        print("Computing metrics...")
        
        # Initialize TF-IDF vectorizer
        if self.tfidf_vectorizer is None:
            processed_corpus = [self.preprocess_text(doc) for doc in self.corpus]
            # Adaptive parameters based on corpus size
            n_docs = len(processed_corpus)
            min_df = 1 if n_docs <= 2 else 2
            max_df = 0.95 if n_docs <= 2 else 0.8
            
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                min_df=min_df,
                max_df=max_df
            )
            self.tfidf_vectorizer.fit(processed_corpus)
        
        # Compute metrics for each row
        tfidf_scores = []
        ttr_scores = []
        pos_scores = []
        
        for idx, row in self.data.iterrows():
            print(f"Processing {row['file_id']} ({idx+1}/{len(self.data)})")
            
            # TF-IDF relevance
            tfidf_score = self.compute_tfidf_relevance(row)
            tfidf_scores.append(tfidf_score)
            
            # TTR
            ttr_score = self.compute_ttr(row['sentences'])
            ttr_scores.append(ttr_score)
            
            # POS variety
            pos_score = self.compute_pos_variety(row['sentences'])
            pos_scores.append(pos_score)
        
        # Add metrics to dataframe
        self.data['tfidf_score'] = tfidf_scores
        self.data['ttr_score'] = ttr_scores
        self.data['pos_variety_score'] = pos_scores
        
        print("Metrics computation completed!")
        return self.data
    
    def analyze_by_cefr_level(self) -> pd.DataFrame:
        """
        Analyze metrics grouped by CEFR level and model.
        
        Returns:
            pandas.DataFrame: Summary statistics by group
        """
        print("Analyzing by CEFR level and model...")
        
        # Group by CEFR level and model
        grouped = self.data.groupby(['cefr_level', 'model']).agg({
            'tfidf_score': ['mean', 'std', 'count'],
            'ttr_score': ['mean', 'std'],
            'pos_variety_score': ['mean', 'std']
        }).round(4)
        
        # Flatten column names
        grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
        grouped = grouped.reset_index()
        
        return grouped
    
    def create_comparison_tables(self) -> None:
        """Create and display comparison tables."""
        print("\n" + "="*80)
        print("LLM SENTENCE GENERATION ANALYSIS RESULTS")
        print("="*80)
        
        # Overall summary
        print("\nOVERALL SUMMARY:")
        print("-" * 40)
        overall_stats = self.data.groupby('model').agg({
            'tfidf_score': ['mean', 'std'],
            'ttr_score': ['mean', 'std'],
            'pos_variety_score': ['mean', 'std']
        }).round(4)
        
        for model in ['openai', 'gemini']:
            if model in overall_stats.index:
                print(f"\n{model.upper()} MODEL:")
                print(f"  TF-IDF Relevance: {overall_stats.loc[model, ('tfidf_score', 'mean')]:.4f} ± {overall_stats.loc[model, ('tfidf_score', 'std')]:.4f}")
                print(f"  TTR Diversity:   {overall_stats.loc[model, ('ttr_score', 'mean')]:.4f} ± {overall_stats.loc[model, ('ttr_score', 'std')]:.4f}")
                print(f"  POS Variety:     {overall_stats.loc[model, ('pos_variety_score', 'mean')]:.4f} ± {overall_stats.loc[model, ('pos_variety_score', 'std')]:.4f}")
        
        # Latency and Token Usage Summary (Overall - not broken down by CEFR)
        print("\n\nLATENCY AND TOKEN USAGE (OVERALL):")
        print("-" * 50)
        
        for model in ['openai', 'gemini']:
            model_data = self.data[self.data['model'] == model]
            if len(model_data) == 0:
                continue
            
            print(f"\n{model.upper()} MODEL:")
            
            # Latency statistics
            latency_data = model_data['latency_seconds'].dropna()
            if len(latency_data) > 0:
                print(f"  Latency (seconds):")
                print(f"    Mean:   {latency_data.mean():.4f} ± {latency_data.std():.4f}")
                print(f"    Min:    {latency_data.min():.4f}")
                print(f"    Max:    {latency_data.max():.4f}")
                print(f"    Total:  {latency_data.sum():.2f}")
                print(f"    Count:  {len(latency_data)}")
            
            # Token usage statistics
            input_tokens_data = model_data['input_tokens'].dropna()
            output_tokens_data = model_data['output_tokens'].dropna()
            thinking_tokens_data = model_data['thinking_tokens'].dropna()
            total_tokens_data = model_data['total_tokens'].dropna()
            
            if len(input_tokens_data) > 0:
                print(f"  Token Usage:")
                print(f"    Input Tokens:")
                print(f"      Mean:   {input_tokens_data.mean():.0f} ± {input_tokens_data.std():.0f}")
                print(f"      Total:  {input_tokens_data.sum():,}")
                
            if len(output_tokens_data) > 0:
                print(f"    Output Tokens:")
                print(f"      Mean:   {output_tokens_data.mean():.0f} ± {output_tokens_data.std():.0f}")
                print(f"      Total:  {output_tokens_data.sum():,}")
                
            if len(thinking_tokens_data) > 0 and thinking_tokens_data.sum() > 0:
                print(f"    Thinking Tokens (Gemini only):")
                print(f"      Mean:   {thinking_tokens_data.mean():.0f} ± {thinking_tokens_data.std():.0f}")
                print(f"      Total:  {thinking_tokens_data.sum():,}")
                
            if len(total_tokens_data) > 0:
                print(f"    Total Tokens:")
                print(f"      Mean:   {total_tokens_data.mean():.0f} ± {total_tokens_data.std():.0f}")
                print(f"      Total:  {total_tokens_data.sum():,}")
                print(f"      Count:  {len(total_tokens_data)}")
        
        # Detailed analysis by CEFR level
        print("\n\nDETAILED ANALYSIS BY CEFR LEVEL:")
        print("-" * 60)
        
        grouped_data = self.analyze_by_cefr_level()
        
        # Create comparison table for each CEFR level
        cefr_levels = sorted(self.data['cefr_level'].unique())
        
        for level in cefr_levels:
            print(f"\nCEFR LEVEL {level}:")
            print("-" * 20)
            
            level_data = grouped_data[grouped_data['cefr_level'] == level]
            
            if len(level_data) == 0:
                print("No data available for this level")
                continue
            
            # Create comparison table
            comparison_data = []
            for _, row in level_data.iterrows():
                model = row['model']
                comparison_data.append({
                    'Model': model.upper(),
                    'TF-IDF': f"{row['tfidf_score_mean']:.4f} ± {row['tfidf_score_std']:.4f}",
                    'TTR': f"{row['ttr_score_mean']:.4f} ± {row['ttr_score_std']:.4f}",
                    'POS Variety': f"{row['pos_variety_score_mean']:.4f} ± {row['pos_variety_score_std']:.4f}",
                    'Samples': int(row['tfidf_score_count'])
                })
            
            # Display as table
            if comparison_data:
                comparison_df = pd.DataFrame(comparison_data)
                print(comparison_df.to_string(index=False))
        
        # Statistical comparison
        print("\n\nSTATISTICAL COMPARISON:")
        print("-" * 30)
        
        for level in cefr_levels:
            level_data = self.data[self.data['cefr_level'] == level]
            if len(level_data) == 0:
                continue
                
            openai_data = level_data[level_data['model'] == 'openai']
            gemini_data = level_data[level_data['model'] == 'gemini']
            
            if len(openai_data) > 0 and len(gemini_data) > 0:
                print(f"\nCEFR Level {level} - Model Comparison:")
                
                for metric in ['tfidf_score', 'ttr_score', 'pos_variety_score']:
                    openai_mean = openai_data[metric].mean()
                    gemini_mean = gemini_data[metric].mean()
                    difference = gemini_mean - openai_mean
                    
                    print(f"  {metric.replace('_', ' ').title()}:")
                    print(f"    OpenAI: {openai_mean:.4f}")
                    print(f"    Gemini: {gemini_mean:.4f}")
                    print(f"    Difference (Gemini - OpenAI): {difference:+.4f}")
    
    def save_results(self, output_file: str = 'analysis_results.csv') -> None:
        """
        Save detailed results to CSV file.
        
        Args:
            output_file: Output CSV filename
        """
        # Save detailed results
        self.data.to_csv(output_file, index=False)
        print(f"\nDetailed results saved to: {output_file}")
        
        # Save summary by CEFR level
        summary_file = output_file.replace('.csv', '_summary.csv')
        grouped_data = self.analyze_by_cefr_level()
        grouped_data.to_csv(summary_file, index=False)
        print(f"Summary by CEFR level saved to: {summary_file}")


def main():
    """Main function to run the analysis."""
    import argparse
    import os
    from datetime import datetime
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='LLM Sentence Generation Analysis')
    parser.add_argument('--json-folder', '-j', type=str, 
                       default='../../sentences_gen_results/main_gemini_improved_results',
                       help='Path to JSON results folder')
    parser.add_argument('--output-dir', '-o', type=str, 
                       default='../results/run_2_improved',
                       help='Output directory for results (relative to scripts folder)')
    parser.add_argument('--run-name', '-r', type=str, 
                       default='improved_prompt',
                       help='Name for this analysis run')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate output filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"llm_analysis_results_{args.run_name}.csv")
    summary_file = os.path.join(output_dir, f"llm_analysis_results_{args.run_name}_summary.csv")
    
    print("LLM Sentence Generation Analysis")
    print("=" * 50)
    print(f"JSON Folder: {args.json_folder}")
    print(f"Output Directory: {output_dir}")
    print(f"Output File: {output_file}")
    print(f"Summary File: {summary_file}")
    print()
    
    # Initialize analyzer
    analyzer = LLMAnalyzer(args.json_folder)
    
    # Load data
    data = analyzer.load_json_files()
    
    if len(data) == 0:
        print("No valid data found. Exiting.")
        return
    
    # Compute metrics
    data_with_metrics = analyzer.compute_metrics()
    
    # Create comparison tables
    analyzer.create_comparison_tables()
    
    # Save results (includes both detailed and summary files)
    analyzer.save_results(output_file)
    
    print(f"\nAnalysis completed successfully!")
    print(f"Results saved to: {output_file}")
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
