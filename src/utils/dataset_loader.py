"""Dataset loading utilities"""
import csv
from typing import Dict, List


def load_dataset(csv_path: str, limit: int = 3) -> List[Dict]:
    """Load dataset from CSV file, filtering out incomplete rows"""
    dataset = []
    skipped_count = 0
    
    with open(csv_path, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file, delimiter=';')
        for i, row in enumerate(reader):
            # Check for other critical missing fields
            if not row['topic'] or row['topic'].strip() == '':
                skipped_count += 1
                print(f"⚠️  Skipping row {i+1}: Missing topic (idx: {row['idx']})")
                continue
            
            # Add rows (handling missing lesson_summary gracefully)
            dataset.append({
                'bucket': row['bucket'],
                'cefr_level': row['cefr_level'],
                'idx': row['idx'],
                'lesson_summary': row.get('lesson_summary', '') or '',
                'max_words': int(row['max_words']),
                'n_sentences': int(row['n_sentences']),
                'topic': row['topic']
            })
            
            # Stop when we have enough complete entries
            if len(dataset) >= limit:
                break
    
    if skipped_count > 0:
        print(f"📊 Filtered out {skipped_count} rows with missing topic")
    print(f"📊 Loaded {len(dataset)} entries (including rows with missing lesson_summary)")
    
    return dataset

