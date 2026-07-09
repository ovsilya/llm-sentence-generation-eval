"""Prompt loading and creation utilities"""
from typing import Dict


def load_prompt_template(prompt_file: str = "prompts/main_prompt.txt") -> str:
    """Load the prompt template from file"""
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Prompt file '{prompt_file}' not found. Please ensure the prompt file exists.")
    except Exception as e:
        raise Exception(f"Error reading prompt file: {str(e)}")


def create_prompt(lesson_data: Dict, prompt_template: str) -> str:
    """Create the prompt for sentence generation using the template"""
    # Replace placeholders in the template using safe formatting
    prompt = prompt_template.replace('{n_sentences}', str(lesson_data['n_sentences']))
    prompt = prompt.replace('{max_words}', str(lesson_data['max_words']))
    prompt = prompt.replace('{topic}', lesson_data['topic'])
    # Handle missing lesson_summary gracefully
    lesson_summary = lesson_data.get('lesson_summary', '') or ''
    prompt = prompt.replace('{lesson_summary}', lesson_summary)
    prompt = prompt.replace('{cefr_level}', lesson_data['cefr_level'])
    
    return prompt

