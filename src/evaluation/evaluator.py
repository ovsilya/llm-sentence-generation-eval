"""Evaluation script loading and execution"""
import sys
import os
from typing import Dict, Any, List


def load_evaluation_scripts():
    """Load the existing evaluation scripts"""
    # Add the eval_scripts_original directory to Python path
    eval_scripts_path = os.path.join(os.getcwd(), 'eval_scripts_original')
    if eval_scripts_path not in sys.path:
        sys.path.insert(0, eval_scripts_path)
    
    # Import all evaluation functions using direct file imports
    import is_correct_structure
    import is_correct_structure_wo_count
    import sentences_length_correct
    import sentences_length_share
    import repetitiveness
    
    eval_structure = is_correct_structure.perform_eval
    eval_structure_wo_count = is_correct_structure_wo_count.perform_eval
    eval_length_correct = sentences_length_correct.perform_eval
    eval_length_share = sentences_length_share.perform_eval
    eval_repetitiveness = repetitiveness.perform_eval
    
    return {
        'structure': eval_structure,
        'structure_wo_count': eval_structure_wo_count,
        'length_correct': eval_length_correct,
        'length_share': eval_length_share,
        'repetitiveness': eval_repetitiveness
    }


def run_evaluations(result: Dict[str, Any], lesson_data: Dict, eval_scripts: Dict) -> Dict[str, Any]:
    """Run all evaluations on a result"""
    evaluations = {}
    
    if result.get('success', False):
        run_data = {
            'inputs': lesson_data,
            'outputs': {'sentences': result.get('sentences', [])}
        }
        for eval_name, eval_func in eval_scripts.items():
            try:
                result_eval = eval_func(run_data, None)
                evaluations[eval_name] = result_eval
            except Exception as e:
                evaluations[eval_name] = {"error": str(e)}
    
    return evaluations

