#!/usr/bin/env python3
"""
Helper script to run LLM analysis with predefined configurations
"""

import subprocess
import sys
import os
from pathlib import Path

def run_analysis(json_folder, output_dir, run_name, description=""):
    """Run analysis with specified parameters"""
    print(f"Running analysis: {run_name}")
    if description:
        print(f"Description: {description}")
    print("-" * 50)
    
    # Change to scripts directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)
    
    # Run the analysis
    cmd = [
        sys.executable, "llm_analysis.py",
        "--json-folder", json_folder,
        "--output-dir", output_dir,
        "--run-name", run_name
    ]
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ Analysis completed successfully!")
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("❌ Analysis failed!")
        print(f"Error: {e.stderr}")
        return False

def main():
    """Main function with predefined analysis configurations"""
    print("LLM Analysis Runner")
    print("=" * 50)
    
    # Define analysis configurations
    analyses = [
        {
            "name": "original_prompt",
            "description": "Original Gemini prompt analysis",
                "json_folder": "../../sentences_gen_results/main_gemini_original_results",
            "output_dir": "../results/run_1_original"
        },
        {
            "name": "improved_prompt", 
            "description": "Improved Gemini prompt analysis",
                "json_folder": "../../sentences_gen_results/main_gemini_improved_results",
            "output_dir": "../results/run_2_improved"
        }
    ]
    
    if len(sys.argv) > 1:
        # Run specific analysis by name
        analysis_name = sys.argv[1]
        analysis = next((a for a in analyses if a["name"] == analysis_name), None)
        
        if analysis:
            success = run_analysis(
                analysis["json_folder"],
                analysis["output_dir"], 
                analysis["name"],
                analysis["description"]
            )
            sys.exit(0 if success else 1)
        else:
            print(f"❌ Unknown analysis: {analysis_name}")
            print("Available analyses:")
            for a in analyses:
                print(f"  - {a['name']}: {a['description']}")
            sys.exit(1)
    else:
        # Run all analyses
        print("Running all analyses...")
        print()
        
        for analysis in analyses:
            success = run_analysis(
                analysis["json_folder"],
                analysis["output_dir"],
                analysis["name"], 
                analysis["description"]
            )
            
            if not success:
                print(f"❌ Failed to run {analysis['name']}")
                break
                
            print()

if __name__ == "__main__":
    main()
