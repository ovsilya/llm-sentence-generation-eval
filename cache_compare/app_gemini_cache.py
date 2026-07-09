#!/usr/bin/env python3
"""
Gemini Cache Comparison App
Runs Gemini in two configurations on the same dataset and prompt:
  1) Baseline (exactly the same config as in app_comparison.py)
  2) With explicit caching (cache the prompt if supported by SDK)

Results are saved under cache_compare/ with latency comparison.
"""

import os
import time
import json
import csv
import argparse
from typing import Dict, Any, List

import warnings
warnings.filterwarnings("ignore", message=".*deprecated.*")
warnings.filterwarnings("ignore", message=".*ALTS creds ignored.*")

import logging
logging.getLogger('grpc').setLevel(logging.ERROR)

import vertexai
from vertexai.generative_models import GenerativeModel, HarmCategory, HarmBlockThreshold

# Optional Google GenAI (Gemini API) for thinking + caching per public docs
# Thinking: https://ai.google.dev/gemini-api/docs/thinking
# Vertex docs: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking#googlegenaisdk_thinking_budget_with_txt-python_genai_sdk
try:  # pragma: no cover
    from google import genai as google_genai
    from google.genai import types as genai_types
    _GENAI_AVAILABLE = True
except Exception:  # pragma: no cover
    google_genai = None
    genai_types = None
    _GENAI_AVAILABLE = False


def load_env_file():
    env_file = '.env'
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key] = value
        print("✅ Environment variables loaded from .env file")


class GeminiRunner:
    def __init__(self, project_id: str, location: str = "us-central1"):
        self.project_id = project_id
        self.location = location

        self.use_genai = False
        self.genai_client = None
        self.vertex_model = None

        # Prefer GenAI client so we can enable thinking and caching if supported
        if _GENAI_AVAILABLE:
            try:
                self.genai_client = google_genai.Client(vertexai=True, project=project_id, location=location)
                self.use_genai = True
                print("🔧 Gemini: Using Google GenAI client (thinking + explicit caching if supported)")
            except Exception as e:
                print(f"⚠️  GenAI client unavailable ({str(e)}). Falling back to Vertex SDK.")
                vertexai.init(project=project_id, location=location)
                self.vertex_model = GenerativeModel("gemini-2.5-flash")
                print("🔧 Gemini: Using Vertex AI SDK (no explicit caching API)")
        else:
            vertexai.init(project=project_id, location=location)
            self.vertex_model = GenerativeModel("gemini-2.5-flash")
            print("🔧 Gemini: Using Vertex AI SDK (no explicit caching API)")

    def generate_baseline(self, prompt: str) -> Dict[str, Any]:
        start = time.time()
        if self.use_genai and genai_types:
            # Use Vertex-backed model name when client is initialized with vertexai=True
            model_name = "gemini-2.5-flash"
            response = self.genai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    thinking_config=genai_types.ThinkingConfig(thinking_budget=1024),
                    temperature=0.9,
                    top_p=0.8,
                    max_output_tokens=4096,
                    response_mime_type="application/json",
                ),
            )
            text = getattr(response, 'text', '') or ''
        else:
            response = self.vertex_model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.9,
                    "top_p": 0.8,
                    "max_output_tokens": 4096,
                    "top_k": 20,
                    "response_mime_type": "application/json",
                },
                safety_settings={
                    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                }
            )
            text = getattr(response, 'text', '') or ''
        latency = time.time() - start
        return {"raw": text, "latency": latency}

    def extract_static_template(self, template: str) -> str:
        """Extract static instructions, keeping placeholders as-is.
        The cached template will have {placeholders} which will be filled by variable contents."""
        # Keep placeholders as {placeholder} - they'll be conceptually replaced by contents
        # The cached template contains all static instructions + placeholder markers
        return template
    
    def create_prompt_cache(self, template: str):
        """Create an explicit cache for the static prompt template.
        Cache the instructions (with placeholder markers) so they're reused across all lessons.
        Each lesson's variable data will be passed as contents when generating.
        Returns a cache name/handle or None if unsupported.
        """
        if not (self.use_genai and genai_types and hasattr(self.genai_client, 'caches')):
            return None
        try:
            model_name = "gemini-2.5-flash"
            # Extract static template (with placeholder markers instead of variables)
            static_template = self.extract_static_template(template)
            # Cache the static instructions - this will be reused for all lessons
            cache = self.genai_client.caches.create(
                model=model_name,
                config=genai_types.CreateCachedContentConfig(
                    display_name="prompt_template_cache",
                    system_instruction=static_template,  # Cache static instructions only
                    ttl="3600s",  # 1 hour TTL to keep cache alive for entire run
                ),
            )
            return getattr(cache, 'name', None)
        except Exception as e:
            print(f"⚠️  Could not create explicit cache: {e}")
            return None

    def format_variable_data(self, lesson_data: Dict[str, Any]) -> str:
        """Format lesson-specific variables in XML format matching the template structure."""
        
        return f"""<n_sentences>{lesson_data['n_sentences']}</n_sentences>
                    <max_words>{lesson_data['max_words']}</max_words>
                    <topic>{lesson_data['topic']}</topic>
                    <lesson_summary>{lesson_data.get('lesson_summary', '') or ''}</lesson_summary>
                    <cefr_level>{lesson_data.get('cefr_level', '') or ''}</cefr_level>"""
    
    def generate_with_cache(self, prompt: str, cache_name: str | None, lesson_data: Dict[str, Any] = None) -> Dict[str, Any]:
        """Generate with cache. When cache is available:
        - Cached: Static instructions with <placeholders>
        - Contents: Only the variable data (n_sentences, topic, summary, etc.)
        This avoids duplication and maximizes cache benefit.
        """
        start = time.time()
        if self.use_genai and genai_types:
            cfg_kwargs = dict(
                thinking_config=genai_types.ThinkingConfig(thinking_budget=1024),
                temperature=0.9,
                top_p=0.8,
                max_output_tokens=4096,
                response_mime_type="application/json",
            )
            # Attach cache per docs via cached_content (cached static instructions act as prefix)
            if cache_name:
                cfg_kwargs["cached_content"] = cache_name
            cfg = genai_types.GenerateContentConfig(**cfg_kwargs)
            
            # When using cache: pass ONLY variable data as contents
            # The cached static instructions serve as prefix, and variables fill the placeholders
            model_name = "gemini-2.5-flash"
            if cache_name and lesson_data:
                # Pass only variable data - cached template has the instructions
                variable_contents = self.format_variable_data(lesson_data)
                response = self.genai_client.models.generate_content(
                    model=model_name,
                    contents=variable_contents,  # Only variables, not full prompt
                    config=cfg,
                )
            else:
                # Fallback: pass full prompt if no cache or no lesson_data
                response = self.genai_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=cfg,
                )
            text = getattr(response, 'text', '') or ''
            # Check cache usage in metadata (if available)
            if hasattr(response, 'usage_metadata') and cache_name:
                usage = response.usage_metadata
                cached_tokens = getattr(usage, 'cached_content_token_count', 0) or getattr(usage, 'cachedContentTokenCount', 0)
                if cached_tokens > 0:
                    print(f"   ✓ Cache hit: {cached_tokens} cached tokens used")
        else:
            # Vertex SDK does not expose explicit cache control; run baseline again
            response = self.vertex_model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.9,
                    "top_p": 0.8,
                    "max_output_tokens": 4096,
                    "top_k": 20,
                    "response_mime_type": "application/json",
                },
                safety_settings={
                    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                }
            )
            text = getattr(response, 'text', '') or ''
        latency = time.time() - start
        return {"raw": text, "latency": latency}


def load_dataset(csv_path: str, limit: int) -> List[Dict[str, Any]]:
    data = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=';')
        for i, row in enumerate(reader):
            if not row.get('topic') or row['topic'].strip() == '':
                continue
            item = {
                'bucket': row.get('bucket', ''),
                'cefr_level': row.get('cefr_level', ''),
                'idx': row.get('idx', ''),
                'lesson_summary': row.get('lesson_summary', '') or '',
                'max_words': int(row.get('max_words', 13)),
                'n_sentences': int(row.get('n_sentences', 20)),
                'topic': row['topic']
            }
            data.append(item)
            if len(data) >= limit:
                break
    return data


def load_prompt(prompt_file: str) -> str:
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read()


def create_prompt_text(template: str, lesson: Dict[str, Any]) -> str:
    prompt = template.replace('{n_sentences}', str(lesson['n_sentences']))
    prompt = prompt.replace('{max_words}', str(lesson['max_words']))
    prompt = prompt.replace('{topic}', lesson['topic'])
    prompt = prompt.replace('{lesson_summary}', lesson.get('lesson_summary', '') or '')
    prompt = prompt.replace('{cefr_level}', lesson.get('cefr_level', '') or '')
    return prompt


def save_result(base_dir: str, mode: str, index: int, lesson: Dict[str, Any], raw_text: str, latency: float):
    os.makedirs(os.path.join(base_dir, mode), exist_ok=True)
    out = {
        'lesson_data': lesson,
        'generation_result': {
            'success': bool(raw_text.strip()),
            'sentences': [],
            'raw_response': raw_text,
            'error': None if raw_text.strip() else 'empty response',
            'model': f'gemini_{mode}',
            'latency_seconds': latency,
        }
    }
    path = os.path.join(base_dir, mode, f'{mode}_result_{index:03d}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


def main():
    load_env_file()

    parser = argparse.ArgumentParser(description='Gemini cache comparison runner')
    parser.add_argument('--samples', '-n', type=int, default=10, help='Number of dataset rows to process')
    parser.add_argument('--dataset', '-d', type=str, default='sample_data/dataset_sample.csv', help='Path to dataset CSV')
    parser.add_argument('--prompt', '-p', type=str, default='prompts/gemini_improved_v4.txt', help='Gemini prompt file')
    parser.add_argument('--location', type=str, default='us-central1')
    args = parser.parse_args()

    project_id = os.getenv('GOOGLE_CLOUD_PROJECT')
    if not project_id:
        print('ERROR: GOOGLE_CLOUD_PROJECT not set')
        return

    # Prepare output folder
    run_dir = os.path.join('cache_compare', f'run_{int(time.time())}')
    os.makedirs(run_dir, exist_ok=True)

    # Init runner
    runner = GeminiRunner(project_id, args.location)

    # Load data and prompt
    dataset = load_dataset(args.dataset, args.samples)
    template = load_prompt(args.prompt)

    baseline_latencies = []
    cached_latencies = []

    # Create explicit cache (prompt-level) if supported
    cache_name = None
    try:
        cache_name = runner.create_prompt_cache(template)
        if cache_name:
            print(f"🧠 Created explicit cache: {cache_name}")
        else:
            print("ℹ️  Explicit cache not available; proceeding without cache attach")
    except Exception as e:
        print(f"⚠️  Cache creation failed: {e}")

    for i, lesson in enumerate(dataset):
        print(f"\n--- {i+1}/{len(dataset)} {lesson['topic']} | CEFR {lesson.get('cefr_level','')} ---")
        prompt = create_prompt_text(template, lesson)

        # Baseline
        base_res = runner.generate_baseline(prompt)
        baseline_latencies.append(base_res['latency'])
        save_result(run_dir, 'baseline', i, lesson, base_res['raw'], base_res['latency'])
        print(f"Baseline latency: {base_res['latency']:.2f}s")

        # Cached
        cache_res = runner.generate_with_cache(prompt, cache_name, lesson_data=lesson)
        cached_latencies.append(cache_res['latency'])
        save_result(run_dir, 'cached', i, lesson, cache_res['raw'], cache_res['latency'])
        print(f"Cached latency:   {cache_res['latency']:.2f}s")

        # Small pause to be polite with quotas
        time.sleep(2)

    # Save summary CSV
    import pandas as pd
    rows = []
    for i in range(len(dataset)):
        rows.append({
            'index': i,
            'baseline_latency_s': baseline_latencies[i] if i < len(baseline_latencies) else None,
            'cached_latency_s': cached_latencies[i] if i < len(cached_latencies) else None,
            'improvement_s': (baseline_latencies[i] - cached_latencies[i]) if i < len(baseline_latencies) and i < len(cached_latencies) else None,
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, 'latency_compare.csv'), index=False)

    # Cleanup: Delete cache after run
    if cache_name and hasattr(runner.genai_client, 'caches'):
        try:
            runner.genai_client.caches.delete(cache_name)
            print(f"🧹 Cleaned up cache: {cache_name}")
        except Exception as e:
            print(f"⚠️  Could not delete cache: {e}")

    print(f"\n📁 Results saved to {run_dir}")
    print("\n💡 Note: Cache effectiveness may be limited in this use case because:")
    print("   - Each lesson has different topic/summary, so contents differ")
    print("   - Cache benefits large repeated content (like documents/videos)")
    print("   - Check cached_content_token_count in usage_metadata for cache hits")


if __name__ == '__main__':
    main()


