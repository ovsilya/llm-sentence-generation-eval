"""Gemini Model implementation for sentence generation"""
import json
import time
import warnings
from typing import Dict, Any

# Suppress various warnings
warnings.filterwarnings("ignore", category=UserWarning, module="vertexai")
warnings.filterwarnings("ignore", message=".*deprecated.*")
warnings.filterwarnings("ignore", message=".*ALTS creds ignored.*")

# Suppress ALTS warnings via environment variable
import os
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GLOG_minloglevel'] = '3'
os.environ['GRPC_TRACE'] = ''

# Additional suppression for gRPC warnings
import logging
logging.getLogger('grpc').setLevel(logging.ERROR)

from google.cloud import aiplatform
import vertexai
from vertexai.generative_models import GenerativeModel, HarmCategory, HarmBlockThreshold

# Optional: Google GenAI (Gemini API) for thinking_config support
try:
    from google import genai as google_genai
    from google.genai import types as genai_types
    _GENAI_AVAILABLE = True
except Exception:
    google_genai = None
    genai_types = None
    _GENAI_AVAILABLE = False

# Import utilities - handle both relative and absolute imports
try:
    from utils.prompt_loader import create_prompt
    from utils.json_utils import fix_truncated_json
except ImportError:
    from ..utils.prompt_loader import create_prompt
    from ..utils.json_utils import fix_truncated_json


class GeminiModel:
    def __init__(self, project_id: str, location: str = "us-central1"):
        """Initialize the Gemini model with GCP credentials"""
        self.project_id = project_id
        self.location = location
        self.last_request_time = 0
        self.min_request_interval = 2.0  # Increased to 2 seconds for better performance
        
        # Latency tracking
        self.latency_stats = {
            'calls': 0,
            'total_time': 0,
            'avg_latency': 0,
            'min_latency': float('inf'),
            'max_latency': 0
        }
        
        # Prefer Google GenAI client when available to support thinking_config
        if _GENAI_AVAILABLE:
            try:
                self.genai_client = google_genai.Client(vertexai=True, project=project_id, location=location)
                self.use_genai = True
                self.model = None
                print("🔧 Gemini: Using Google GenAI client with thinking_config (budget=1024)")
            except Exception as e:
                print(f"⚠️  Gemini GenAI client unavailable ({str(e)}). Falling back to Vertex SDK.")
                self.use_genai = False
                vertexai.init(project=project_id, location=location)
                self.model = GenerativeModel("gemini-2.5-flash")
                print("🔧 Gemini: Using Vertex AI SDK (no thinking_config)")
        else:
            self.use_genai = False
            # Initialize Vertex AI
            vertexai.init(project=project_id, location=location)
            # Initialize Gemini model
            self.model = GenerativeModel("gemini-2.5-flash")
            print("🔧 Gemini: Using Vertex AI SDK (no thinking_config)")
        
    def generate_sentences(self, lesson_data: Dict, prompt_template: str) -> Dict[str, Any]:
        """Generate sentences using Gemini model with rate limiting"""
        prompt = create_prompt(lesson_data, prompt_template)
        
        # Count input tokens before the call (if count_tokens method is available)
        input_token_count_before = None
        if self.use_genai and genai_types:
            try:
                if hasattr(self.genai_client, 'models') and hasattr(self.genai_client.models, 'count_tokens'):
                    token_count_response = self.genai_client.models.count_tokens(
                        model="gemini-2.5-flash",
                        contents=prompt
                    )
                    if hasattr(token_count_response, 'total_tokens'):
                        input_token_count_before = token_count_response.total_tokens
            except Exception:
                pass  # If count_tokens fails, we'll rely on usage_metadata
        
        # Rate limiting: ensure minimum time between requests
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            print(f"⏳ Gemini rate limiting: waiting {sleep_time:.1f}s (optimized for performance)...")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
        
        max_retries = 3
        base_delay = 5  # seconds
        
        for attempt in range(max_retries):
            try:
                # Measure API call latency
                api_start_time = time.time()
                
                # Generate content using Gemini (GenAI SDK if available, else Vertex SDK)
                if self.use_genai and genai_types:
                    response = self.genai_client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt,
                        config=genai_types.GenerateContentConfig(
                            thinking_config=genai_types.ThinkingConfig(thinking_budget=1024),
                            temperature=0.9,
                            top_p=0.8,
                            max_output_tokens=4096,
                            response_mime_type="application/json",
                        ),
                    )
                else:
                    response = self.model.generate_content(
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
                            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
                        }
                    )
                
                # Calculate API latency
                api_latency = time.time() - api_start_time
                
                # Extract token usage from response
                token_usage = {
                    'input_tokens': None,
                    'output_tokens': None,
                    'thinking_tokens': None,
                    'total_tokens': None
                }
                
                # Get token counts from usage_metadata
                if hasattr(response, 'usage_metadata'):
                    usage = response.usage_metadata
                    token_usage['input_tokens'] = getattr(usage, 'prompt_token_count', None) or getattr(usage, 'promptTokenCount', None)
                    token_usage['output_tokens'] = getattr(usage, 'candidates_token_count', None) or getattr(usage, 'candidatesTokenCount', None)
                    token_usage['thinking_tokens'] = getattr(usage, 'thinking_token_count', None) or getattr(usage, 'thinkingTokenCount', None) or getattr(usage, 'thoughts_token_count', None) or getattr(usage, 'thoughtsTokenCount', None)
                    token_usage['total_tokens'] = getattr(usage, 'total_token_count', None) or getattr(usage, 'totalTokenCount', None)
                
                # Fallback to count_tokens if usage_metadata is not available
                if token_usage['input_tokens'] is None and input_token_count_before is not None:
                    token_usage['input_tokens'] = input_token_count_before
                
                # Parse JSON response with better error handling
                response_text = response.text.strip()
                if response_text.startswith('```json'):
                    response_text = response_text[7:]
                if response_text.endswith('```'):
                    response_text = response_text[:-3]
                
                # Handle truncated JSON responses
                try:
                    result = json.loads(response_text)
                except json.JSONDecodeError as e:
                    if 'Unterminated string' in str(e) or 'Expecting value' in str(e):
                        fixed_text = fix_truncated_json(response_text)
                        try:
                            result = json.loads(fixed_text)
                        except json.JSONDecodeError:
                            print(f"❌ Gemini failed: Invalid JSON response - {str(e)}")
                            return self._create_error_response(response_text, str(e), token_usage, api_latency)
                    else:
                        print(f"❌ Gemini failed: Invalid JSON response - {str(e)}")
                        return self._create_error_response(response_text, str(e), token_usage, api_latency)
                
                # Update latency statistics
                self.update_latency_stats(api_latency)
                
                return {
                    'success': True,
                    'sentences': result.get('sentences', []),
                    'raw_response': response_text,
                    'error': None,
                    'model': 'gemini',
                    'latency_seconds': api_latency,
                    'token_usage': token_usage
                }
                
            except json.JSONDecodeError as e:
                print(f"❌ Gemini failed: Invalid JSON response - {str(e)}")
                token_usage_empty = self._empty_token_usage()
                return {
                    'success': False,
                    'sentences': [],
                    'raw_response': response.text if 'response' in locals() else '',
                    'error': f"JSON decode error: {str(e)}",
                    'model': 'gemini',
                    'token_usage': token_usage_empty,
                    'latency_seconds': time.time() - api_start_time if 'api_start_time' in locals() else None
                }
            except Exception as e:
                error_str = str(e)
                token_usage_empty = self._empty_token_usage()
                
                # Handle quota exceeded errors
                if "429" in error_str and "Quota exceeded" in error_str:
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)  # Exponential backoff
                        print(f"⚠️  Gemini quota exceeded, retrying in {delay}s (attempt {attempt + 1}/{max_retries})")
                        time.sleep(delay)
                        continue
                    else:
                        return {
                            'success': False,
                            'sentences': [],
                            'raw_response': '',
                            'error': f"Quota exceeded after {max_retries} retries: {error_str}",
                            'model': 'gemini',
                            'token_usage': token_usage_empty,
                            'latency_seconds': time.time() - api_start_time if 'api_start_time' in locals() else None
                        }
                else:
                    # Enhanced error logging
                    if "MAX_TOKENS" in error_str:
                        print(f"❌ Gemini failed: Token limit exceeded (MAX_TOKENS)")
                    elif "safety filters" in error_str.lower():
                        print(f"❌ Gemini failed: Content blocked by safety filters")
                    elif "Cannot get the response text" in error_str:
                        print(f"❌ Gemini failed: No response text generated")
                    else:
                        print(f"❌ Gemini failed: {error_str[:100]}...")
                    
                    return {
                        'success': False,
                        'sentences': [],
                        'raw_response': '',
                        'error': f"Generation error: {error_str}",
                        'model': 'gemini',
                        'token_usage': token_usage_empty,
                        'latency_seconds': time.time() - api_start_time if 'api_start_time' in locals() else None
                    }
        
        token_usage_empty = self._empty_token_usage()
        return {
            'success': False,
            'sentences': [],
            'raw_response': '',
            'error': "Max retries exceeded",
            'model': 'gemini',
            'token_usage': token_usage_empty,
            'latency_seconds': None
        }
    
    def _create_error_response(self, response_text: str, error_msg: str, token_usage: Dict, latency: float) -> Dict[str, Any]:
        """Helper to create error response"""
        return {
            'success': False,
            'sentences': [],
            'raw_response': response_text,
            'error': f"JSON decode error: {error_msg}",
            'model': 'gemini',
            'token_usage': token_usage,
            'latency_seconds': latency
        }
    
    def _empty_token_usage(self) -> Dict[str, Any]:
        """Helper to create empty token usage dict"""
        return {
            'input_tokens': None,
            'output_tokens': None,
            'thinking_tokens': None,
            'total_tokens': None
        }
    
    def update_latency_stats(self, latency: float):
        """Update latency statistics for monitoring"""
        self.latency_stats['calls'] += 1
        self.latency_stats['total_time'] += latency
        self.latency_stats['avg_latency'] = self.latency_stats['total_time'] / self.latency_stats['calls']
        self.latency_stats['min_latency'] = min(self.latency_stats['min_latency'], latency)
        self.latency_stats['max_latency'] = max(self.latency_stats['max_latency'], latency)
    
    def get_latency_stats(self):
        """Get current latency statistics"""
        return self.latency_stats.copy()

