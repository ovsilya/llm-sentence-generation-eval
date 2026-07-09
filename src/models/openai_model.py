"""OpenAI Model implementation for sentence generation"""
import json
import time
from typing import Dict, Any
from openai import OpenAI

# Import utilities - handle both relative and absolute imports
try:
    from utils.prompt_loader import create_prompt
except ImportError:
    from ..utils.prompt_loader import create_prompt


class OpenAIModel:
    def __init__(self, api_key: str):
        """Initialize the OpenAI model with API key"""
        self.client = OpenAI(api_key=api_key)
        self.last_request_time = 0
        self.min_request_interval = 1.0  # Minimum 1 second between requests
        
        # Latency tracking
        self.latency_stats = {
            'calls': 0,
            'total_time': 0,
            'avg_latency': 0,
            'min_latency': float('inf'),
            'max_latency': 0
        }
        
    def generate_sentences(self, lesson_data: Dict, prompt_template: str) -> Dict[str, Any]:
        """Generate sentences using OpenAI model with rate limiting"""
        prompt = create_prompt(lesson_data, prompt_template)
        
        # Rate limiting: ensure minimum time between requests
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            print(f"⏳ OpenAI rate limiting: waiting {sleep_time:.1f}s...")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
        
        max_retries = 3
        base_delay = 5  # seconds
        
        for attempt in range(max_retries):
            try:
                # Measure API call latency
                api_start_time = time.time()
                
                # Generate content using OpenAI
                response = self.client.chat.completions.create(
                    model="gpt-4.1",
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.9,
                    max_tokens=4096,  # Increased to match Gemini limit
                    top_p=1
                )
                
                # Calculate API latency
                api_latency = time.time() - api_start_time
                
                # Extract token usage from response
                token_usage = {
                    'input_tokens': None,
                    'output_tokens': None,
                    'total_tokens': None
                }
                
                # Get token counts from response.usage
                if hasattr(response, 'usage') and response.usage:
                    token_usage['input_tokens'] = getattr(response.usage, 'prompt_tokens', None)
                    token_usage['output_tokens'] = getattr(response.usage, 'completion_tokens', None)
                    token_usage['total_tokens'] = getattr(response.usage, 'total_tokens', None)
                
                # Parse JSON response
                response_text = response.choices[0].message.content.strip()
                if response_text.startswith('```json'):
                    response_text = response_text[7:]
                if response_text.endswith('```'):
                    response_text = response_text[:-3]
                
                result = json.loads(response_text)
                
                # Update latency statistics
                self.update_latency_stats(api_latency)
                
                return {
                    'success': True,
                    'sentences': result.get('sentences', []),
                    'raw_response': response_text,
                    'error': None,
                    'model': 'openai',
                    'latency_seconds': api_latency,
                    'token_usage': token_usage
                }
                
            except json.JSONDecodeError as e:
                token_usage_empty = self._empty_token_usage()
                # Try to get token usage from response if available
                if 'response' in locals() and hasattr(response, 'usage') and response.usage:
                    token_usage_empty['input_tokens'] = getattr(response.usage, 'prompt_tokens', None)
                    token_usage_empty['output_tokens'] = getattr(response.usage, 'completion_tokens', None)
                    token_usage_empty['total_tokens'] = getattr(response.usage, 'total_tokens', None)
                
                return {
                    'success': False,
                    'sentences': [],
                    'raw_response': response.choices[0].message.content if 'response' in locals() else '',
                    'error': f"JSON decode error: {str(e)}",
                    'model': 'openai',
                    'token_usage': token_usage_empty,
                    'latency_seconds': time.time() - api_start_time if 'api_start_time' in locals() else None
                }
            except Exception as e:
                error_str = str(e)
                token_usage_empty = self._empty_token_usage()
                
                # Handle rate limit errors
                if "rate_limit" in error_str.lower() or "429" in error_str:
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)  # Exponential backoff
                        print(f"WARNING: OpenAI rate limit, retrying in {delay}s (attempt {attempt + 1}/{max_retries})")
                        time.sleep(delay)
                        continue
                    else:
                        return {
                            'success': False,
                            'sentences': [],
                            'raw_response': '',
                            'error': f"Rate limit exceeded after {max_retries} retries: {error_str}",
                            'model': 'openai',
                            'token_usage': token_usage_empty,
                            'latency_seconds': time.time() - api_start_time if 'api_start_time' in locals() else None
                        }
                else:
                    return {
                        'success': False,
                        'sentences': [],
                        'raw_response': '',
                        'error': f"Generation error: {error_str}",
                        'model': 'openai',
                        'token_usage': token_usage_empty,
                        'latency_seconds': time.time() - api_start_time if 'api_start_time' in locals() else None
                    }
        
        token_usage_empty = self._empty_token_usage()
        return {
            'success': False,
            'sentences': [],
            'raw_response': '',
            'error': "Max retries exceeded",
            'model': 'openai',
            'token_usage': token_usage_empty,
            'latency_seconds': None
        }
    
    def _empty_token_usage(self) -> Dict[str, Any]:
        """Helper to create empty token usage dict"""
        return {
            'input_tokens': None,
            'output_tokens': None,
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

