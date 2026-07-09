"""Status reporting during evaluation"""
from typing import Dict


def report_generation_status(gemini_result: Dict, openai_result: Dict, 
                            gemini_stats: Dict, openai_stats: Dict):
    """Report generation status with latency and token information"""
    if gemini_result['success']:
        latency = gemini_result.get('latency_seconds', 0)
        token_usage = gemini_result.get('token_usage', {})
        input_tokens = token_usage.get('input_tokens', 'N/A')
        output_tokens = token_usage.get('output_tokens', 'N/A')
        thinking_tokens = token_usage.get('thinking_tokens', 'N/A')
        total_tokens = token_usage.get('total_tokens', 'N/A')
        
        token_info = f"Tokens: in={input_tokens}, out={output_tokens}"
        if thinking_tokens and thinking_tokens != 'N/A':
            token_info += f", thinking={thinking_tokens}"
        token_info += f", total={total_tokens}"
        
        print(f"✅ Gemini: Success ({len(gemini_result['sentences'])} sentences) - {latency:.2f}s (avg: {gemini_stats['avg_latency']:.2f}s) | {token_info}")
    else:
        error_msg = gemini_result.get('error', 'Unknown error')
        token_usage = gemini_result.get('token_usage', {})
        total_tokens = token_usage.get('total_tokens', 'N/A')
        if 'MAX_TOKENS' in error_msg:
            print(f"❌ Gemini: Failed - Token limit exceeded (total tokens: {total_tokens})")
        elif 'safety filters' in error_msg.lower():
            print(f"❌ Gemini: Failed - Content blocked by safety filters (total tokens: {total_tokens})")
        elif 'JSON decode error' in error_msg:
            print(f"❌ Gemini: Failed - Invalid JSON response (total tokens: {total_tokens})")
        else:
            print(f"❌ Gemini: Failed - {error_msg[:50]}... (total tokens: {total_tokens})")
    
    if openai_result['success']:
        latency = openai_result.get('latency_seconds', 0)
        token_usage = openai_result.get('token_usage', {})
        input_tokens = token_usage.get('input_tokens', 'N/A')
        output_tokens = token_usage.get('output_tokens', 'N/A')
        total_tokens = token_usage.get('total_tokens', 'N/A')
        
        token_info = f"Tokens: in={input_tokens}, out={output_tokens}, total={total_tokens}"
        print(f"✅ OpenAI: Success ({len(openai_result['sentences'])} sentences) - {latency:.2f}s (avg: {openai_stats['avg_latency']:.2f}s) | {token_info}")
    else:
        error_msg = openai_result.get('error', 'Unknown error')
        token_usage = openai_result.get('token_usage', {})
        total_tokens = token_usage.get('total_tokens', 'N/A')
        print(f"❌ OpenAI: Failed - {error_msg[:50]}... (total tokens: {total_tokens})")

