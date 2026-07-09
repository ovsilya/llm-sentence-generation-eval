"""JSON utility functions"""
def fix_truncated_json(json_text: str) -> str:
    """Attempt to fix truncated JSON responses"""
    json_text = json_text.strip()
    
    # If it doesn't start with {, try to find it
    if not json_text.startswith('{'):
        start_idx = json_text.find('{')
        if start_idx != -1:
            json_text = json_text[start_idx:]
    
    # If it doesn't end with }, try to close it properly
    if not json_text.endswith('}'):
        # Count open braces
        open_braces = json_text.count('{')
        close_braces = json_text.count('}')
        
        # If we have unclosed braces, try to close them
        if open_braces > close_braces:
            # Find the last complete sentence
            last_complete_sentence = json_text.rfind('",')
            if last_complete_sentence != -1:
                # Truncate at the last complete sentence and close properly
                json_text = json_text[:last_complete_sentence + 1]
                json_text += ']'
                json_text += '}' * (open_braces - close_braces)
            else:
                # Just close the braces
                json_text += '}' * (open_braces - close_braces)
    
    return json_text

