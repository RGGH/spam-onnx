import re

def simple_tokenizer(text):
    return re.findall(r'\b\w+\b', text.lower())

