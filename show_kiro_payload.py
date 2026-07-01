#!/usr/bin/env python3
"""
Example script to show what build_kiro_payload returns for output_config.effort
"""

import json
from kiro.models_anthropic import AnthropicMessagesRequest
from kiro.converters_anthropic import anthropic_to_kiro

# Example request with output_config.effort
request = AnthropicMessagesRequest(
    model="claude-sonnet-4-6", 
    max_tokens=4096,
    messages=[
        {"role": "user", "content": "What is 2+2? Please show your reasoning."}
    ],
    output_config={"effort": "medium"}
)

# Convert to Kiro payload
kiro_payload = anthropic_to_kiro(
    request=request,
    conversation_id="conv_12345",
    profile_arn="arn:aws:codewhisperer:us-east-1:123456789012:profile/example"
)

# Pretty print the payload
print("=== Kiro API Payload ===")
print(json.dumps(kiro_payload, indent=2, ensure_ascii=False))
print()

# Show the current message content with thinking tags
current_content = kiro_payload["conversationState"]["currentMessage"]["userInputMessage"]["content"]
print("=== Current Message Content (with thinking tags) ===")
print(repr(current_content))
print()
print("Formatted:")
print(current_content)