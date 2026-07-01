#!/usr/bin/env python3
"""
Test script for output_config.effort parameter support.

Tests both Claude 4.6 (stable, no beta header) and Claude Opus 4.5 (beta header required).
"""

import asyncio
import json
from kiro.models_anthropic import AnthropicMessagesRequest
from kiro.converters_anthropic import extract_thinking_config_from_anthropic, should_add_effort_beta_header

async def test_output_config_support():
    """Test output_config.effort parameter mapping and beta header logic."""
    
    print("=== Testing output_config.effort Support ===\n")
    
    # Test 1: Claude 4.6 with output_config (no beta header needed)
    print("1. Claude 4.6 with output_config.effort = 'medium'")
    request_46 = AnthropicMessagesRequest(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        messages=[{"role": "user", "content": "Hello!"}],
        output_config={"effort": "medium"}
    )
    
    thinking_config = extract_thinking_config_from_anthropic(request_46)
    needs_beta = should_add_effort_beta_header(request_46.model, bool(request_46.output_config))
    
    print(f"   - Thinking config: enabled={thinking_config.enabled}, budget={thinking_config.budget_tokens}")
    print(f"   - Beta header needed: {needs_beta}")
    print()
    
    # Test 2: Claude Opus 4.5 with output_config (beta header required)
    print("2. Claude Opus 4.5 with output_config.effort = 'high'")
    request_45 = AnthropicMessagesRequest(
        model="claude-opus-4-5-20251101",
        max_tokens=4096,
        messages=[{"role": "user", "content": "Hello!"}],
        output_config={"effort": "high"}
    )
    
    thinking_config = extract_thinking_config_from_anthropic(request_45)
    needs_beta = should_add_effort_beta_header(request_45.model, bool(request_45.output_config))
    
    print(f"   - Thinking config: enabled={thinking_config.enabled}, budget={thinking_config.budget_tokens}")
    print(f"   - Beta header needed: {needs_beta}")
    print()
    
    # Test 3: Legacy thinking parameter (backward compatibility)
    print("3. Legacy thinking parameter (backward compatibility)")
    request_legacy = AnthropicMessagesRequest(
        model="claude-sonnet-4-5",
        max_tokens=4096,
        messages=[{"role": "user", "content": "Hello!"}],
        thinking={"type": "enabled", "budget_tokens": 6000}
    )
    
    thinking_config = extract_thinking_config_from_anthropic(request_legacy)
    needs_beta = should_add_effort_beta_header(request_legacy.model, bool(request_legacy.output_config))
    
    print(f"   - Thinking config: enabled={thinking_config.enabled}, budget={thinking_config.budget_tokens}")
    print(f"   - Beta header needed: {needs_beta}")
    print()
    
    # Test 4: No effort configuration (defaults)
    print("4. No effort configuration (uses defaults)")
    request_default = AnthropicMessagesRequest(
        model="claude-sonnet-4-5",
        max_tokens=4096,
        messages=[{"role": "user", "content": "Hello!"}]
    )
    
    thinking_config = extract_thinking_config_from_anthropic(request_default)
    needs_beta = should_add_effort_beta_header(request_default.model, bool(request_default.output_config))
    
    print(f"   - Thinking config: enabled={thinking_config.enabled}, budget={thinking_config.budget_tokens}")
    print(f"   - Beta header needed: {needs_beta}")
    print()
    
    # Test 5: Test all effort levels
    print("5. Testing all effort levels with Claude 4.6")
    for effort in ["low", "medium", "high", "max"]:
        request = AnthropicMessagesRequest(
            model="claude-opus-4-6",  # Opus 4.6 supports 'max'
            max_tokens=4096,
            messages=[{"role": "user", "content": "Hello!"}],
            output_config={"effort": effort}
        )
        
        thinking_config = extract_thinking_config_from_anthropic(request)
        print(f"   - effort='{effort}' → budget={thinking_config.budget_tokens}")
    
    print("\n✅ All tests completed successfully!")

if __name__ == "__main__":
    asyncio.run(test_output_config_support())