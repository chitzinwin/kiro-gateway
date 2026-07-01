#!/bin/bash
set -e

cd vscode-kiro-gateway-extension

echo "🔨 Compiling TypeScript..."
npm run compile

echo "📦 Packaging extension..."
rm -f *.vsix
vsce package

echo "✅ Extension ready: $(ls *.vsix)"
echo ""
echo "To install:"
echo "1. Ctrl+Shift+P → Extensions: Install from VSIX..."
echo "2. Select: $(pwd)/$(ls *.vsix)"