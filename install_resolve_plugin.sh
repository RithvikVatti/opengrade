#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/Apple/Downloads/pocketgrade"
SCRIPT_SRC="$ROOT/opengrade/resolve_plugin/OpenGrade_Resolve_Panel.py"
LUT_SRC="$ROOT/opengrade/resolve_plugin/LUTs"

SCRIPT_DEST="/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Utility/OpenGrade"
LUT_DEST="/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT/OpenGrade"

echo "Installing OpenGrade DaVinci Resolve Addon..."
mkdir -p "$SCRIPT_DEST" "$LUT_DEST"
cp "$SCRIPT_SRC" "$SCRIPT_DEST/OpenGrade.py"
cp "$LUT_SRC"/*.cube "$LUT_DEST/"

echo ""
echo "Installed OpenGrade Panel -> $SCRIPT_DEST/OpenGrade.py"
echo "Installed 6 Film Sim LUTs -> $LUT_DEST/"
echo ""
echo "In DaVinci Resolve Studio:"
echo "  1. Open Color Page -> Workspace -> Scripts -> Utility -> OpenGrade"
echo "  2. Enable Preferences -> System -> General -> External scripting using: Local"
