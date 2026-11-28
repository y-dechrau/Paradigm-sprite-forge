#!/usr/bin/env bash
# Starts Paradigm Sprite Forge inside WSL and opens its window in Microsoft Edge.
cd "$HOME/paradigm-sprite-forge"
[ -f "$HOME/.config/psf-network.sh" ] && . "$HOME/.config/psf-network.sh"
winhome="$(cmd.exe /c 'echo %USERPROFILE%' </dev/null 2>/dev/null | tr -d '\r')"
if [ -n "$winhome" ]; then export PSF_WIN_HOME="$(wslpath "$winhome")"; fi
exec .venv/bin/python -m forge.server "$@"
