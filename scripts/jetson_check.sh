#!/usr/bin/env bash
# Jetson Orin environment check script for Qwen3-TTS Docker deployment
set -euo pipefail

echo "=== 1. System & L4T / JetPack Info ==="
uname -m
if [ -f /etc/nv_tegra_release ]; then
  cat /etc/nv_tegra_release
else
  echo "Warning: /etc/nv_tegra_release not found (not running on Jetson L4T)."
fi

echo ""
echo "=== 2. Memory & Swap ==="
free -h

echo ""
echo "=== 3. Docker & NVIDIA Container Runtime ==="
if command -v docker >/dev/null 2>&1; then
  docker --version
  docker info 2>/dev/null | grep -i -E "Runtimes|Default Runtime" || true
else
  echo "ERROR: docker is not installed."
fi

echo ""
echo "=== 4. Recommended Power Mode Tip ==="
echo "For best inference speed on Jetson Orin, consider setting MAXN mode:"
echo "  sudo nvpmodel -m 0 && sudo jetson_clocks"
