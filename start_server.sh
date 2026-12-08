#!/bin/sh
# Start a local Qdrant server without Docker.
#
# On first run this downloads the official Qdrant binary and Web UI from GitHub
# releases into .qdrant_server/ (git-ignored). After that it just starts it.
#
#   REST API   http://localhost:6333
#   Dashboard  http://localhost:6333/dashboard
#   gRPC       localhost:6334
#
# Data lives in .qdrant_server/storage. Stop with Ctrl+C.
# Prefer Docker?  docker compose up
set -e

QDRANT_VERSION="${QDRANT_VERSION:-v1.20.3}"
WEBUI_VERSION="${WEBUI_VERSION:-v0.2.21}"
QDRANT_HOME="${QDRANT_HOME:-$(cd "$(dirname "$0")" && pwd)/.qdrant_server}"

mkdir -p "$QDRANT_HOME"
cd "$QDRANT_HOME"

if [ ! -x ./qdrant ]; then
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)             target="aarch64-apple-darwin" ;;
    Darwin-x86_64)            target="x86_64-apple-darwin" ;;
    Linux-x86_64)             target="x86_64-unknown-linux-gnu" ;;
    Linux-aarch64|Linux-arm64) target="aarch64-unknown-linux-musl" ;;
    *) echo "No prebuilt Qdrant binary for $(uname -s)-$(uname -m). Use: docker compose up" >&2; exit 1 ;;
  esac
  echo "Downloading Qdrant $QDRANT_VERSION ($target)..."
  curl -fL --progress-bar --connect-timeout 20 --retry 3 --retry-all-errors --speed-limit 1024 --speed-time 30 \
    "https://github.com/qdrant/qdrant/releases/download/$QDRANT_VERSION/qdrant-$target.tar.gz" | tar -xz
  chmod +x ./qdrant
fi

# The release binary does not bundle the dashboard; it serves ./static if present.
if [ ! -f static/index.html ]; then
  echo "Downloading Qdrant Web UI $WEBUI_VERSION..."
  curl -fL --progress-bar --connect-timeout 20 --retry 3 --retry-all-errors --speed-limit 1024 --speed-time 30 -o webui.zip \
    "https://github.com/qdrant/qdrant-web-ui/releases/download/$WEBUI_VERSION/dist-qdrant.zip"
  unzip -q -o webui.zip
  rm -rf static
  mv dist static
  rm webui.zip
fi

# Listen on localhost only: there is no API key, so do not expose it to the network.
export QDRANT__SERVICE__HOST="${QDRANT__SERVICE__HOST:-127.0.0.1}"
exec ./qdrant
