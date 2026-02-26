#!/bin/bash
# Start LFM2.5 MLX server + optional MCP server and web UI
#
# Usage:
#   ./start_server.sh          Start MLX server only
#   ./start_server.sh --mcp    Start MLX server + MCP server (HTTP on port 5100)
#   ./start_server.sh --all    Start MLX + MCP + web UI proxy
#   ./start_server.sh --help   Show usage

PORT=8080
MCP_PORT=5100
WEB_PORT=3000
MODEL="LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit"
DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$DIR/.venv/bin"

# Cleanup on exit
cleanup() {
    echo ""
    echo "🛑 Shutting down..."
    kill $(jobs -p) 2>/dev/null
    wait 2>/dev/null
    echo "   Done."
}
trap cleanup EXIT INT TERM

case "${1:-}" in
    --help|-h)
        echo "LFM2.5 Server Launcher"
        echo ""
        echo "  ./start_server.sh          MLX server only (port $PORT)"
        echo "  ./start_server.sh --mcp    MLX + MCP server (ports $PORT, $MCP_PORT)"
        echo "  ./start_server.sh --all    MLX + MCP + Web UI (ports $PORT, $MCP_PORT, $WEB_PORT)"
        echo ""
        exit 0
        ;;
    --mcp)
        echo "============================================================"
        echo "  LFM2.5 · MLX + MCP Server"
        echo "============================================================"
        echo ""
        echo "  ⚡ MLX Server:   http://localhost:$PORT"
        echo "  🔌 MCP Server:   http://localhost:$MCP_PORT"
        echo "  📦 Model:        $MODEL"
        echo ""

        # Start MLX server in background
        python3 -m mlx_lm.server --model "$MODEL" --port $PORT &

        # Wait for MLX to be ready
        echo "  ⏳ Waiting for MLX server..."
        for i in $(seq 1 30); do
            if curl -s http://localhost:$PORT/v1/models > /dev/null 2>&1; then
                echo "  ✅ MLX server ready!"
                break
            fi
            sleep 1
        done

        # Start MCP server
        echo "  🚀 Starting MCP server on port $MCP_PORT..."
        "$VENV/fastmcp" run "$DIR/mcp_server.py:mcp" --transport http --port $MCP_PORT &

        echo ""
        echo "  Ready! MCP tools available at http://localhost:$MCP_PORT"
        echo "  Press Ctrl+C to stop all servers"
        echo ""
        wait
        ;;
    --all)
        echo "============================================================"
        echo "  LFM2.5 · Full Stack (MLX + MCP + Web UI)"
        echo "============================================================"
        echo ""
        echo "  ⚡ MLX Server:   http://localhost:$PORT"
        echo "  🔌 MCP Server:   http://localhost:$MCP_PORT"
        echo "  🌐 Web UI:       http://localhost:$WEB_PORT"
        echo "  📦 Model:        $MODEL"
        echo ""

        # Start MLX server in background
        python3 -m mlx_lm.server --model "$MODEL" --port $PORT &

        # Wait for MLX to be ready
        echo "  ⏳ Waiting for MLX server..."
        for i in $(seq 1 30); do
            if curl -s http://localhost:$PORT/v1/models > /dev/null 2>&1; then
                echo "  ✅ MLX server ready!"
                break
            fi
            sleep 1
        done

        # Start Web UI proxy
        echo "  🌐 Starting Web UI..."
        python3 "$DIR/server.py" &

        # Start MCP server
        echo "  🔌 Starting MCP server on port $MCP_PORT..."
        "$VENV/fastmcp" run "$DIR/mcp_server.py:mcp" --transport http --port $MCP_PORT &

        echo ""
        echo "  Ready!"
        echo "  ➜  Chat UI:  http://localhost:$WEB_PORT"
        echo "  ➜  MCP:      http://localhost:$MCP_PORT"
        echo "  Press Ctrl+C to stop all servers"
        echo ""
        wait
        ;;
    *)
        echo "🚀 Starting LFM2.5 Server on port $PORT..."
        echo "   Model: $MODEL"
        echo ""
        echo "   Once loaded, open: http://localhost:$PORT"
        echo "   Press Ctrl+C to stop"
        echo ""
        python3 -m mlx_lm.server --model "$MODEL" --port $PORT
        ;;
esac
