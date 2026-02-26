#!/bin/bash
# Start LFM2.5 MLX server + optional MCP server, web UI, cluster, or mesh
#
# Usage:
#   ./start_server.sh             Start MLX server only
#   ./start_server.sh --mcp       Start MLX server + MCP server (HTTP on port 5100)
#   ./start_server.sh --all       Start MLX + MCP + web UI proxy
#   ./start_server.sh --mesh      Start MLX + Mesh Agent (auto-discovery) + Dashboard + MCP
#   ./start_server.sh --cluster   Start MLX + Cluster LB + MCP + web UI (full stack)
#   ./start_server.sh --help      Show usage

PORT=8080
MCP_PORT=5100
WEB_PORT=3000
CLUSTER_PORT=5200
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
        echo "  ./start_server.sh             MLX server only (port $PORT)"
        echo "  ./start_server.sh --mcp       MLX + MCP server (ports $PORT, $MCP_PORT)"
        echo "  ./start_server.sh --all       MLX + MCP + Web UI (ports $PORT, $MCP_PORT, $WEB_PORT)"
        echo "  ./start_server.sh --mesh      MLX + Mesh Agent + Dashboard + MCP (auto-discovery)"
        echo "  ./start_server.sh --cluster   Full stack + cluster LB (ports $PORT, $CLUSTER_PORT, $MCP_PORT, $WEB_PORT)"
        echo ""
        echo "Multi-Mac cluster:"
        echo "  1. Run on each Mac:  python3 -m mlx_lm server --model $MODEL --port 8080 --host 0.0.0.0"
        echo "  2. Edit cluster_config.json with each Mac's IP"
        echo "  3. Run on primary:   ./start_server.sh --cluster"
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
        python3 -m mlx_lm server --model "$MODEL" --port $PORT &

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
        python3 -m mlx_lm server --model "$MODEL" --port $PORT &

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
    --mesh)
        MESH_PORT=5200
        MCP_MESH_PORT=5300
        echo "============================================================"
        echo "  LFM2.5 · Distributed Mesh (Auto-Discovery)"
        echo "============================================================"
        echo ""
        echo "  ⚡ Local MLX:     http://localhost:$PORT"
        echo "  🌐 Mesh Agent:    http://localhost:$MESH_PORT"
        echo "  📊 Dashboard:     http://localhost:$MESH_PORT/mesh/dashboard"
        echo "  🔌 MCP Mesh:      http://localhost:$MCP_MESH_PORT"
        echo "  📦 Model:         $MODEL"
        echo ""

        # Start local MLX server
        python3 -m mlx_lm server --model "$MODEL" --port $PORT &

        # Wait for MLX
        echo "  ⏳ Waiting for local MLX server..."
        for i in $(seq 1 30); do
            if curl -s http://localhost:$PORT/v1/models > /dev/null 2>&1; then
                echo "  ✅ MLX server ready!"
                break
            fi
            sleep 1
        done

        # Start mesh node agent (mDNS discovery + orchestrator + dashboard)
        echo "  🔀 Starting mesh agent..."
        "$VENV/python3" -m mesh --mlx-port $PORT --mesh-port $MESH_PORT &
        sleep 2

        # Start MCP mesh control plane
        echo "  🔌 Starting MCP mesh server..."
        LFM25_MESH_URL="http://localhost:$MESH_PORT" \
            "$VENV/fastmcp" run "$DIR/mesh/mcp_mesh.py:mcp" --transport http --port $MCP_MESH_PORT &

        echo ""
        echo "  Ready! This node will auto-discover other Macs on the LAN."
        echo "  Run './start_server.sh --mesh' on other Macs to join the mesh."
        echo ""
        echo "  ➜  Dashboard:  http://localhost:$MESH_PORT/mesh/dashboard"
        echo "  ➜  Mesh API:   http://localhost:$MESH_PORT/mesh/status"
        echo "  ➜  MCP:        http://localhost:$MCP_MESH_PORT"
        echo "  Press Ctrl+C to stop all servers"
        echo ""
        wait
        ;;
    --cluster)
        echo "============================================================"
        echo "  LFM2.5 · Cluster Mode (Multi-Mac)"
        echo "============================================================"
        echo ""
        echo "  ⚡ Local MLX:     http://localhost:$PORT"
        echo "  🔀 Cluster LB:    http://localhost:$CLUSTER_PORT"
        echo "  🔌 MCP Server:    http://localhost:$MCP_PORT"
        echo "  🌐 Web UI:        http://localhost:$WEB_PORT"
        echo "  📦 Model:         $MODEL"
        echo ""

        # Start local MLX server
        python3 -m mlx_lm server --model "$MODEL" --port $PORT &

        # Wait for local MLX to be ready
        echo "  ⏳ Waiting for local MLX server..."
        for i in $(seq 1 30); do
            if curl -s http://localhost:$PORT/v1/models > /dev/null 2>&1; then
                echo "  ✅ Local MLX server ready!"
                break
            fi
            sleep 1
        done

        # Start cluster load balancer
        echo "  🔀 Starting cluster load balancer..."
        "$VENV/python3" "$DIR/cluster.py" --port $CLUSTER_PORT &
        sleep 2

        # Start Web UI proxy (pointing at cluster)
        echo "  🌐 Starting Web UI..."
        python3 "$DIR/server.py" &

        # Start MCP server (pointing at cluster)
        echo "  🔌 Starting MCP server..."
        LFM25_API="http://localhost:$CLUSTER_PORT/v1" \
            "$VENV/fastmcp" run "$DIR/mcp_server.py:mcp" --transport http --port $MCP_PORT &

        echo ""
        echo "  Ready! Cluster is distributing across all configured nodes."
        echo "  ➜  Chat UI:       http://localhost:$WEB_PORT"
        echo "  ➜  Cluster API:   http://localhost:$CLUSTER_PORT/v1"
        echo "  ➜  Cluster Status: http://localhost:$CLUSTER_PORT/cluster/status"
        echo "  ➜  MCP:           http://localhost:$MCP_PORT"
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
        python3 -m mlx_lm server --model "$MODEL" --port $PORT
        ;;
esac

