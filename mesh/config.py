"""Mesh configuration constants."""

import os

# ── Network ───────────────────────────────────────────────────────
MESH_PORT = int(os.environ.get("LFM25_MESH_PORT", "5200"))
DASHBOARD_PORT = int(os.environ.get("LFM25_DASH_PORT", "5300"))
MCP_PORT = int(os.environ.get("LFM25_MCP_PORT", "5100"))
MLX_PORT = int(os.environ.get("LFM25_MLX_PORT", "8080"))

# ── mDNS ──────────────────────────────────────────────────────────
SERVICE_TYPE = "_lfm25._tcp.local."
SERVICE_NAME_PREFIX = "LFM25-Node"

# ── Timing (seconds) ─────────────────────────────────────────────
HEARTBEAT_INTERVAL = 3.0
HEALTH_CHECK_INTERVAL = 5.0
HEARTBEAT_TIMEOUT = 15.0  # Node considered dead after this
DISCOVERY_BROWSE_INTERVAL = 10.0

# ── Tasks ─────────────────────────────────────────────────────────
MAX_CHUNK_TOKENS = 2048
MAX_RETRIES = 2
TASK_TIMEOUT = 120.0

# ── Priority Weights ─────────────────────────────────────────────
TIER_WEIGHTS = {
    1: 4,  # Critical — production apps
    2: 2,  # Normal — dev tools
    3: 1,  # Background — batch jobs
}
DEFAULT_TIER = 2

# ── Model ─────────────────────────────────────────────────────────
MODEL = os.environ.get(
    "LFM25_MODEL", "LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit"
)
