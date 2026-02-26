module.exports = {
  apps: [
    {
      name: "lfm25-mlx",
      script: ".venv/bin/mlx_lm",
      args: "server --model LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit --port 8080 --host 0.0.0.0",
      cwd: "/Users/noc/operations/LFM2.5-local",
      interpreter: "none",
      autorestart: true,
      max_restarts: 5,
    },
    {
      name: "lfm25-mcp",
      script: ".venv/bin/fastmcp",
      args: "run mcp_server.py:mcp --transport http --port 5100",
      cwd: "/Users/noc/operations/LFM2.5-local",
      interpreter: "none",
      autorestart: true,
      max_restarts: 5,
    },
  ],
};
