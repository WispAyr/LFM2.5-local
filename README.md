# LFM2.5 — On-Device AI Chat & MCP Server

Run [Liquid AI's LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit) model locally on your Mac with a beautiful chat interface and MCP integration for tools like Claude Desktop, Cursor, and OpenClaw.

<div align="center">

**~120 tok/s on Apple Silicon** · **1.5 GB RAM** · **100% Private & Offline**

</div>

## ✨ Features

- 🖥️ **Beautiful Chat UI** — Dark-themed, responsive chat interface with markdown rendering, code highlighting, and real-time performance metrics
- ⚡ **MLX Acceleration** — Runs natively on Apple Silicon via MLX with 8-bit quantization
- 🔌 **MCP Server** — Expose LFM2.5 as tools for Claude Desktop, Cursor, OpenClaw, and any MCP-compatible client
- 📊 **Live Stats** — Token count, generation speed (tok/s), and response time displayed in real-time
- 🎯 **Quick Prompts** — Pre-built prompts for common tasks (CRISPR explanation, code architecture, creative writing, data analysis)

## 🏗️ Architecture

```
┌─────────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Claude Desktop /   │     │                  │     │                  │
│  Cursor / OpenClaw  │────▶│  MCP Server      │────▶│  MLX-LM Server   │
│                     │ MCP │  :5100           │ API │  :8080           │
└─────────────────────┘     └──────────────────┘     └──────────────────┘
                                                            ▲
┌─────────────────────┐                                     │
│  Chat Web UI        │─────────────────────────────────────┘
│  :3000              │              Direct API
└─────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.10+
- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-examples/tree/main/llms)

### 1. Install

```bash
# Clone the repo
git clone https://github.com/WispAyr/LFM2.5-local.git
cd LFM2.5-local

# Install MLX dependencies (if needed)
pip install mlx-lm

# Install MCP dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run

```bash
# Just the MLX server + chat UI
./start_server.sh

# MLX + MCP server (for Claude Desktop, Cursor, OpenClaw)
./start_server.sh --mcp

# Everything (MLX + MCP + web UI)
./start_server.sh --all
```

### 3. Open

| Service | URL | Description |
|---------|-----|-------------|
| Chat UI | http://localhost:3000 | Web chat interface |
| MLX API | http://localhost:8080/v1 | OpenAI-compatible API |
| MCP Server | http://localhost:5100/mcp | MCP protocol endpoint |

## 🔌 MCP Integration

The MCP server exposes LFM2.5 as tools that any MCP-compatible client can call.

### Tools

| Tool | Description |
|------|-------------|
| `chat` | General-purpose chat — questions, reasoning, writing |
| `summarize` | Summarize text with configurable length |
| `analyze_code` | Code review, bug detection, suggestions |
| `translate` | Translate text to any language |

### Resources

| URI | Description |
|-----|-------------|
| `lfm25://model/info` | Model architecture, specs, capabilities |
| `lfm25://server/status` | Live MLX server connection status |

### Prompts

| Prompt | Description |
|--------|-------------|
| `code_review` | Structured code review template |
| `explain_concept` | ELI5-style concept explanation |

### Connect to Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "lfm25": {
      "command": "/path/to/LFM2.5-local/.venv/bin/python3",
      "args": ["/path/to/LFM2.5-local/mcp_server.py"]
    }
  }
}
```

### Connect to Cursor

Settings → MCP Servers → Add and paste the same config.

### Connect to OpenClaw

Point to `http://localhost:5100/mcp` as an MCP server endpoint.

## 📁 Project Structure

```
├── index.html          # Chat web UI (single-file, no build step)
├── mcp_server.py       # FastMCP server with tools, resources, prompts
├── server.py           # Web UI proxy server (serves static + proxies API)
├── mcp_config.json     # MCP config template for Claude Desktop / Cursor
├── start_server.sh     # Launcher script (--mcp, --all flags)
├── demo_lfm25.py       # Python demo script
└── requirements.txt    # Python dependencies
```

## 🧠 About LFM2.5

LFM2.5 is **not a Transformer**. It's a hybrid architecture from [Liquid AI](https://liquid.ai) combining:

- **10× Gated Short Convolution** layers — fast sequential processing
- **6× Grouped Query Attention** layers — selective attention

This gives it a unique performance profile: extremely fast inference (~120+ tok/s on M-series Macs) with a small 1.17B parameter footprint.

| Spec | Value |
|------|-------|
| Parameters | 1.17B |
| Layers | 16 |
| Context | 32K tokens |
| Vocab | 65,536 |
| Training | 28T tokens |
| Quantization | 8-bit (MLX) |

## 📄 License

MIT

## 🔗 Links

- [Liquid AI](https://liquid.ai)
- [LFM2.5 on HuggingFace](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit)
- [LFM2.5 Paper](https://arxiv.org/abs/2412.04332)
- [MLX](https://github.com/ml-explore/mlx)
- [FastMCP](https://gofastmcp.com)
