# TOIF High Level Planner

High-level navigation planner for the **Thinking on Its Feet (TOIF)** hierarchical control system.

## Architecture
```
TOIF System
├── High Level (this repo) - GPT-4o navigation planning
├── Mid Level (NaVILA) - Vision-language velocity control  
└── Low Level (toif_loco) - RL policy + anomaly detection
```

## Setup
```bash
mamba create -n high python=3.10 -y
mamba activate high
pip install -r requirements.txt
```

## Usage
```bash
# Set API key
export OPENAI_API_KEY="sk-..."

# Start server
python gpt_api.py --backend openai --port 12345
```

## Backends

| Backend | Model | Command |
|---------|-------|---------|
| OpenAI | GPT-4o | `--backend openai` |
| Anthropic | Claude | `--backend claude` |
| Local | Qwen2-VL | `--backend local` |

## Communication

- **Protocol**: TCP Socket (JSON)
- **Port**: 12345 (default)
- **Client**: `toif_main.py` via `hierarchical_client.py`
