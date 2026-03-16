# TOIF High Level Planner

High-level navigation planner for the **Thinking on Its Feet (TOIF)** hierarchical robot control system. Uses LLM reasoning to generate atomic navigation commands for a humanoid robot navigating an indoor environment.

## System Architecture

```
TOIF System
├── High Level (this repo) — LLM navigation planning
├── Mid Level (NaVILA)     — Vision-language velocity control
└── Low Level (toif_loco)  — RL policy + anomaly detection
```

The high-level planner receives a **scene graph**, **robot state**, and **low-level feedback** (stuck, slipping, terrain hazard), then returns short atomic navigation commands (e.g. *Walk forward*, *Turn left*) and an ordered waypoint list.

## Files

| File | Description |
|------|-------------|
| `gpt_api.py` | **Primary server** — multi-backend (OpenAI, Claude, local Qwen2-VL) |
| `high_level_server.py` | Legacy server — local Qwen2-VL only |
| `test_high_level_client.py` | Test client for `high_level_server.py` (legacy) |
| `test_qwen2_vl.py` | Standalone Qwen2-VL inference test |

## Setup

```bash
mamba create -n high python=3.10 -y
mamba activate high
pip install -r requirements.txt
```

For the local Qwen2-VL backend, also install:

```bash
pip install torch>=2.0.0 transformers>=4.37.0 accelerate bitsandbytes
```

## Usage

### 1. Set your API key

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic Claude
export ANTHROPIC_API_KEY="sk-ant-..."
```

### 2. Start the server

```bash
# OpenAI GPT-4o (default)
python gpt_api.py --backend openai --port 12345

# Anthropic Claude
python gpt_api.py --backend claude --port 12345

# Local Qwen2-VL (requires GPU + extra dependencies above)
python gpt_api.py --backend local --port 12345
```

### CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--backend` | `openai` | Backend: `openai`, `claude`, or `local` |
| `--host` | `localhost` | Server bind address |
| `--port` | `12345` | TCP port |
| `--model` | *(backend default)* | Override model name |
| `--api_key` | *(from env var)* | API key (alternative to env var) |
| `--device` | `cuda` | Device for local backend: `cuda` or `cpu` |

### Default models per backend

| Backend | Default model |
|---------|--------------|
| `openai` | `gpt-4o` |
| `claude` | `claude-sonnet-4-20250514` |
| `local` | `Qwen/Qwen2-VL-7B-Instruct` |

## TCP Protocol

Communication uses a length-prefixed TCP socket:

```
[8 bytes: payload length, big-endian uint64] + [JSON payload bytes]
```

Both request and response use this same framing.

### Request JSON

```json
{
  "scene_graph": {
    "nodes": [
      {"id": "room_a", "type": "room", "position": [0.0, 0.0], "description": "Storage room A"}
    ],
    "edges": [
      {"from": "room_a", "to": "corridor_1", "direction": "north"}
    ],
    "objects": [],
    "hazards": [],
    "routing": {}
  },
  "robot_state": {
    "position": [1.0, 0.5],
    "heading": 0.0,
    "current_room": "room_a",
    "facing": "North"
  },
  "task": "Navigate to exit_east",
  "feedback": {
    "need_replan": false,
    "reason": "OK",
    "stuck_level": 0.0,
    "slip_level": 0.0,
    "rough_level": 0.0,
    "anomaly_type": "none",
    "anomaly_confidence": 0.0,
    "message": ""
  }
}
```

### Response JSON

```json
{
  "instruction": "1. Walk forward\n2. Turn left\n3. Walk forward\n4. Stop, you have arrived",
  "waypoints": ["room_a", "corridor_1", "exit_east"],
  "success": true,
  "error": null,
  "generation_time": 1.23
}
```

### `feedback` fields

| Field | Type | Description |
|-------|------|-------------|
| `need_replan` | bool | Set to `true` to trigger replanning |
| `reason` | string | `"OK"`, `"STUCK"`, `"SLIPPING"`, `"FALLING"`, `"terrain_hazard"` |
| `stuck_level` | float | 0.0–1.0, how stuck the robot is |
| `slip_level` | float | 0.0–1.0, floor slipperiness |
| `rough_level` | float | 0.0–1.0, terrain roughness |
| `anomaly_type` | string | Anomaly classifier label (`"none"` if none) |
| `anomaly_confidence` | float | Confidence of anomaly detection |
| `message` | string | Optional human-readable detail |

When `need_replan: true`, the planner automatically infers which scene graph edge failed (based on robot position and previous waypoints), marks it as blocked, and generates an alternative route avoiding all blocked edges.

## Client Integration

Any language can connect via TCP. Minimal Python example:

```python
import socket, json

def query_planner(host: str, port: int, payload: dict) -> dict:
    data = json.dumps(payload).encode()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((host, port))
        s.sendall(len(data).to_bytes(8, 'big'))
        s.sendall(data)
        size = int.from_bytes(s.recv(8), 'big')
        buf = b''
        while len(buf) < size:
            buf += s.recv(4096)
    return json.loads(buf)
```

The main client in the TOIF stack is `hierarchical_client.py` in `toif_main`.
