#!/usr/bin/env python3
"""
High Level Navigation Planner Server (Enhanced)

Supports multiple backends:
- OpenAI GPT-4o / GPT-4-turbo
- Anthropic Claude
- Local Qwen2-VL (optional)

Enhancements:
- Full scene graph support (objects, hazards)
- Better Chinese task support
- Optimized output format for NaVILA

Communication: TCP Socket (JSON)
"""

import socket
import json
import argparse
import time
import os
from dataclasses import dataclass, asdict
from typing import Optional, Dict, List, Tuple


# ==================== Data Classes ====================

@dataclass
class SceneGraph:
    """Enhanced scene graph structure with objects and hazards."""
    nodes: List[Dict]
    edges: List[Dict]
    objects: List[Dict] = None
    hazards: List[Dict] = None
    
    def __post_init__(self):
        if self.objects is None:
            self.objects = []
        if self.hazards is None:
            self.hazards = []
    
    def to_text(self) -> str:
        """Convert scene graph to text for LLM prompt."""
        lines = ["=== SCENE GRAPH ==="]
        
        # Locations
        lines.append("\n[Locations]")
        for node in self.nodes:
            pos = node.get("position", [0, 0])
            node_type = node.get("type", "unknown")
            desc = node.get("description", "")
            lines.append(f"  • {node['id']} ({node_type})")
            lines.append(f"    Position: ({pos[0]:.1f}, {pos[1]:.1f})")
            if desc:
                lines.append(f"    Description: {desc}")
        
        # Connections
        lines.append("\n[Connections]")
        for edge in self.edges:
            connection_type = edge.get("type", "connected")
            distance = edge.get("distance", "unknown")
            lines.append(f"  • {edge['from']} ↔ {edge['to']} ({connection_type}, ~{distance}m)")
        
        # Objects (landmarks, furniture, etc.)
        if self.objects:
            lines.append("\n[Objects & Landmarks]")
            for obj in self.objects:
                room = obj.get("room", "unknown")
                pos = obj.get("position", [0, 0])
                desc = obj.get("description", "")
                lines.append(f"  • {obj['id']} in {room}")
                lines.append(f"    Position: ({pos[0]:.1f}, {pos[1]:.1f})")
                if desc:
                    lines.append(f"    Description: {desc}")
        
        # Hazards
        if self.hazards:
            lines.append("\n[⚠️ HAZARDS - Avoid if possible]")
            for hazard in self.hazards:
                hazard_type = hazard.get("type", "unknown")
                room = hazard.get("room", "unknown")
                pos = hazard.get("position", [0, 0])
                radius = hazard.get("radius", 1)
                desc = hazard.get("description", "")
                lines.append(f"  • {hazard['id']} ({hazard_type}) in {room}")
                lines.append(f"    Position: ({pos[0]:.1f}, {pos[1]:.1f}), Radius: {radius}m")
                if desc:
                    lines.append(f"    ⚠️ {desc}")
        
        return "\n".join(lines)
    
    def find_node_by_name(self, name: str) -> Optional[Dict]:
        """Find a node by name (case-insensitive, partial match)."""
        name_lower = name.lower()
        
        # Exact match first
        for node in self.nodes:
            if node["id"].lower() == name_lower:
                return node
        
        # Partial match
        for node in self.nodes:
            if name_lower in node["id"].lower() or node["id"].lower() in name_lower:
                return node
        
        # Check objects too
        for obj in self.objects:
            if name_lower in obj["id"].lower() or obj["id"].lower() in name_lower:
                return obj
        
        return None
    
    def get_path_description(self, start: str, end: str) -> str:
        """Get a simple description of the path between two nodes."""
        # Simple BFS to find path
        from collections import deque
        
        # Build adjacency list
        adj = {}
        for node in self.nodes:
            adj[node["id"]] = []
        for edge in self.edges:
            if edge["from"] in adj:
                adj[edge["from"]].append(edge["to"])
            if edge["to"] in adj:
                adj[edge["to"]].append(edge["from"])
        
        # BFS
        if start not in adj or end not in adj:
            return f"Path from {start} to {end}"
        
        visited = {start}
        queue = deque([(start, [start])])
        
        while queue:
            current, path = queue.popleft()
            if current == end:
                return " → ".join(path)
            
            for neighbor in adj.get(current, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        
        return f"{start} → ... → {end}"


@dataclass
class RobotState:
    position: Tuple[float, float]
    heading: float
    current_room: str
    
    def to_text(self) -> str:
        heading_deg = self.heading * 57.3
        direction = self._heading_to_direction(heading_deg)
        return f"""=== ROBOT STATE ===
  Position: ({self.position[0]:.2f}, {self.position[1]:.2f})
  Heading: {heading_deg:.1f}° ({direction})
  Current Location: {self.current_room}"""
    
    def _heading_to_direction(self, deg: float) -> str:
        if -45 <= deg < 45: return "East / 东"
        elif 45 <= deg < 135: return "North / 北"
        elif -135 <= deg < -45: return "South / 南"
        else: return "West / 西"


@dataclass
class LowLevelFeedback:
    need_replan: bool
    reason: str
    stuck_level: float = 0.0
    slip_level: float = 0.0
    rough_level: float = 0.0
    
    def to_text(self) -> str:
        if not self.need_replan:
            return "Low-Level Status: ✅ OK (executing normally)"
        
        lines = ["=== ⚠️ LOW-LEVEL ALERT ==="]
        lines.append(f"  Issue: {self.reason}")
        
        if self.slip_level > 0:
            lines.append(f"  Slip Risk: {self.slip_level:.0%} - Floor may be slippery!")
        if self.stuck_level > 0:
            lines.append(f"  Stuck Risk: {self.stuck_level:.0%} - Rough terrain detected!")
        if self.rough_level > 0:
            lines.append(f"  Rough Terrain: {self.rough_level:.0%}")
        
        lines.append("")
        lines.append("  Recommendation: Find alternative path or slow down significantly")
        
        return "\n".join(lines)


@dataclass
class PlannerRequest:
    scene_graph: SceneGraph
    robot_state: RobotState
    task: str
    feedback: LowLevelFeedback
    
    @classmethod
    def from_dict(cls, data: dict) -> "PlannerRequest":
        sg_data = data["scene_graph"]
        return cls(
            scene_graph=SceneGraph(
                nodes=sg_data.get("nodes", []),
                edges=sg_data.get("edges", []),
                objects=sg_data.get("objects", []),
                hazards=sg_data.get("hazards", []),
            ),
            robot_state=RobotState(**data["robot_state"]),
            task=data["task"],
            feedback=LowLevelFeedback(**data["feedback"]),
        )


@dataclass
class PlannerResponse:
    instruction: str
    waypoints: List[str]
    success: bool
    error: Optional[str] = None
    generation_time: float = 0.0


# ==================== System Prompt ====================

SYSTEM_PROMPT = """You are a navigation planner for a humanoid robot in an indoor environment.

## Your Role
1. Analyze the scene graph to understand room layouts and connections
2. Find the optimal path from current location to destination
3. Generate clear, step-by-step navigation instructions

## Output Format Rules
- Keep instructions SHORT and ACTIONABLE (3-7 steps typically)
- Each step should be one clear action
- Use specific distances when known (e.g., "move forward 5m")
- Use clear directions (forward, left, right, turn around)
- Always end with "Arrived at [destination]" or "到达[目的地]"

## Example Outputs

For task "Go to the bedroom":
```
1. Move forward through living_room (5m)
2. Continue to main_hallway (5m)
3. Turn right at the hallway junction
4. Enter bedroom through the door on your right
5. Arrived at bedroom
```

For task "去厨房" (Go to kitchen):
```
1. 向前移动，穿过客厅 (5米)
2. 进入走廊
3. 在走廊左转
4. 进入左侧的厨房
5. 到达厨房
```

## Handling Hazards
If there are hazards (slippery floor, obstacles):
- Mention them in relevant steps
- Suggest slower movement or alternative routes
- Example: "⚠️ Caution: wet floor ahead. Move slowly through kitchen."

## Handling Replan Requests
If the robot reports issues (slipping, stuck):
- Acknowledge the problem
- Suggest alternative route if available
- Suggest slower, more careful movement
- Example: "Alternative route: Go through dining room instead of direct kitchen path"
"""


# ==================== Planner Backends ====================

class OpenAIPlanner:
    """OpenAI GPT-4o backend."""
    
    def __init__(self, model: str = "gpt-4o", api_key: str = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = model
        print(f"[OpenAIPlanner] ✅ Initialized with model: {model}")
    
    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            max_tokens=512,
            temperature=0.7,
        )
        return response.choices[0].message.content


class ClaudePlanner:
    """Anthropic Claude backend."""
    
    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str = None):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        print(f"[ClaudePlanner] ✅ Initialized with model: {model}")
    
    def generate(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text


class LocalQwenPlanner:
    """Local Qwen2-VL backend."""
    
    def __init__(self, model_name: str = "Qwen/Qwen2-VL-7B-Instruct", device: str = "cuda"):
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        
        self.device = device
        print(f"[LocalQwenPlanner] Loading model: {model_name}")
        
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype, device_map="auto" if device != "cpu" else "cpu",
            trust_remote_code=True, low_cpu_mem_usage=True
        )
        print(f"[LocalQwenPlanner] ✅ Model loaded on {device}")
    
    def generate(self, prompt: str) -> str:
        import torch
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.7)
        
        return self.processor.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]


# ==================== High Level Planner ====================

class HighLevelPlanner:
    """High-level navigation planner with multiple backend support."""
    
    # Chinese to English room name mapping for better matching
    ROOM_ALIASES = {
        "卧室": ["bedroom", "卧室"],
        "厨房": ["kitchen", "厨房"],
        "客厅": ["living_room", "living room", "客厅"],
        "浴室": ["bathroom", "浴室", "卫生间", "洗手间"],
        "书房": ["study", "书房", "办公室"],
        "走廊": ["hallway", "corridor", "走廊"],
        "餐厅": ["dining_room", "dining room", "餐厅"],
        "入口": ["entrance", "入口", "门口", "玄关"],
    }
    
    def __init__(self, backend: str = "openai", model: str = None, api_key: str = None, device: str = "cuda"):
        self.backend_name = backend
        
        if backend == "openai":
            model = model or "gpt-4o"
            self.backend = OpenAIPlanner(model=model, api_key=api_key)
        elif backend == "claude":
            model = model or "claude-sonnet-4-20250514"
            self.backend = ClaudePlanner(model=model, api_key=api_key)
        elif backend == "local":
            model = model or "Qwen/Qwen2-VL-7B-Instruct"
            self.backend = LocalQwenPlanner(model_name=model, device=device)
        else:
            raise ValueError(f"Unknown backend: {backend}. Use: openai, claude, or local")
    
    def plan(self, request: PlannerRequest) -> PlannerResponse:
        start_time = time.time()
        
        try:
            prompt = self._build_prompt(request)
            print(f"[Planner] 🤔 Generating plan...")
            print(f"[Planner] Task: {request.task}")
            
            response_text = self.backend.generate(prompt)
            
            waypoints = self._extract_waypoints(response_text, request.scene_graph)
            generation_time = time.time() - start_time
            
            print(f"[Planner] ✅ Done in {generation_time:.2f}s")
            print(f"[Planner] Waypoints: {waypoints}")
            
            return PlannerResponse(
                instruction=response_text.strip(),
                waypoints=waypoints,
                success=True,
                generation_time=generation_time,
            )
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return PlannerResponse(
                instruction="",
                waypoints=[],
                success=False,
                error=str(e),
                generation_time=time.time() - start_time,
            )
    
    def _build_prompt(self, request: PlannerRequest) -> str:
        """Build the prompt for the LLM."""
        # Extract destination from task
        destination = self._extract_destination(request.task, request.scene_graph)
        
        parts = [
            request.scene_graph.to_text(),
            "",
            request.robot_state.to_text(),
            "",
            f"=== TASK ===",
            f"Task: {request.task}",
        ]
        
        if destination:
            parts.append(f"Identified Destination: {destination}")
            
            # Add path hint if available
            path = request.scene_graph.get_path_description(
                request.robot_state.current_room, 
                destination
            )
            parts.append(f"Suggested Path: {path}")
        
        parts.append("")
        
        # Add feedback if replanning
        if request.feedback.need_replan:
            parts.append(request.feedback.to_text())
            parts.append("")
            parts.append("🔄 REPLAN REQUIRED: Please provide an alternative route or modified approach.")
        else:
            parts.append("Please generate a navigation plan (3-7 steps) to reach the destination.")
        
        return "\n".join(parts)
    
    def _extract_destination(self, task: str, scene_graph: SceneGraph) -> Optional[str]:
        """Extract destination from task description (supports Chinese)."""
        task_lower = task.lower()
        
        # Check Chinese aliases first
        for chinese, aliases in self.ROOM_ALIASES.items():
            if chinese in task:
                # Find matching node in scene graph
                for alias in aliases:
                    node = scene_graph.find_node_by_name(alias)
                    if node:
                        return node.get("id", alias)
        
        # Direct match with node IDs
        for node in scene_graph.nodes:
            if node["id"].lower() in task_lower:
                return node["id"]
        
        # Check objects
        for obj in scene_graph.objects:
            if obj["id"].lower() in task_lower:
                return obj.get("room", obj["id"])
        
        return None
    
    def _extract_waypoints(self, response: str, scene_graph: SceneGraph) -> List[str]:
        """Extract waypoints from LLM response."""
        waypoints = []
        response_lower = response.lower()
        
        # First, add all nodes mentioned in order
        node_ids = [n["id"] for n in scene_graph.nodes]
        
        # Find positions of each node in the response
        node_positions = []
        for node_id in node_ids:
            pos = response_lower.find(node_id.lower())
            if pos != -1:
                node_positions.append((pos, node_id))
        
        # Sort by position and add unique waypoints
        node_positions.sort(key=lambda x: x[0])
        for _, node_id in node_positions:
            if node_id not in waypoints:
                waypoints.append(node_id)
        
        return waypoints


# ==================== TCP Server ====================

class HighLevelServer:
    def __init__(self, planner: HighLevelPlanner, host: str = "localhost", port: int = 12345):
        self.planner = planner
        self.host = host
        self.port = port
        self.request_count = 0
        
    def start(self):
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind((self.host, self.port))
        server_socket.listen(5)
        
        print(f"\n{'='*60}")
        print(f"  🧠 High Level Navigation Planner Server")
        print(f"{'='*60}")
        print(f"  Host: {self.host}")
        print(f"  Port: {self.port}")
        print(f"  Backend: {self.planner.backend_name}")
        print(f"{'='*60}")
        print(f"  Waiting for connections...")
        print(f"{'='*60}\n")
        
        while True:
            conn, addr = server_socket.accept()
            self.request_count += 1
            print(f"\n[Server] 📥 Connection #{self.request_count} from {addr}")
            
            try:
                self._handle_connection(conn)
            except Exception as e:
                print(f"[Server] ❌ Error: {e}")
                import traceback
                traceback.print_exc()
            finally:
                conn.close()
    
    def _handle_connection(self, conn):
        # Receive request size
        size_data = conn.recv(8)
        if not size_data:
            return
        size = int.from_bytes(size_data, 'big')
        
        # Receive request data
        data = b''
        while len(data) < size:
            packet = conn.recv(4096)
            if not packet:
                break
            data += packet
        
        # Parse request
        request_dict = json.loads(data.decode())
        request = PlannerRequest.from_dict(request_dict)
        
        print(f"[Server] 📋 Task: {request.task}")
        print(f"[Server] 📍 Robot at: {request.robot_state.current_room}")
        print(f"[Server] 🔄 Replan: {request.feedback.need_replan} ({request.feedback.reason})")
        
        # Generate plan
        response = self.planner.plan(request)
        
        # Log result
        if response.success:
            print(f"[Server] ✅ Plan generated in {response.generation_time:.2f}s")
            print(f"[Server] 📍 Waypoints: {' → '.join(response.waypoints)}")
        else:
            print(f"[Server] ❌ Plan failed: {response.error}")
        
        # Send response
        response_dict = asdict(response)
        response_bytes = json.dumps(response_dict).encode()
        
        conn.sendall(len(response_bytes).to_bytes(8, 'big'))
        conn.sendall(response_bytes)
        
        print(f"[Server] 📤 Response sent ({len(response_bytes)} bytes)")


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="High Level Navigation Planner Server")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--backend", type=str, default="openai",
                        choices=["openai", "claude", "local"],
                        help="LLM backend: openai (GPT-4o), claude, or local (Qwen2-VL)")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name (default: gpt-4o for openai, claude-sonnet-4-20250514 for claude)")
    parser.add_argument("--api_key", type=str, default=None,
                        help="API key (or set OPENAI_API_KEY / ANTHROPIC_API_KEY env var)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for local model: cuda or cpu")
    args = parser.parse_args()
    
    planner = HighLevelPlanner(
        backend=args.backend,
        model=args.model,
        api_key=args.api_key,
        device=args.device
    )
    server = HighLevelServer(planner, host=args.host, port=args.port)
    
    try:
        server.start()
    except KeyboardInterrupt:
        print("\n[Server] Shutting down...")


if __name__ == "__main__":
    main()