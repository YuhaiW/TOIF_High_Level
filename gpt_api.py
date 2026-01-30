"""
High Level Navigation Planner Server

Supports multiple backends:
- OpenAI GPT-4o / GPT-4-turbo
- Anthropic Claude
- Local Qwen2-VL (optional)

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
    """Simple scene graph structure."""
    nodes: List[Dict]
    edges: List[Dict]
    
    def to_text(self) -> str:
        lines = ["Scene Graph:"]
        lines.append("Locations:")
        for node in self.nodes:
            pos = node.get("position", [0, 0])
            lines.append(f"  - {node['id']} ({node.get('type', 'unknown')}): position ({pos[0]:.1f}, {pos[1]:.1f})")
        lines.append("Connections:")
        for edge in self.edges:
            via = f" via {edge['via']}" if "via" in edge else ""
            lines.append(f"  - {edge['from']} <-> {edge['to']}{via}")
        return "\n".join(lines)


@dataclass
class RobotState:
    position: Tuple[float, float]
    heading: float
    current_room: str
    
    def to_text(self) -> str:
        heading_deg = self.heading * 57.3
        direction = self._heading_to_direction(heading_deg)
        return f"""Current Robot State:
  - Position: ({self.position[0]:.2f}, {self.position[1]:.2f})
  - Heading: {heading_deg:.1f}° ({direction})
  - Current Location: {self.current_room}"""
    
    def _heading_to_direction(self, deg: float) -> str:
        if -45 <= deg < 45: return "East"
        elif 45 <= deg < 135: return "North"
        elif -135 <= deg < -45: return "South"
        else: return "West"


@dataclass
class LowLevelFeedback:
    need_replan: bool
    reason: str
    stuck_level: float = 0.0
    slip_level: float = 0.0
    
    def to_text(self) -> str:
        if not self.need_replan:
            return "Low-Level Status: OK (executing normally)"
        return f"""Low-Level Status: NEEDS ATTENTION
  - Issue: {self.reason}
  - Stuck Level: {self.stuck_level:.0%}
  - Slip Level: {self.slip_level:.0%}
  - Recommendation: Consider alternative path or slower movement"""


@dataclass
class PlannerRequest:
    scene_graph: SceneGraph
    robot_state: RobotState
    task: str
    feedback: LowLevelFeedback
    
    @classmethod
    def from_dict(cls, data: dict) -> "PlannerRequest":
        return cls(
            scene_graph=SceneGraph(**data["scene_graph"]),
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


# ==================== Planner Backends ====================

SYSTEM_PROMPT = """You are a navigation planner for a humanoid robot.

Your job:
1. Analyze the scene graph to understand room connections
2. Find the shortest path from current location to destination
3. Generate CONCISE navigation instructions (typically 3-7 steps)

Rules:
- Use the scene graph connections, don't invent paths
- Keep instructions SHORT and SPECIFIC
- Maximum 10 steps
- End with "Arrived at [destination]"

Example output for going from living_room to bedroom through hallway:
1. Exit living_room, enter hallway (move forward 5m)
2. Continue through hallway (move forward 5m)  
3. Enter bedroom on the right
4. Arrived at bedroom
"""


class OpenAIPlanner:
    """OpenAI GPT-4o backend."""
    
    def __init__(self, model: str = "gpt-4o", api_key: str = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = model
        print(f"[OpenAIPlanner] Using model: {model}")
    
    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            max_tokens=256,
            temperature=0.7,
        )
        return response.choices[0].message.content


class ClaudePlanner:
    """Anthropic Claude backend."""
    
    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str = None):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        print(f"[ClaudePlanner] Using model: {model}")
    
    def generate(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=256,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return response.content[0].text


class LocalQwenPlanner:
    """Local Qwen2-VL backend (optional)."""
    
    def __init__(self, model_name: str = "Qwen/Qwen2-VL-7B-Instruct", device: str = "cuda"):
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        
        self.device = device
        print(f"[LocalQwenPlanner] Loading model: {model_name}")
        
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        
        if device == "cpu":
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name, torch_dtype=torch.float32, device_map="cpu",
                trust_remote_code=True, low_cpu_mem_usage=True
            )
        else:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name, torch_dtype=torch.float16, device_map="auto",
                trust_remote_code=True
            )
        print(f"[LocalQwenPlanner] Model loaded on {device}")
    
    def generate(self, prompt: str) -> str:
        import torch
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.7)
        
        return self.processor.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]


# ==================== High Level Planner ====================

class HighLevelPlanner:
    """High-level navigation planner with multiple backend support."""
    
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
            print(f"[Planner] Generating plan...")
            
            response_text = self.backend.generate(prompt)
            
            waypoints = self._extract_waypoints(response_text, request.scene_graph)
            generation_time = time.time() - start_time
            
            print(f"[Planner] Done in {generation_time:.2f}s")
            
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
        task_lower = request.task.lower()
        destination = None
        for node in request.scene_graph.nodes:
            if node["id"].lower() in task_lower:
                destination = node["id"]
                break
        
        parts = [
            request.scene_graph.to_text(),
            "",
            request.robot_state.to_text(),
            "",
            f"Task: {request.task}",
        ]
        
        if destination:
            parts.append(f"Destination: {destination}")
        parts.append("")
        
        if request.feedback.need_replan:
            parts.append(f"⚠️ ISSUE: {request.feedback.reason}")
            parts.append(request.feedback.to_text())
            parts.append("")
            parts.append("Please suggest an alternative route or approach.")
        else:
            parts.append("Generate a short navigation plan (3-7 steps) to reach the destination.")
        
        return "\n".join(parts)
    
    def _extract_waypoints(self, response: str, scene_graph: SceneGraph) -> List[str]:
        waypoints = []
        node_ids = [n["id"] for n in scene_graph.nodes]
        for node_id in node_ids:
            if node_id.lower() in response.lower() and node_id not in waypoints:
                waypoints.append(node_id)
        return waypoints


# ==================== TCP Server ====================

class HighLevelServer:
    def __init__(self, planner: HighLevelPlanner, host: str = "localhost", port: int = 12345):
        self.planner = planner
        self.host = host
        self.port = port
        
    def start(self):
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind((self.host, self.port))
        server_socket.listen(5)
        
        print(f"\n{'='*50}")
        print(f"  High Level Planner Server")
        print(f"  Listening on {self.host}:{self.port}")
        print(f"  Backend: {self.planner.backend_name}")
        print(f"{'='*50}\n")
        
        while True:
            conn, addr = server_socket.accept()
            print(f"[Server] Connection from {addr}")
            
            try:
                self._handle_connection(conn)
            except Exception as e:
                print(f"[Server] Error: {e}")
            finally:
                conn.close()
    
    def _handle_connection(self, conn):
        size_data = conn.recv(8)
        if not size_data:
            return
        size = int.from_bytes(size_data, 'big')
        
        data = b''
        while len(data) < size:
            packet = conn.recv(4096)
            if not packet:
                break
            data += packet
        
        request_dict = json.loads(data.decode())
        request = PlannerRequest.from_dict(request_dict)
        
        print(f"[Server] Task: {request.task}")
        print(f"[Server] Current room: {request.robot_state.current_room}")
        print(f"[Server] Feedback: {request.feedback.reason}")
        
        response = self.planner.plan(request)
        
        print(f"[Server] Generated plan in {response.generation_time:.2f}s")
        print(f"[Server] Waypoints: {response.waypoints}")
        
        response_dict = asdict(response)
        response_bytes = json.dumps(response_dict).encode()
        
        conn.sendall(len(response_bytes).to_bytes(8, 'big'))
        conn.sendall(response_bytes)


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
    server.start()


if __name__ == "__main__":
    main()