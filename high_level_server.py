"""
High Level Navigation Planner Server

Uses Qwen2-VL-7B to generate navigation instructions based on:
- Current robot position
- Scene graph
- Task description
- Low-level feedback (stuck, slip, etc.)

Communication: TCP Socket (JSON)

Supports 4-bit/8-bit quantization for reduced VRAM usage.
"""

import socket
import json
import torch
import argparse
import time
from dataclasses import dataclass, asdict
from typing import Optional, Dict, List, Tuple
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig


# ==================== Data Classes ====================

@dataclass
class SceneGraph:
    """Simple scene graph structure."""
    nodes: List[Dict]  # [{"id": "room1", "type": "room", "position": [x, y]}, ...]
    edges: List[Dict]  # [{"from": "room1", "to": "room2"}, ...]
    
    def to_text(self) -> str:
        """Convert scene graph to text description for LLM."""
        lines = ["Scene Graph:"]
        
        # Nodes
        lines.append("Locations:")
        for node in self.nodes:
            pos = node.get("position", [0, 0])
            lines.append(f"  - {node['id']} ({node.get('type', 'unknown')}): position ({pos[0]:.1f}, {pos[1]:.1f})")
        
        # Edges
        lines.append("Connections:")
        for edge in self.edges:
            via = f" via {edge['via']}" if "via" in edge else ""
            lines.append(f"  - {edge['from']} <-> {edge['to']}{via}")
        
        return "\n".join(lines)


@dataclass
class RobotState:
    """Current robot state."""
    position: Tuple[float, float]  # (x, y)
    heading: float  # radians
    current_room: str
    
    def to_text(self) -> str:
        """Convert to text description."""
        heading_deg = self.heading * 57.3
        direction = self._heading_to_direction(heading_deg)
        return f"""Current Robot State:
  - Position: ({self.position[0]:.2f}, {self.position[1]:.2f})
  - Heading: {heading_deg:.1f}° ({direction})
  - Current Location: {self.current_room}"""
    
    def _heading_to_direction(self, deg: float) -> str:
        """Convert heading to cardinal direction."""
        if -45 <= deg < 45:
            return "East"
        elif 45 <= deg < 135:
            return "North"
        elif -135 <= deg < -45:
            return "South"
        else:
            return "West"


@dataclass
class LowLevelFeedback:
    """Feedback from low-level controller."""
    need_replan: bool
    reason: str  # "OK", "STUCK", "SLIPPING", "FALLING", etc.
    stuck_level: float = 0.0
    slip_level: float = 0.0
    
    def to_text(self) -> str:
        """Convert to text description."""
        if not self.need_replan:
            return "Low-Level Status: OK (executing normally)"
        else:
            return f"""Low-Level Status: NEEDS ATTENTION
  - Issue: {self.reason}
  - Stuck Level: {self.stuck_level:.0%}
  - Slip Level: {self.slip_level:.0%}
  - Recommendation: Consider alternative path or slower movement"""


@dataclass
class PlannerRequest:
    """Request to high-level planner."""
    scene_graph: SceneGraph
    robot_state: RobotState
    task: str
    feedback: LowLevelFeedback
    
    @classmethod
    def from_dict(cls, data: dict) -> "PlannerRequest":
        """Create from dictionary."""
        return cls(
            scene_graph=SceneGraph(**data["scene_graph"]),
            robot_state=RobotState(**data["robot_state"]),
            task=data["task"],
            feedback=LowLevelFeedback(**data["feedback"]),
        )


@dataclass
class PlannerResponse:
    """Response from high-level planner."""
    instruction: str
    waypoints: List[str]
    success: bool
    error: Optional[str] = None
    generation_time: float = 0.0


# ==================== High Level Planner ====================

class HighLevelPlanner:
    """High-level navigation planner using Qwen2-VL."""
    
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
    
    def __init__(self, model_name: str = "Qwen/Qwen2-VL-7B-Instruct", 
                 device: str = "cuda", 
                 precision: str = "4bit"):
        self.device = device
        self.model_name = model_name
        self.precision = precision
        self.model = None
        self.processor = None
        
    def load_model(self):
        """Load the Qwen2-VL model with optional quantization."""
        print(f"[HighLevelPlanner] Loading model: {self.model_name}")
        print(f"[HighLevelPlanner] Precision: {self.precision}")
        print(f"[HighLevelPlanner] Device: {self.device}")
        
        # Load processor (same for all precisions)
        self.processor = AutoProcessor.from_pretrained(
            self.model_name, 
            trust_remote_code=True
        )
        
        # CPU mode - no quantization, use float32
        if self.device == "cpu":
            print("[HighLevelPlanner] Loading model on CPU (this may take a while...)")
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,  # CPU works better with float32
                device_map="cpu",
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            print("[HighLevelPlanner] Model loaded on CPU")
            
        # GPU with 4-bit quantization
        elif self.precision == "4bit":
            print("[HighLevelPlanner] Using 4-bit quantization (NF4)")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                device_map="auto",
                trust_remote_code=True,
            )
            
        # GPU with 8-bit quantization
        elif self.precision == "8bit":
            print("[HighLevelPlanner] Using 8-bit quantization")
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
            )
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                device_map="auto",
                trust_remote_code=True,
            )
            
        # GPU with FP16
        else:
            print("[HighLevelPlanner] Using FP16 (no quantization)")
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )
        
        # Report memory usage
        if self.device == "cuda" and torch.cuda.is_available():
            memory_gb = torch.cuda.memory_allocated() / 1024**3
            print(f"[HighLevelPlanner] GPU Memory allocated: {memory_gb:.2f} GB")
        
        print(f"[HighLevelPlanner] Model loaded successfully")
        
    def plan(self, request: PlannerRequest) -> PlannerResponse:
        """Generate navigation plan."""
        start_time = time.time()
        
        try:
            # Build prompt
            prompt = self._build_prompt(request)
            
            # Generate response
            messages = [
                {"role": "system", "content": [{"type": "text", "text": self.SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "text", "text": prompt}]}
            ]
            
            text = self.processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            inputs = self.processor(text=[text], return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.2,
                )
            
            response_text = self.processor.batch_decode(
                outputs[:, inputs.input_ids.shape[1]:], 
                skip_special_tokens=True
            )[0]
            
            # Extract waypoints (simple parsing)
            waypoints = self._extract_waypoints(response_text, request.scene_graph)
            
            generation_time = time.time() - start_time
            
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
        # Find destination from task (simple extraction)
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
        
        # Add feedback info if there's an issue
        if request.feedback.need_replan:
            parts.append(f"⚠️ ISSUE: {request.feedback.reason}")
            parts.append(request.feedback.to_text())
            parts.append("")
            parts.append("Please suggest an alternative route or approach.")
        else:
            parts.append("Generate a short navigation plan (3-7 steps) to reach the destination.")
        
        return "\n".join(parts)
    
    def _extract_waypoints(self, response: str, scene_graph: SceneGraph) -> List[str]:
        """Extract waypoint locations from response."""
        waypoints = []
        node_ids = [n["id"] for n in scene_graph.nodes]
        
        for node_id in node_ids:
            if node_id.lower() in response.lower():
                if node_id not in waypoints:
                    waypoints.append(node_id)
        
        return waypoints


# ==================== TCP Server ====================

class HighLevelServer:
    """TCP server for high-level planner."""
    
    def __init__(self, planner: HighLevelPlanner, host: str = "localhost", port: int = 12345):
        self.planner = planner
        self.host = host
        self.port = port
        
    def start(self):
        """Start the TCP server."""
        # Load model first
        self.planner.load_model()
        
        # Start server
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind((self.host, self.port))
        server_socket.listen(5)
        
        print(f"\n{'='*50}")
        print(f"  High Level Planner Server")
        print(f"  Listening on {self.host}:{self.port}")
        print(f"  Precision: {self.planner.precision}")
        print(f"  Device: {self.planner.device}")
        print(f"{'='*50}\n")
        
        while True:
            conn, addr = server_socket.accept()
            print(f"[Server] Connection from {addr}")
            
            try:
                self._handle_connection(conn)
            except Exception as e:
                print(f"[Server] Error handling connection: {e}")
            finally:
                conn.close()
    
    def _handle_connection(self, conn):
        """Handle a single client connection."""
        # Receive data size
        size_data = conn.recv(8)
        if not size_data:
            return
        size = int.from_bytes(size_data, 'big')
        
        # Receive data
        data = b''
        while len(data) < size:
            packet = conn.recv(4096)
            if not packet:
                break
            data += packet
        
        # Parse request
        request_dict = json.loads(data.decode())
        request = PlannerRequest.from_dict(request_dict)
        
        print(f"[Server] Task: {request.task}")
        print(f"[Server] Current room: {request.robot_state.current_room}")
        print(f"[Server] Feedback: {request.feedback.reason}")
        
        # Generate plan
        response = self.planner.plan(request)
        
        print(f"[Server] Generated plan in {response.generation_time:.2f}s")
        print(f"[Server] Waypoints: {response.waypoints}")
        
        # Send response
        response_dict = asdict(response)
        response_bytes = json.dumps(response_dict).encode()
        
        conn.sendall(len(response_bytes).to_bytes(8, 'big'))
        conn.sendall(response_bytes)


# ==================== Client Helper ====================

class HighLevelClient:
    """Client to communicate with high-level server."""
    
    def __init__(self, host: str = "localhost", port: int = 12345):
        self.host = host
        self.port = port
    
    def request_plan(
        self,
        scene_graph: Dict,
        robot_state: Dict,
        task: str,
        feedback: Dict,
    ) -> PlannerResponse:
        """Send planning request and get response."""
        request = {
            "scene_graph": scene_graph,
            "robot_state": robot_state,
            "task": task,
            "feedback": feedback,
        }
        
        # Connect and send
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((self.host, self.port))
        
        try:
            # Send request
            request_bytes = json.dumps(request).encode()
            sock.sendall(len(request_bytes).to_bytes(8, 'big'))
            sock.sendall(request_bytes)
            
            # Receive response
            size_data = sock.recv(8)
            size = int.from_bytes(size_data, 'big')
            
            data = b''
            while len(data) < size:
                packet = sock.recv(4096)
                if not packet:
                    break
                data += packet
            
            response_dict = json.loads(data.decode())
            return PlannerResponse(**response_dict)
            
        finally:
            sock.close()


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="High Level Navigation Planner Server")
    parser.add_argument("--host", type=str, default="localhost", help="Server host")
    parser.add_argument("--port", type=int, default=12345, help="Server port")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2-VL-7B-Instruct", help="Model name")
    parser.add_argument("--precision", type=str, default="4bit", 
                        choices=["fp16", "8bit", "4bit"],
                        help="Model precision: fp16 (full), 8bit, or 4bit (default)")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "cpu"],
                        help="Device to run model on: cuda (default) or cpu")
    args = parser.parse_args()
    
    planner = HighLevelPlanner(
        model_name=args.model, 
        precision=args.precision,
        device=args.device
    )
    server = HighLevelServer(planner, host=args.host, port=args.port)
    server.start()


if __name__ == "__main__":
    main()
