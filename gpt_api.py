#!/usr/bin/env python3
"""
High Level Navigation Planner Server (Enhanced)

Supports multiple backends:
- OpenAI GPT-4o / GPT-4-turbo
- Anthropic Claude
- Local Qwen2-VL (optional)

Communication: TCP Socket (JSON)

command line usage:
python gpt_api.py --backend openai --port 12345
"""

import socket
import json
import argparse
import time
import os
import math
from dataclasses import dataclass, asdict, field
from typing import Optional, Dict, List, Tuple, Any
from collections import deque


# ==================== Data Classes ====================

@dataclass
class SceneGraph:
    nodes: List[Dict]
    edges: List[Dict]
    objects: List[Dict] = None
    hazards: List[Dict] = None
    routing: Dict = None

    def __post_init__(self):
        if self.objects is None:
            self.objects = []
        if self.hazards is None:
            self.hazards = []
        if self.routing is None:
            self.routing = {}

    def to_text(self) -> str:
        lines = ["=== SCENE GRAPH ==="]

        lines.append("\n[Locations]")
        for node in self.nodes:
            pos = node.get("position", [0, 0])
            desc = node.get("description", "")
            lines.append(f"  • {node['id']} ({node.get('type', 'unknown')}): {desc}")

        lines.append("\n[Connections]")
        for edge in self.edges:
            lines.append(f"  • {edge['from']} ↔ {edge['to']} ({edge.get('direction', '')})")

        if self.routing:
            lines.append("\n[Routing Paths]")
            if "primary_path" in self.routing:
                lines.append(f"  • Primary:     {' → '.join(self.routing['primary_path'])}")
            if "alternative_path" in self.routing:
                lines.append(f"  • Alternative: {' → '.join(self.routing['alternative_path'])}")
            if "decision_point" in self.routing:
                lines.append(f"  • Decision point: {self.routing['decision_point']} (choose direction here)")
            if "replan_hint" in self.routing:
                lines.append(f"\n  [Replan Hint] {self.routing['replan_hint']}")

        return "\n".join(lines)

    def find_node_by_name(self, name: str) -> Optional[Dict]:
        name_lower = name.lower()
        for node in self.nodes:
            if node["id"].lower() == name_lower:
                return node
        for node in self.nodes:
            if name_lower in node["id"].lower() or node["id"].lower() in name_lower:
                return node
        for obj in self.objects:
            if name_lower in obj["id"].lower() or obj["id"].lower() in name_lower:
                return obj
        return None

    def get_node_position(self, node_id: str) -> Optional[List[float]]:
        """Get position of a node by ID."""
        node = self.find_node_by_name(node_id)
        if node:
            return node.get("position", None)
        return None

    def get_all_paths(self, start: str, end: str, blocked_edges: List[Tuple[str, str]] = None) -> List[List[str]]:
        """Find ALL simple paths from start to end using DFS, optionally avoiding blocked edges.
        
        Returns a list of paths, each path is a list of node IDs.
        Paths are sorted by length (shortest first).
        """
        adj = {}
        for node in self.nodes:
            adj[node["id"]] = []

        blocked_set = set()
        if blocked_edges:
            for frm, to in blocked_edges:
                blocked_set.add((frm, to))
                blocked_set.add((to, frm))

        for edge in self.edges:
            e_from, e_to = edge["from"], edge["to"]
            if (e_from, e_to) not in blocked_set:
                if e_from in adj:
                    adj[e_from].append(e_to)
                if e_to in adj:
                    adj[e_to].append(e_from)

        if start not in adj or end not in adj:
            return []

        all_paths = []
        stack = [(start, [start])]
        while stack:
            current, path = stack.pop()
            if current == end:
                all_paths.append(path)
                continue
            for neighbor in adj.get(current, []):
                if neighbor not in path:  # avoid cycles
                    stack.append((neighbor, path + [neighbor]))

        # Sort by path length (shortest first)
        all_paths.sort(key=lambda p: len(p))
        return all_paths

    def get_path_description(self, start: str, end: str, blocked_edges: List[Tuple[str, str]] = None) -> str:
        """BFS path finding, optionally avoiding blocked edges."""
        adj = {}
        for node in self.nodes:
            adj[node["id"]] = []

        blocked_set = set()
        if blocked_edges:
            for frm, to in blocked_edges:
                blocked_set.add((frm, to))
                blocked_set.add((to, frm))

        for edge in self.edges:
            e_from, e_to = edge["from"], edge["to"]
            if (e_from, e_to) not in blocked_set:
                if e_from in adj:
                    adj[e_from].append(e_to)
                if e_to in adj:
                    adj[e_to].append(e_from)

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

        return f"No path available from {start} to {end} (all routes blocked)"


@dataclass
class RobotState:
    position: Tuple[float, float]
    heading: float
    current_room: str
    facing: str = ""

    def to_text(self) -> str:
        direction = self.facing if self.facing else self._heading_to_direction(self.heading * 57.3)
        return (
            f"=== ROBOT STATE ===\n"
            f"  Position: ({self.position[0]:.2f}, {self.position[1]:.2f})\n"
            f"  Facing: {direction}\n"
            f"  Current Location: {self.current_room}"
        )

    def _heading_to_direction(self, deg: float) -> str:
        if -45 <= deg < 45:   return "East"
        elif 45 <= deg < 135: return "North"
        elif -135 <= deg < -45: return "South"
        else: return "West"


@dataclass
class LowLevelFeedback:
    need_replan: bool = False
    reason: str = "OK"
    stuck_level: float = 0.0
    slip_level: float = 0.0
    rough_level: float = 0.0
    anomaly_type: str = "none"
    anomaly_confidence: float = 0.0
    message: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "LowLevelFeedback":
        known_fields = {
            'need_replan', 'reason', 'stuck_level', 'slip_level',
            'rough_level', 'anomaly_type', 'anomaly_confidence', 'message'
        }
        known = {k: v for k, v in data.items() if k in known_fields}
        extra = {k: v for k, v in data.items() if k not in known_fields}
        return cls(**known, extra=extra)

    def to_text(self) -> str:
        if not self.need_replan:
            return "Low-Level Status: OK (executing normally)"

        lines = ["=== LOW-LEVEL ALERT ==="]
        lines.append(f"  Issue: {self.reason}")

        if self.anomaly_type and self.anomaly_type != "none":
            lines.append(f"  Anomaly Type: {self.anomaly_type.upper()}")
            if self.anomaly_confidence > 0:
                lines.append(f"  Confidence: {self.anomaly_confidence:.0%}")

        if self.slip_level > 0:
            lines.append(f"  Slip Risk: {self.slip_level:.0%} - Floor may be slippery!")
        if self.stuck_level > 0:
            lines.append(f"  Stuck Risk: {self.stuck_level:.0%} - Rough terrain detected!")
        if self.rough_level > 0:
            lines.append(f"  Rough Terrain: {self.rough_level:.0%}")
        if self.message:
            lines.append(f"  Details: {self.message}")

        return "\n".join(lines)


@dataclass
class PlannerRequest:
    scene_graph: SceneGraph
    robot_state: RobotState
    task: str
    feedback: LowLevelFeedback

    @classmethod
    def from_dict(cls, data: dict) -> "PlannerRequest":
        sg_data = data.get("scene_graph", {"nodes": [], "edges": []})
        rs_data = data.get("robot_state", {"position": [0, 0], "heading": 0, "current_room": "unknown"})
        fb_data = data.get("feedback", {"need_replan": False, "reason": "initial_plan"})

        position = rs_data.get("position", [0, 0])
        if isinstance(position, list):
            position = tuple(position)

        return cls(
            scene_graph=SceneGraph(
                nodes=sg_data.get("nodes", []),
                edges=sg_data.get("edges", []),
                objects=sg_data.get("objects", []),
                hazards=sg_data.get("hazards", []),
                routing=sg_data.get("routing", {}),
            ),
            robot_state=RobotState(
                position=position,
                heading=rs_data.get("heading", 0),
                current_room=rs_data.get("current_room", "unknown"),
                facing=rs_data.get("facing", ""),
            ),
            task=data.get("task", "navigate"),
            feedback=LowLevelFeedback.from_dict(fb_data),
        )


@dataclass
class PlannerResponse:
    instruction: str
    waypoints: List[str]
    success: bool
    error: Optional[str] = None
    generation_time: float = 0.0


# ==================== System Prompt ====================

SYSTEM_PROMPT = """You are a navigation planner for a humanoid robot walking through an indoor warehouse.

## Your Role
Generate a sequence of SHORT, atomic movement commands that the robot executes one at a time.
The robot has a front-facing camera and can only see what is directly ahead. It cannot see side corridors or rooms until it turns to face them.

## Critical Constraints
- The robot sees through a NARROW front camera. It does NOT have a bird's-eye view.
- The robot cannot identify "intersections" from far away — it only sees a corridor stretching ahead, or a wall ahead.
- Each command must describe ONE simple action the robot can verify from its current camera view.
- Use ONLY what the robot can physically see: walls, open space ahead, floor, obstacles, corridor end.

## Command Format
Generate a NUMBERED LIST of short commands. Each command is ONE atomic action:

Movement commands (robot walks while executing):
  - "Walk forward" — walk straight ahead (use when path is clear ahead)
  - "Walk forward until the corridor opens up on your [left/right]" — walk until a side passage appears

Turning commands (robot turns in place, then waits for next command):
  - "Turn left" — rotate 90° left
  - "Turn right" — rotate 90° right  
  - "Turn around" — rotate 180°

Stop command:
  - "Stop, you have arrived" — destination reached

## Step Limit
- Generate AT MOST 4 steps (including the final "Stop" command)
- If the path is long, combine straight segments (e.g., just say "Walk forward" instead of splitting into multiple walk commands)
- Prioritize turns and key decision points; merge consecutive forward walks

## Important Rules
1. NEVER say "go to the intersection" — the robot cannot identify intersections from afar
2. NEVER use location names (like "aisle_north") in commands — the robot doesn't know these names
3. NEVER combine turn + walk in one command (wrong: "turn left and walk forward")
4. Each command must be executable with ONLY the current camera view

## Path Selection Rules
- You will be given ALL available paths to the destination.
- If the user has a preference (e.g., "I prefer exit_east"), choose the path that matches the preference.
- If no preference is stated, choose the shortest path.
- When replanning, you MUST choose a DIFFERENT path from the one that failed. Use the remaining available paths.

## When Replanning
The robot encountered a terrain problem and needs a DIFFERENT route.
- You will be given a list of BLOCKED PATHS — edges in the scene graph that are hazardous.
- You will also be given the REMAINING AVAILABLE PATHS after removing blocked edges.
- Your first command should reorient the robot toward the alternative path.
- Do NOT route through any blocked edge.

## Output Format
Your response must have EXACTLY two parts separated by "---":

PART 1: Numbered command list (one command per line)
PART 2: "WAYPOINTS:" line with scene graph location IDs in order

## Example Output
1. Walk forward until the corridor opens up on your left
2. Turn left
3. Walk forward until you near a wall ahead
4. Stop, you have arrived
---
WAYPOINTS: start_area, corridor_main, west_wing, exit_west
"""


# ==================== Planner Backends ====================

class OpenAIPlanner:
    def __init__(self, model: str = "gpt-4o", api_key: str = None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = model
        print(f"[OpenAIPlanner] Initialized with model: {model}")

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            max_tokens=512,
            temperature=0.3,
        )
        return response.choices[0].message.content


class ClaudePlanner:
    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str = None):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        print(f"[ClaudePlanner] Initialized with model: {model}")

    def generate(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text


class LocalQwenPlanner:
    def __init__(self, model_name: str = "Qwen/Qwen2-VL-7B-Instruct", device: str = "cuda"):
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        self.device = device
        print(f"[LocalQwenPlanner] Loading model: {model_name}")
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype,
            device_map="auto" if device != "cpu" else "cpu",
            trust_remote_code=True, low_cpu_mem_usage=True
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
            outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.3)
        return self.processor.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0]


# ==================== High Level Planner ====================

class HighLevelPlanner:
    def __init__(self, backend: str = "openai", model: str = None, api_key: str = None, device: str = "cuda"):
        self.backend_name = backend

        if backend == "openai":
            self.backend = OpenAIPlanner(model=model or "gpt-4o", api_key=api_key)
        elif backend == "claude":
            self.backend = ClaudePlanner(model=model or "claude-sonnet-4-20250514", api_key=api_key)
        elif backend == "local":
            self.backend = LocalQwenPlanner(model_name=model or "Qwen/Qwen2-VL-7B-Instruct", device=device)
        else:
            raise ValueError(f"Unknown backend: {backend}. Use: openai, claude, or local")

        # --- Blocked path tracking (accumulated across replans within a task) ---
        self.blocked_paths: List[Dict[str, Any]] = []
        # Each entry: {"from": str, "to": str, "reason": str, "position": (x, y)}
        self._current_task: Optional[str] = None
        self._last_waypoints: List[str] = []  # waypoints from most recent plan

    def clear_blocked_paths(self):
        """Clear blocked paths. Call when starting a completely new task."""
        self.blocked_paths = []
        self._current_task = None
        self._last_waypoints = []
        print("[Planner] Blocked paths cleared")

    def plan(self, request: PlannerRequest) -> PlannerResponse:
        start_time = time.time()
        try:
            # Reset blocked paths if task changed (new navigation goal)
            if not request.feedback.need_replan:
                if request.task != self._current_task:
                    self.blocked_paths = []
                    self._last_waypoints = []
                    self._current_task = request.task
                    print(f"[Planner] New task detected, blocked paths reset")

            # If replanning, infer and record the blocked edge
            if request.feedback.need_replan:
                blocked_edge = self._infer_blocked_edge(
                    request.robot_state, request.scene_graph, request.feedback
                )
                if blocked_edge:
                    # Avoid duplicate entries for the same edge
                    existing = {(b["from"], b["to"]) for b in self.blocked_paths}
                    edge_key = (blocked_edge["from"], blocked_edge["to"])
                    reverse_key = (blocked_edge["to"], blocked_edge["from"])
                    if edge_key not in existing and reverse_key not in existing:
                        self.blocked_paths.append(blocked_edge)
                        print(f"[Planner] Blocked edge added: {blocked_edge['from']} → {blocked_edge['to']} ({blocked_edge['reason']})")
                    else:
                        print(f"[Planner] Edge already blocked: {blocked_edge['from']} → {blocked_edge['to']}")

                print(f"[Planner] Total blocked paths: {len(self.blocked_paths)}")
                for bp in self.blocked_paths:
                    print(f"  ✗ {bp['from']} → {bp['to']} ({bp['reason']})")

            prompt = self._build_prompt(request)

            print(f"\n{'='*60}")
            print(f"[Planner] Task: {request.task}")
            print(f"[Planner] Robot at: {request.robot_state.current_room}")
            print(f"[Planner] Replan: {request.feedback.need_replan} ({request.feedback.reason})")
            print(f"[Planner] Blocked paths: {len(self.blocked_paths)}")
            print(f"{'='*60}")
            print(f"[Planner] PROMPT:\n{prompt}")
            print(f"{'='*60}\n")

            response_text = self.backend.generate(prompt)
            waypoints = self._extract_waypoints(response_text, request.scene_graph)
            clean_instruction = self._clean_instruction(response_text)
            generation_time = time.time() - start_time

            print(f"[Planner] Done in {generation_time:.2f}s")
            print(f"[Planner] Waypoints: {waypoints}")
            print(f"[Planner] Instruction:\n{clean_instruction}\n")

            # Save waypoints for next replan's blocked edge inference
            if waypoints:
                self._last_waypoints = waypoints

            return PlannerResponse(
                instruction=clean_instruction,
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

    # -------------------- Blocked Edge Inference --------------------

    def _infer_blocked_edge(
        self, robot_state: "RobotState", scene_graph: "SceneGraph",
        feedback: "LowLevelFeedback"
    ) -> Optional[Dict[str, Any]]:
        """Infer which scene graph edge the robot failed on.
        
        Strategy: Find which segment of the previous plan's waypoints the robot
        is closest to (by position), then block the FORWARD edge of that segment.
        This avoids dependence on current_room accuracy.
        
        Example: waypoints = [A, B, C, D], robot is between B and C
                 → robot was heading toward C, so block B→C (or C→D if past C).
        
        Fallback: nearest edge midpoint to robot position.
        """
        pos = robot_state.position
        reason = feedback.reason if feedback.reason != "OK" else "terrain_hazard"

        # --- Strategy 1: Position-based waypoint progress ---
        if self._last_waypoints and len(self._last_waypoints) >= 2:
            # Find which waypoint the robot is closest to
            min_dist = float('inf')
            closest_idx = 0
            for i, wp_id in enumerate(self._last_waypoints):
                wp_pos = scene_graph.get_node_position(wp_id)
                if wp_pos is None:
                    continue
                dist = math.sqrt((pos[0] - wp_pos[0]) ** 2 + (pos[1] - wp_pos[1]) ** 2)
                if dist < min_dist:
                    min_dist = dist
                    closest_idx = i

            # Determine which edge to block:
            # If closest to waypoint[i], the robot was heading toward waypoint[i] or waypoint[i+1]
            # We need to figure out if the robot has PASSED waypoint[i] or is APPROACHING it.
            
            # Check: is the robot closer to the segment BEFORE closest or AFTER closest?
            # Block the forward edge (the one ahead of the robot along the plan).
            
            block_from_idx = closest_idx
            block_to_idx = closest_idx + 1
            
            # If closest to the last waypoint, block the edge leading into it
            if block_to_idx >= len(self._last_waypoints):
                block_from_idx = closest_idx - 1
                block_to_idx = closest_idx
            
            # Extra check: if robot is clearly past closest_idx toward closest_idx+1,
            # block closest_idx → closest_idx+1. Otherwise also block that edge since
            # the robot was heading that direction per the plan.
            
            if 0 <= block_from_idx and block_to_idx < len(self._last_waypoints):
                wp_from = self._last_waypoints[block_from_idx]
                wp_to = self._last_waypoints[block_to_idx]
                
                # Verify edge exists in scene graph
                edge_exists = False
                for edge in scene_graph.edges:
                    if (edge["from"] == wp_from and edge["to"] == wp_to) or \
                       (edge["to"] == wp_from and edge["from"] == wp_to):
                        edge_exists = True
                        break
                
                if edge_exists:
                    print(f"[Planner] Blocked edge inferred from plan progress: "
                          f"{wp_from} → {wp_to} (robot closest to waypoint[{closest_idx}]={self._last_waypoints[closest_idx]}, "
                          f"dist={min_dist:.2f}m)")
                    return {
                        "from": wp_from,
                        "to": wp_to,
                        "reason": reason,
                        "position": (pos[0], pos[1]),
                        "distance": round(min_dist, 2),
                    }

        # --- Strategy 2: Fallback — nearest PLAN edge by segment distance ---
        # For each consecutive pair in waypoints, compute distance from robot to the line segment.
        if self._last_waypoints and len(self._last_waypoints) >= 2:
            best_seg = None
            best_seg_dist = float('inf')
            
            for i in range(len(self._last_waypoints) - 1):
                wp_a = self._last_waypoints[i]
                wp_b = self._last_waypoints[i + 1]
                pos_a = scene_graph.get_node_position(wp_a)
                pos_b = scene_graph.get_node_position(wp_b)
                if pos_a is None or pos_b is None:
                    continue
                
                # Point-to-segment distance
                seg_dist = self._point_to_segment_dist(pos, pos_a, pos_b)
                if seg_dist < best_seg_dist:
                    best_seg_dist = seg_dist
                    best_seg = (wp_a, wp_b)
            
            if best_seg and best_seg_dist < 10.0:
                print(f"[Planner] Blocked edge inferred from nearest plan segment: "
                      f"{best_seg[0]} → {best_seg[1]} (seg_dist={best_seg_dist:.2f}m)")
                return {
                    "from": best_seg[0],
                    "to": best_seg[1],
                    "reason": reason,
                    "position": (pos[0], pos[1]),
                    "distance": round(best_seg_dist, 2),
                }

        # --- Strategy 3: Last resort — nearest edge midpoint in entire graph ---
        best_edge = None
        best_dist = float('inf')

        for edge in scene_graph.edges:
            from_pos = scene_graph.get_node_position(edge["from"])
            to_pos = scene_graph.get_node_position(edge["to"])
            if from_pos is None or to_pos is None:
                continue

            mid_x = (from_pos[0] + to_pos[0]) / 2
            mid_y = (from_pos[1] + to_pos[1]) / 2
            dist = math.sqrt((pos[0] - mid_x) ** 2 + (pos[1] - mid_y) ** 2)

            if dist < best_dist:
                best_dist = dist
                best_edge = edge

        if best_edge and best_dist < 15.0:
            print(f"[Planner] Blocked edge inferred from proximity: "
                  f"{best_edge['from']} → {best_edge['to']} (dist={best_dist:.2f}m)")
            return {
                "from": best_edge["from"],
                "to": best_edge["to"],
                "reason": reason,
                "position": (pos[0], pos[1]),
                "distance": round(best_dist, 2),
            }

        print(f"[Planner] WARNING: Could not infer blocked edge")
        return None

    @staticmethod
    def _point_to_segment_dist(
        p: Tuple[float, float],
        a: List[float],
        b: List[float],
    ) -> float:
        """Compute shortest distance from point p to line segment a-b."""
        ax, ay = a[0], a[1]
        bx, by = b[0], b[1]
        px, py = p[0], p[1]

        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy

        if length_sq < 1e-10:
            return math.sqrt((px - ax) ** 2 + (py - ay) ** 2)

        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
        proj_x = ax + t * dx
        proj_y = ay + t * dy

        return math.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)

    # -------------------- Prompt Building --------------------

    @staticmethod
    def _extract_user_preference(task: str) -> Optional[str]:
        """Extract user preference from task string.
        
        Supports patterns like:
          - "I prefer the exit_east"
          - "I prefer exit_east"
          - "prefer exit_east"
          - "via exit_east"
          - "through exit_east"
        
        Returns the preferred keyword (e.g., "exit_east") or None.
        """
        task_lower = task.lower()
        
        # Pattern matching for preference keywords
        preference_keywords = ["prefer", "via", "through", "use"]
        for keyword in preference_keywords:
            if keyword in task_lower:
                # Extract the word(s) after the keyword
                idx = task_lower.index(keyword) + len(keyword)
                remaining = task_lower[idx:].strip()
                # Remove common filler words
                for filler in ["the", "a", "an", "to", "go"]:
                    if remaining.startswith(filler + " "):
                        remaining = remaining[len(filler) + 1:].strip()
                # Take the first meaningful token (could be like "exit_east" or "east")
                tokens = remaining.split(",")[0].split(".")[0].strip().split()
                if tokens:
                    return tokens[0]
        
        return None

    @staticmethod
    def _rank_paths_by_preference(paths: List[List[str]], preference: Optional[str]) -> List[List[str]]:
        """Rank paths so that the preferred path comes first.
        
        If preference is given, paths containing a node matching the preference
        are moved to the front. Otherwise, original order (shortest first) is kept.
        """
        if not preference or not paths:
            return paths
        
        pref_lower = preference.lower()
        preferred = []
        others = []
        
        for path in paths:
            # Check if any node in the path matches the preference
            matches = any(pref_lower in node_id.lower() for node_id in path)
            if matches:
                preferred.append(path)
            else:
                others.append(path)
        
        return preferred + others

    @staticmethod
    def _compute_relative_directions(facing: str) -> Dict[str, str]:
        """Compute left/right/forward/behind relative to robot's facing direction.
        
        Convention (looking from above):
          Facing North: left=West,  right=East
          Facing East:  left=North, right=South  
          Facing South: left=East,  right=West
          Facing West:  left=South, right=North
        """
        mapping = {
            "North": {"forward": "North", "behind": "South", "left": "West",  "right": "East"},
            "East":  {"forward": "East",  "behind": "West",  "left": "North", "right": "South"},
            "South": {"forward": "South", "behind": "North", "left": "East",  "right": "West"},
            "West":  {"forward": "West",  "behind": "East",  "left": "South", "right": "North"},
        }
        return mapping.get(facing, mapping["North"])

    def _build_prompt(self, request: PlannerRequest) -> str:
        destination = self._extract_destination(request.task, request.scene_graph)
        preference = self._extract_user_preference(request.task)

        # Compute relative directions for the robot
        facing = request.robot_state.facing
        if not facing:
            facing = request.robot_state._heading_to_direction(request.robot_state.heading * 57.3)
        rel_dirs = self._compute_relative_directions(facing)

        parts = [
            request.scene_graph.to_text(),
            "",
            request.robot_state.to_text(),
            "",
            "=== RELATIVE DIRECTIONS (from robot's perspective) ===",
            f"  Robot is facing: {facing}",
            f"  Forward = {rel_dirs['forward']}",
            f"  Behind  = {rel_dirs['behind']}",
            f"  Left    = {rel_dirs['left']}",
            f"  Right   = {rel_dirs['right']}",
            "",
            "=== TASK ===",
            f"Task: {request.task}",
        ]

        if destination:
            parts.append(f"Destination: {destination}")

        if preference:
            parts.append(f"User Preference: prefer route through '{preference}'")

        parts.append("")

        if request.feedback.need_replan:
            # --- Replan mode: show feedback + blocked paths + remaining available paths ---
            parts.append(request.feedback.to_text())
            parts.append("")
            parts.append("REPLAN REQUIRED:")
            parts.append(f"  - Robot is currently at: {request.robot_state.current_room}")
            parts.append(f"  - Facing: {facing}")
            parts.append(f"  - The previous path FAILED due to: {request.feedback.reason}")

            # Show all blocked paths
            if self.blocked_paths:
                parts.append("")
                parts.append("BLOCKED PATHS (hazardous — do NOT route through these):")
                for bp in self.blocked_paths:
                    parts.append(f"  ✗ {bp['from']} ↔ {bp['to']}  (hazard: {bp['reason']})")

            # Show remaining available paths (excluding blocked edges)
            if destination:
                blocked_edges = [(bp["from"], bp["to"]) for bp in self.blocked_paths]
                available_paths = request.scene_graph.get_all_paths(
                    request.robot_state.current_room, destination,
                    blocked_edges=blocked_edges
                )

                parts.append("")
                if available_paths:
                    parts.append(f"REMAINING AVAILABLE PATHS ({len(available_paths)} found):")
                    for i, path in enumerate(available_paths):
                        label = "★ RECOMMENDED" if i == 0 else ""
                        parts.append(f"  Path {i+1}: {' → '.join(path)}  {label}")
                    parts.append("")
                    parts.append("Use the RECOMMENDED path (Path 1) above.")
                else:
                    parts.append("WARNING: No available paths to destination! All routes are blocked.")

            parts.append("")
            parts.append("Instructions for replanning:")
            parts.append("  - First command should reorient the robot (Turn around / Turn left / Turn right)")
            parts.append("  - Follow the recommended available path above")
            parts.append("  - Do NOT route through any blocked edge")

        else:
            # --- Normal planning mode: show ALL paths, ranked by preference ---
            if destination:
                all_paths = request.scene_graph.get_all_paths(
                    request.robot_state.current_room, destination
                )
                ranked_paths = self._rank_paths_by_preference(all_paths, preference)

                if ranked_paths:
                    parts.append(f"AVAILABLE PATHS TO DESTINATION ({len(ranked_paths)} found):")
                    for i, path in enumerate(ranked_paths):
                        if i == 0:
                            reason = f"(matches preference '{preference}')" if preference else "(shortest)"
                            parts.append(f"  Path {i+1} ★ SELECTED: {' → '.join(path)}  {reason}")
                        else:
                            parts.append(f"  Path {i+1}  (alternative): {' → '.join(path)}")
                    parts.append("")
                    parts.append("Follow Path 1 (★ SELECTED) above.")
                else:
                    parts.append(f"No path found from {request.robot_state.current_room} to {destination}.")

            parts.append("Generate a step-by-step navigation plan to reach the destination.")

        parts.append("")
        parts.append("Remember: Your response MUST contain two parts separated by '---'.")
        parts.append("Part 1: Numbered list of atomic commands (one action per line).")
        parts.append("Part 2: 'WAYPOINTS: id1, id2, ...' line with scene graph location IDs in order.")

        return "\n".join(parts)

    def _extract_destination(self, task: str, scene_graph: SceneGraph) -> Optional[str]:
        """Extract the primary destination from the task string.
        
        Heuristic: prefer nodes whose type suggests a final destination
        (outside, goal, destination) over intermediate nodes (exit, aisle, corridor).
        If multiple nodes match, the one with higher priority wins.
        """
        task_lower = task.lower()
        
        # Priority: higher = more likely the final destination
        type_priority = {
            "outside": 10,
            "goal": 10,
            "destination": 10,
            "room": 5,
            "zone": 3,
            "exit": 2,
            "junction": 1,
            "aisle": 1,
            "corridor": 1,
        }
        
        candidates = []
        for node in scene_graph.nodes:
            if node["id"].lower() in task_lower:
                node_type = node.get("type", "unknown").lower()
                priority = type_priority.get(node_type, 0)
                candidates.append((priority, node["id"]))
        
        if candidates:
            # Sort by priority descending, return highest
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]
        
        for obj in scene_graph.objects:
            if obj["id"].lower() in task_lower:
                return obj.get("room", obj["id"])
        return None

    def _extract_waypoints(self, response: str, scene_graph: SceneGraph) -> List[str]:
        """Extract waypoints from response.
        Priority 1: Parse 'WAYPOINTS:' line
        Priority 2: Fallback to scanning for node IDs in text
        """
        node_ids = {n["id"].lower(): n["id"] for n in scene_graph.nodes}

        # --- Priority 1: 从 "WAYPOINTS:" 行解析 ---
        for line in response.split("\n"):
            line_stripped = line.strip()
            if line_stripped.upper().startswith("WAYPOINTS:"):
                wp_text = line_stripped.split(":", 1)[1].strip()
                raw_ids = [w.strip().strip('"').strip("'") for w in wp_text.split(",")]
                waypoints = []
                for raw in raw_ids:
                    raw_lower = raw.lower()
                    if raw_lower in node_ids:
                        wp = node_ids[raw_lower]
                        if wp not in waypoints:
                            waypoints.append(wp)
                if waypoints:
                    return waypoints

        # --- Priority 2: Fallback — 在文本中搜索节点 id ---
        waypoints = []
        response_lower = response.lower()
        node_positions = []
        for node_id_lower, node_id in node_ids.items():
            pos = response_lower.find(node_id_lower)
            if pos != -1:
                node_positions.append((pos, node_id))

        node_positions.sort(key=lambda x: x[0])
        for _, node_id in node_positions:
            if node_id not in waypoints:
                waypoints.append(node_id)

        return waypoints

    def _clean_instruction(self, response_text: str) -> str:
        """Remove the WAYPOINTS: line and '---' separator from the response.
        Returns only the navigation instruction part.
        """
        lines = []
        for line in response_text.split("\n"):
            stripped = line.strip()
            if stripped == "---":
                break  # "---" 之后的都不要
            if stripped.upper().startswith("WAYPOINTS:"):
                continue  # 跳过 WAYPOINTS 行
            lines.append(line)
        return "\n".join(lines).strip()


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
        print(f"  High Level Navigation Planner Server")
        print(f"{'='*60}")
        print(f"  Host:    {self.host}")
        print(f"  Port:    {self.port}")
        print(f"  Backend: {self.planner.backend_name}")
        print(f"{'='*60}")
        print(f"  Waiting for connections...")
        print(f"{'='*60}\n")

        while True:
            conn, addr = server_socket.accept()
            self.request_count += 1
            print(f"\n[Server] Connection #{self.request_count} from {addr}")
            try:
                self._handle_connection(conn)
            except Exception as e:
                import traceback
                traceback.print_exc()
                try:
                    err_resp = PlannerResponse(instruction="", waypoints=[], success=False, error=str(e))
                    resp_bytes = json.dumps(asdict(err_resp)).encode()
                    conn.sendall(len(resp_bytes).to_bytes(8, 'big'))
                    conn.sendall(resp_bytes)
                except:
                    pass
            finally:
                conn.close()

    def _handle_connection(self, conn):
        conn.settimeout(120.0)  # 增加到 120s，给 GPT-4o 足够时间

        size_data = conn.recv(8)
        if not size_data:
            print("[Server] No size data received")
            return
        size = int.from_bytes(size_data, 'big')
        print(f"[Server] Expecting {size} bytes")

        data = b''
        while len(data) < size:
            packet = conn.recv(min(4096, size - len(data)))
            if not packet:
                break
            data += packet

        if len(data) < size:
            print(f"[Server] Incomplete data: got {len(data)}/{size} bytes")
            return

        request_dict = json.loads(data.decode())
        request = PlannerRequest.from_dict(request_dict)

        print(f"[Server] Task: {request.task}")
        print(f"[Server] Robot at: {request.robot_state.current_room}")
        print(f"[Server] Replan: {request.feedback.need_replan} ({request.feedback.reason})")

        response = self.planner.plan(request)

        if response.success:
            print(f"[Server] Plan generated in {response.generation_time:.2f}s")
            print(f"[Server] Waypoints: {' -> '.join(response.waypoints)}")
        else:
            print(f"[Server] Plan failed: {response.error}")

        resp_bytes = json.dumps(asdict(response)).encode()
        try:
            conn.sendall(len(resp_bytes).to_bytes(8, 'big'))
            conn.sendall(resp_bytes)
            print(f"[Server] Response sent ({len(resp_bytes)} bytes)")
        except BrokenPipeError:
            print(f"[Server] ⚠️ Client disconnected before receiving response (BrokenPipeError)")
        except ConnectionResetError:
            print(f"[Server] ⚠️ Client connection reset before receiving response")


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description="High Level Navigation Planner Server")
    parser.add_argument("--host",    type=str, default="localhost")
    parser.add_argument("--port",    type=int, default=12345)
    parser.add_argument("--backend", type=str, default="openai",
                        choices=["openai", "claude", "local"])
    parser.add_argument("--model",   type=str, default=None)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--device",  type=str, default="cuda")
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