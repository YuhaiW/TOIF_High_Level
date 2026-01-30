"""
Test client for High Level Navigation Planner Server.
"""

import argparse
from high_level_server import HighLevelClient


def test_normal_navigation():
    """Test normal navigation scenario."""
    print("\n" + "=" * 50)
    print("Test 1: Normal Navigation")
    print("=" * 50)
    
    client = HighLevelClient(host="localhost", port=12345)
    
    # Define scene graph
    scene_graph = {
        "nodes": [
            {"id": "living_room", "type": "room", "position": [0, 0]},
            {"id": "hallway", "type": "corridor", "position": [5, 0]},
            {"id": "bedroom", "type": "room", "position": [10, 0]},
            {"id": "kitchen", "type": "room", "position": [0, 5]},
            {"id": "bathroom", "type": "room", "position": [10, 5]},
        ],
        "edges": [
            {"from": "living_room", "to": "hallway"},
            {"from": "hallway", "to": "bedroom"},
            {"from": "living_room", "to": "kitchen"},
            {"from": "hallway", "to": "bathroom"},
        ]
    }
    
    # Robot state
    robot_state = {
        "position": [0.5, 0.5],
        "heading": 0.0,  # Facing east
        "current_room": "living_room",
    }
    
    # No issues
    feedback = {
        "need_replan": False,
        "reason": "OK",
        "stuck_level": 0.0,
        "slip_level": 0.0,
    }
    
    task = "Go to the bedroom and find a book"
    
    print(f"Task: {task}")
    print(f"Current: {robot_state['current_room']}")
    print("Requesting plan...")
    
    response = client.request_plan(scene_graph, robot_state, task, feedback)
    
    if response.success:
        print(f"\n✅ Plan generated in {response.generation_time:.2f}s")
        print(f"Waypoints: {response.waypoints}")
        print(f"\nNavigation Instructions:\n{response.instruction}")
    else:
        print(f"\n❌ Failed: {response.error}")


def test_stuck_replan():
    """Test replanning after getting stuck."""
    print("\n" + "=" * 50)
    print("Test 2: Replan After Getting Stuck")
    print("=" * 50)
    
    client = HighLevelClient(host="localhost", port=12345)
    
    scene_graph = {
        "nodes": [
            {"id": "living_room", "type": "room", "position": [0, 0]},
            {"id": "hallway", "type": "corridor", "position": [5, 0]},
            {"id": "bedroom", "type": "room", "position": [10, 0]},
            {"id": "kitchen", "type": "room", "position": [0, 5]},
            {"id": "back_hallway", "type": "corridor", "position": [5, 5]},
        ],
        "edges": [
            {"from": "living_room", "to": "hallway"},
            {"from": "hallway", "to": "bedroom"},
            {"from": "living_room", "to": "kitchen"},
            {"from": "kitchen", "to": "back_hallway"},
            {"from": "back_hallway", "to": "bedroom"},
        ]
    }
    
    robot_state = {
        "position": [3.0, 0.2],
        "heading": 0.0,
        "current_room": "hallway",
    }
    
    # Robot is stuck!
    feedback = {
        "need_replan": True,
        "reason": "STUCK",
        "stuck_level": 0.85,
        "slip_level": 0.0,
    }
    
    task = "Go to the bedroom"
    
    print(f"Task: {task}")
    print(f"Current: {robot_state['current_room']}")
    print(f"Issue: STUCK (level: 85%)")
    print("Requesting alternative plan...")
    
    response = client.request_plan(scene_graph, robot_state, task, feedback)
    
    if response.success:
        print(f"\n✅ Alternative plan generated in {response.generation_time:.2f}s")
        print(f"Waypoints: {response.waypoints}")
        print(f"\nNavigation Instructions:\n{response.instruction}")
    else:
        print(f"\n❌ Failed: {response.error}")


def test_slipping_terrain():
    """Test replanning due to slippery terrain."""
    print("\n" + "=" * 50)
    print("Test 3: Slippery Terrain Detected")
    print("=" * 50)
    
    client = HighLevelClient(host="localhost", port=12345)
    
    scene_graph = {
        "nodes": [
            {"id": "entrance", "type": "room", "position": [0, 0]},
            {"id": "wet_floor_area", "type": "hazard", "position": [3, 0]},
            {"id": "office", "type": "room", "position": [6, 0]},
            {"id": "side_corridor", "type": "corridor", "position": [0, 3]},
        ],
        "edges": [
            {"from": "entrance", "to": "wet_floor_area"},
            {"from": "wet_floor_area", "to": "office"},
            {"from": "entrance", "to": "side_corridor"},
            {"from": "side_corridor", "to": "office"},
        ]
    }
    
    robot_state = {
        "position": [2.5, 0.1],
        "heading": 0.0,
        "current_room": "wet_floor_area",
    }
    
    # Robot is slipping
    feedback = {
        "need_replan": True,
        "reason": "SLIPPING",
        "stuck_level": 0.0,
        "slip_level": 0.72,
    }
    
    task = "Navigate to the office safely"
    
    print(f"Task: {task}")
    print(f"Current: {robot_state['current_room']}")
    print(f"Issue: SLIPPING (level: 72%)")
    print("Requesting safer route...")
    
    response = client.request_plan(scene_graph, robot_state, task, feedback)
    
    if response.success:
        print(f"\n✅ Safer route planned in {response.generation_time:.2f}s")
        print(f"Waypoints: {response.waypoints}")
        print(f"\nNavigation Instructions:\n{response.instruction}")
    else:
        print(f"\n❌ Failed: {response.error}")


def main():
    parser = argparse.ArgumentParser(description="Test High Level Planner Client")
    parser.add_argument("--test", type=int, choices=[1, 2, 3, 0], default=0,
                       help="Test number (0 = all tests)")
    args = parser.parse_args()
    
    print("\n" + "=" * 50)
    print("  High Level Planner Client Tests")
    print("=" * 50)
    
    if args.test == 0 or args.test == 1:
        test_normal_navigation()
    
    if args.test == 0 or args.test == 2:
        test_stuck_replan()
    
    if args.test == 0 or args.test == 3:
        test_slipping_terrain()
    
    print("\n" + "=" * 50)
    print("  All tests completed!")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()