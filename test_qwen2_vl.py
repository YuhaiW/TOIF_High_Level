"""Test script for Qwen2-VL-7B model loading and inference."""

import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import requests
from io import BytesIO


def check_gpu():
    """Check GPU availability and memory."""
    print("=" * 50)
    print("GPU Check")
    print("=" * 50)
    
    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.is_available()}")
        print(f"   GPU count: {torch.cuda.device_count()}")
        print(f"   GPU name: {torch.cuda.get_device_name(0)}")
        
        # Memory info
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   Total memory: {total_mem:.1f} GB")
        
        if total_mem < 16:
            print("⚠️  Warning: Qwen2-VL-7B needs ~16GB VRAM, may need quantization")
    else:
        print("❌ CUDA not available!")
        return False
    
    print()
    return True


def load_model():
    """Load Qwen2-VL-7B model."""
    print("=" * 50)
    print("Loading Qwen2-VL-7B Model")
    print("=" * 50)
    
    model_name = "Qwen/Qwen2-VL-7B-Instruct"
    
    print(f"Loading model: {model_name}")
    print("This may take a few minutes on first run (downloading weights)...")
    print()
    
    # Load processor
    print("[1/2] Loading processor...")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    print("      ✅ Processor loaded")
    
    # Load model
    print("[2/2] Loading model...")
    
    # Check available memory and decide dtype
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    
    if total_mem >= 24:
        # Full precision if enough memory
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        print("      ✅ Model loaded (float16)")
    else:
        # Use 4-bit quantization for lower memory
        print("      Using 4-bit quantization (limited VRAM)...")
        from transformers import BitsAndBytesConfig
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        print("      ✅ Model loaded (4-bit quantized)")
    
    print()
    return model, processor


def test_text_only(model, processor):
    """Test with text-only input."""
    print("=" * 50)
    print("Test 1: Text-only Query")
    print("=" * 50)
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "You are a robot navigation assistant. Given a scene graph with rooms: living_room -> hallway -> bedroom, and current position in living_room, how should I navigate to the bedroom? Give a brief instruction."}
            ]
        }
    ]
    
    # Prepare input
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors="pt").to(model.device)
    
    # Generate
    print("Generating response...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
        )
    
    # Decode
    response = processor.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    
    print(f"\nQuery: Navigation instruction for living_room -> bedroom")
    print(f"Response: {response}")
    print()
    
    return True


def test_with_image(model, processor):
    """Test with image input."""
    print("=" * 50)
    print("Test 2: Image + Text Query")
    print("=" * 50)
    
    # Create a simple test image (or download one)
    try:
        # Try to download a simple image
        url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/200px-PNG_transparency_demonstration_1.png"
        response = requests.get(url, timeout=10)
        image = Image.open(BytesIO(response.content)).convert("RGB")
        print("✅ Test image loaded from web")
    except:
        # Create a simple colored image if download fails
        image = Image.new('RGB', (224, 224), color='blue')
        print("✅ Created simple test image")
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Describe what you see in this image briefly."}
            ]
        }
    ]
    
    # Prepare input
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt"
    ).to(model.device)
    
    # Generate
    print("Generating response...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )
    
    # Decode
    response = processor.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    
    print(f"\nQuery: Describe the image")
    print(f"Response: {response}")
    print()
    
    return True


def test_navigation_prompt(model, processor):
    """Test navigation-style prompt (your use case)."""
    print("=" * 50)
    print("Test 3: Navigation Planning (Your Use Case)")
    print("=" * 50)
    
    # Simulate your input format
    scene_graph = """
Scene Graph:
- Nodes: living_room (0,0), hallway (5,0), bedroom (10,0), kitchen (0,5)
- Edges: living_room--hallway, hallway--bedroom, living_room--kitchen
"""
    
    current_state = """
Current State:
- Position: (0.5, 0.2)
- Current Room: living_room
- Heading: 0.1 rad (facing east)
"""

    task = "Go to the bedroom to pick up a book"
    
    prompt = f"""You are a navigation planner for a humanoid robot.

{scene_graph}

{current_state}

Task: {task}

Based on the scene graph and current position, provide a navigation instruction for the robot. 
Format: Give clear, step-by-step movement commands that can be executed by a mid-level controller.
"""
    
    messages = [
        {"role": "user", "content": [{"type": "text", "text": prompt}]}
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors="pt").to(model.device)
    
    print("Generating navigation plan...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )
    
    response = processor.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    
    print(f"\nTask: {task}")
    print(f"\nNavigation Plan:\n{response}")
    print()
    
    return True


def main():
    print("\n" + "=" * 50)
    print("  Qwen2-VL-7B Test Script")
    print("=" * 50 + "\n")
    
    # Step 1: Check GPU
    if not check_gpu():
        print("Exiting due to no GPU...")
        return
    
    # Step 2: Load model
    try:
        model, processor = load_model()
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        print("\nTry installing: pip install bitsandbytes")
        return
    
    # Step 3: Run tests
    try:
        test_text_only(model, processor)
    except Exception as e:
        print(f"❌ Text test failed: {e}")
    
    try:
        test_with_image(model, processor)
    except Exception as e:
        print(f"❌ Image test failed: {e}")
    
    try:
        test_navigation_prompt(model, processor)
    except Exception as e:
        print(f"❌ Navigation test failed: {e}")
    
    print("=" * 50)
    print("  All tests completed!")
    print("=" * 50)
    
    # Print memory usage
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"\nGPU Memory: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved")


if __name__ == "__main__":
    main()