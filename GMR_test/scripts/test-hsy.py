from general_motion_retargeting.utils.lafan1 import load_bvh_file
import pprint

template_frames, actual_human_height = load_bvh_file(
    "data/lyl/tpose1-0124lyl.bvh", 
    format="nokov"
)

print("=== Template Frames Info ===")
print(f"Type: {type(template_frames)}")
print(f"Length: {len(template_frames)}")
print(f"\n=== First Frame Info ===")
print(f"Type: {type(template_frames[0])}")

if isinstance(template_frames[0], dict):
    print(f"Keys: {template_frames[0].keys()}")
    print("\n=== First Frame Content (pretty print) ===")
    pprint.pprint(template_frames[0], depth=2)
elif isinstance(template_frames[0], list):
    print(f"List length: {len(template_frames[0])}")
    print(f"First element type: {type(template_frames[0][0])}")
else:
    print(f"Shape: {template_frames[0].shape}")
    print(f"First few values: {template_frames[0][:10]}")