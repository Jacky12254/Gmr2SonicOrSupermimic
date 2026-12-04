"""
BVH Online Retargeting Script
Receives real-time motion capture data from Nokov Xingying system
and retargets to robot using GMR (General Motion Retargeting)
"""

import threading
import argparse
import time
import sys
import numpy as np

# Import Nokov client
from nokovclient import setup_nokov, run_client

# Import GMR components
try:
    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    from general_motion_retargeting import RobotMotionViewer
except ImportError as e:
    print(f"Error importing GMR: {e}")
    print("Make sure GMR is installed and in your PYTHON_PATH")
    sys.exit(1)


class BVHOnlineRetargeting:
    """
    Online retargeting system that receives motion capture data
    and retargets to robot in real-time.
    """
    
    def __init__(self, args):
        self.args = args
        self.client = None
        self.retarget = None
        self.viewer = None
        self.is_running = False
        
    def setup(self):
        """Initialize all components."""
        print("=" * 60)
        print("BVH Online Retargeting System")
        print("=" * 60)
        
        # Setup Nokov client
        print(f"\n[1/3] Setting up Nokov client...")
        print(f"  - Number of trackers: {self.args.num_trackers}")
        print(f"  - Topic prefix: {self.args.topic_prefix}")
        
        self.client = setup_nokov(
            num_trackers=self.args.num_trackers,
            topic_prefix=self.args.topic_prefix
        )
        
        if not self.client:
            print("ERROR: Failed to setup Nokov client")
            return False
        
        # Start ROS2 client thread
        self.client_thread = threading.Thread(target=run_client, args=(self.client,))
        self.client_thread.daemon = True
        self.client_thread.start()
        print("  ✓ Nokov client initialized")
        
        # Wait for connection
        print("\n[2/3] Waiting for motion capture data...")
        timeout = 30  # 30 seconds timeout
        start_time = time.time()
        
        while not self.client.connected():
            if time.time() - start_time > timeout:
                print(f"ERROR: No data received after {timeout} seconds")
                print("Please check:")
                print("  1. Xingying software is running and streaming")
                print("  2. ROS2 topics are being published")
                print("  3. Topic names match (default: /tracker0/pose, /tracker1/pose, ...)")
                return False
            
            time.sleep(0.5)
            print("  Waiting for trackers...", end="\r")
        
        print(f"\n  ✓ Connected! Receiving data from trackers")
        
        # Setup GMR retargeting
        print(f"\n[3/3] Setting up motion retargeting...")
        print(f"  - Source: {self.args.src_human}")
        print(f"  - Target robot: {self.args.robot}")
        print(f"  - Human height: {self.args.actual_human_height}m")
        
        try:
            self.retarget = GMR(
                src_human=self.args.src_human,
                tgt_robot=self.args.robot,
                actual_human_height=self.args.actual_human_height,
            )
            print("  ✓ GMR retargeting initialized")
        except Exception as e:
            print(f"ERROR: Failed to initialize GMR: {e}")
            return False
        
        # Setup viewer if enabled
        if self.args.enable_viewer:
            try:
                print(f"\n[4/3] Setting up motion viewer...")
                self.viewer = RobotMotionViewer(robot_type=self.args.robot)
                print("  ✓ Viewer initialized")
            except Exception as e:
                print(f"WARNING: Failed to initialize viewer: {e}")
                print("  Continuing without visualization...")
                self.viewer = None
        else:
            print("\n  Viewer disabled (use --enable_viewer to enable)")
        
        print("\n" + "=" * 60)
        print("Setup complete! Starting retargeting...")
        print("=" * 60 + "\n")
        
        return True
    
    def run(self):
        """Main retargeting loop."""
        self.is_running = True
        frame_count = 0
        start_time = time.time()
        last_print_time = start_time
        
        try:
            while self.is_running:
                # Get frame from motion capture
                try:
                    frame = self.client.get_frame()
                    frame_number = self.client.get_frame_number()
                except Exception as e:
                    print(f"ERROR getting frame: {e}")
                    time.sleep(0.01)
                    continue
                
                # Perform retargeting
                try:
                    qpos = self.retarget.retarget(frame)
                except Exception as e:
                    print(f"ERROR in retargeting: {e}")
                    print(f"Frame keys: {list(frame.keys())}")
                    time.sleep(0.01)
                    continue
                
                # Update viewer if available
                if self.viewer is not None:
                    try:
                        self.viewer.step(
                            root_pos=qpos[:3],
                            root_rot=qpos[3:7],
                            dof_pos=qpos[7:],
                            rate_limit=not self.args.no_rate_limit,
                        )
                    except Exception as e:
                        print(f"WARNING: Viewer error: {e}")
                        # Don't stop on viewer errors
                
                # Statistics
                frame_count += 1
                current_time = time.time()
                
                # Print stats every second
                if current_time - last_print_time >= 1.0:
                    elapsed = current_time - start_time
                    fps = frame_count / elapsed
                    
                    print(f"Frame: {frame_number:6d} | "
                          f"FPS: {fps:6.2f} | "
                          f"Joints: {len(frame):2d} | "
                          f"Runtime: {elapsed:6.1f}s", 
                          end="\r")
                    
                    last_print_time = current_time
                
                # Optional: Save retargeted data
                if self.args.save_output and hasattr(self, 'output_file'):
                    # TODO: Implement saving retargeted motion data
                    pass
        
        except KeyboardInterrupt:
            print("\n\nReceived interrupt signal...")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        print("\n\nCleaning up...")
        self.is_running = False
        
        if self.client:
            print("  Shutting down Nokov client...")
            self.client.shutdown()
        
        if hasattr(self, 'client_thread') and self.client_thread.is_alive():
            print("  Waiting for client thread...")
            self.client_thread.join(timeout=2.0)
        
        print("  Done!")
        print("\n" + "=" * 60)
        print("Retargeting session ended")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Real-time motion retargeting from Nokov Xingying to robot using GMR",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Nokov client settings
    parser.add_argument(
        "--num_trackers",
        type=int,
        default=23,
        help="Number of tracker rigid bodies (should match BVH joints)"
    )
    parser.add_argument(
        "--topic_prefix",
        type=str,
        default="/tracker",
        help="ROS2 topic prefix for trackers (e.g., /tracker0/pose, /tracker1/pose, ...)"
    )
    
    # GMR settings
    parser.add_argument(
        "--src_human",
        type=str,
        default="fbx",
        choices=["fbx", "smpl", "smplx"],
        help="Source human model type"
    )
    parser.add_argument(
        "--robot",
        type=str,
        default="oli",
        help="Target robot name (e.g., unitree_g1, unitree_h1, oli)"
    )
    parser.add_argument(
        "--actual_human_height",
        type=float,
        default=1.7,
        help="Actual height of the person being tracked (in meters)"
    )
    
    # Viewer settings
    parser.add_argument(
        "--enable_viewer",
        action="store_true",
        help="Enable visualization viewer"
    )
    parser.add_argument(
        "--no_rate_limit",
        action="store_true",
        help="Disable rate limiting in viewer (show all frames)"
    )
    
    # Output settings
    parser.add_argument(
        "--save_output",
        action="store_true",
        help="Save retargeted motion data to file"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="retargeted_motion.pkl",
        help="Output file path for saved motion data"
    )
    
    args = parser.parse_args()
    
    # Print configuration
    print("\nConfiguration:")
    print(f"  Nokov Trackers: {args.num_trackers}")
    print(f"  Topic Prefix: {args.topic_prefix}")
    print(f"  Source Human: {args.src_human}")
    print(f"  Target Robot: {args.robot}")
    print(f"  Human Height: {args.actual_human_height}m")
    print(f"  Viewer: {'Enabled' if args.enable_viewer else 'Disabled'}")
    print()
    
    # Create and run retargeting system
    retargeting = BVHOnlineRetargeting(args)
    
    if retargeting.setup():
        retargeting.run()
    else:
        print("\nSetup failed. Exiting.")
        sys.exit(1)


if __name__ == "__main__":
    main()