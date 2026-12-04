"""
Nokov Xingying Motion Capture Client
Adapter for GMR (General Motion Retargeting) using ROS2 Humble
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
import numpy as np
from scipy.spatial.transform import Rotation
import threading
from queue import Queue
import time


# Rigid body ID to joint name mapping (matches BVH hierarchy)
RIGID_BODY_ID_MAP = {
    0: "Hips",
    1: "Spine",
    2: "Spine1",
    3: "Spine2",
    4: "Spine3",
    5: "LeftShoulder",
    6: "LeftArm",
    7: "LeftForeArm",
    8: "LeftHand",
    9: "RightShoulder",
    10: "RightArm",
    11: "RightForeArm",
    12: "RightHand",
    13: "Neck",
    14: "Head",
    15: "LeftUpLeg",
    16: "LeftLeg",
    17: "LeftFoot",
    18: "LeftToeBase",
    19: "RightUpLeg",
    20: "RightLeg",
    21: "RightFoot",
    22: "RightToeBase",
}


class NokovClient(Node):
    """
    ROS2 client for Nokov Xingying motion capture system.
    Subscribes to multiple tracker pose topics and aggregates them into frames.
    """
    
    def __init__(self, num_trackers=23, topic_prefix="/tracker"):
        super().__init__('nokov_mocap_client')
        
        self.num_trackers = num_trackers
        self.topic_prefix = topic_prefix
        self.rigid_body_id_map = RIGID_BODY_ID_MAP
        
        # Data storage
        self.current_frame = {}
        self.frame_lock = threading.Lock()
        self.latest_frame_number = 0
        self.frame_queue = Queue(maxsize=10)
        
        # Store latest data for each tracker
        self.tracker_data = {}
        self.tracker_timestamps = {}
        
        # Create subscribers for all trackers
        self.subscribers = []
        for i in range(num_trackers):
            topic_name = f"{topic_prefix}{i}/pose"
            sub = self.create_subscription(
                PoseStamped,
                topic_name,
                lambda msg, tracker_id=i: self.pose_callback(msg, tracker_id),
                10
            )
            self.subscribers.append(sub)
            self.get_logger().info(f"Subscribed to {topic_name}")
        
        # Timer to aggregate and publish complete frames
        self.frame_timer = self.create_timer(0.01, self.aggregate_frame)  # 100Hz
        
        self.is_running = True
        self.get_logger().info(f"Nokov client initialized with {num_trackers} trackers")
    
    def pose_callback(self, msg: PoseStamped, tracker_id: int):
        """
        Callback for individual tracker pose messages.
        Converts quaternion (WXYZ) to quaternion (XYZW) format expected by GMR.
        """
        # Extract position (in meters from ROS2)
        position = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        ])
        
        # Extract quaternion (ROS2 uses XYZW, but Nokov sends WXYZ originally)
        # msg.pose.orientation is already in XYZW format from ROS2
        quaternion_xyzw = np.array([
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w
        ])
        
        # Convert XYZW to WXYZ for compatibility with OptiTrack format
        quaternion_wxyz = np.array([
            quaternion_xyzw[3],  # w
            quaternion_xyzw[0],  # x
            quaternion_xyzw[1],  # y
            quaternion_xyzw[2]   # z
        ])
        
        # Store data
        timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        
        with self.frame_lock:
            self.tracker_data[tracker_id] = {
                'position': position,
                'quaternion': quaternion_wxyz,
                'timestamp': timestamp
            }
            self.tracker_timestamps[tracker_id] = timestamp
    
    def aggregate_frame(self):
        """
        Aggregate data from all trackers into a complete frame.
        Only publish frame when data from all trackers is available.
        """
        with self.frame_lock:
            # Check if we have data from all trackers
            if len(self.tracker_data) < self.num_trackers:
                return
            
            # Check if data is reasonably synchronized (within 50ms)
            if len(self.tracker_timestamps) > 0:
                timestamps = list(self.tracker_timestamps.values())
                time_diff = max(timestamps) - min(timestamps)
                if time_diff > 0.05:  # 50ms threshold
                    self.get_logger().warn(
                        f"Tracker data not synchronized: {time_diff*1000:.1f}ms difference"
                    )
            
            # Build frame dictionary in OptiTrack format
            frame = {}
            for tracker_id in range(self.num_trackers):
                if tracker_id in self.tracker_data and tracker_id in self.rigid_body_id_map:
                    joint_name = self.rigid_body_id_map[tracker_id]
                    data = self.tracker_data[tracker_id]
                    
                    # Convert position from meters to centimeters to match BVH scale
                    position_cm = data['position'] * 100.0
                    
                    # Store in format: [position, quaternion]
                    # This matches OptiTrack's format: frame[joint_name] = [pos, quat]
                    frame[joint_name] = [position_cm, data['quaternion']]
            
            # Only add to queue if we have a complete frame
            if len(frame) == self.num_trackers:
                if not self.frame_queue.full():
                    self.frame_queue.put(frame)
                    self.latest_frame_number += 1
                else:
                    # Remove oldest frame and add new one
                    try:
                        self.frame_queue.get_nowait()
                    except:
                        pass
                    self.frame_queue.put(frame)
                    self.latest_frame_number += 1
    
    def get_frame(self):
        """
        Get the latest complete frame.
        Blocks until a frame is available.
        Returns frame in format compatible with GMR:
        {
            "Hips": [position_array, quaternion_array],
            "Spine": [position_array, quaternion_array],
            ...
        }
        """
        frame = self.frame_queue.get(block=True)
        return frame
    
    def get_frame_number(self):
        """Get the current frame number."""
        return self.latest_frame_number
    
    def connected(self):
        """Check if client is receiving data."""
        with self.frame_lock:
            # Consider connected if we're receiving data from at least half the trackers
            return len(self.tracker_data) >= self.num_trackers // 2
    
    def shutdown(self):
        """Shutdown the client."""
        self.get_logger().info("Shutting down Nokov client")
        self.is_running = False
        self.destroy_node()


def setup_nokov(num_trackers=23, topic_prefix="/tracker"):
    """
    Setup function to initialize Nokov client.
    
    Args:
        num_trackers: Number of trackers to subscribe to (default: 23 for full body)
        topic_prefix: Prefix for tracker topics (default: "/tracker")
    
    Returns:
        NokovClient instance
    """
    # Initialize ROS2
    if not rclpy.ok():
        rclpy.init()
    
    # Create client
    client = NokovClient(num_trackers=num_trackers, topic_prefix=topic_prefix)
    
    return client


def run_client(client):
    """
    Run the ROS2 client in a separate thread.
    
    Args:
        client: NokovClient instance
    """
    try:
        rclpy.spin(client)
    except KeyboardInterrupt:
        pass
    finally:
        client.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    # Test the client
    client = setup_nokov(num_trackers=23, topic_prefix="/tracker")
    
    # Run in separate thread
    thread = threading.Thread(target=run_client, args=(client,))
    thread.daemon = True
    thread.start()
    
    print("Nokov client running. Press Ctrl+C to exit.")
    print("Waiting for data from trackers...")
    
    try:
        # Wait for connection
        while not client.connected():
            time.sleep(0.1)
        
        print(f"Connected! Receiving data from {len(client.tracker_data)} trackers")
        
        # Print frame data
        while True:
            frame = client.get_frame()
            frame_num = client.get_frame_number()
            print(f"\nFrame {frame_num}:")
            print(f"  Joints received: {len(frame)}")
            if "Hips" in frame:
                pos, quat = frame["Hips"]
                print(f"  Hips position: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]")
                print(f"  Hips quaternion: [{quat[0]:.3f}, {quat[1]:.3f}, {quat[2]:.3f}, {quat[3]:.3f}]")
            
            time.sleep(0.1)
    
    except KeyboardInterrupt:
        print("\nShutting down...")
        client.shutdown()
        thread.join(timeout=2.0)