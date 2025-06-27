import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import os
import argparse
from datetime import datetime, timedelta
import json
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Try different audio libraries in case one isn't available
sound_file = "C:\\Users\\aziz\\Downloads\\bell-notification-337658.mp3"
try:
    from playsound import playsound
    def play_alert(sound_file):
        playsound(sound_file)
except ImportError:
    try:
        import winsound
        def play_alert(sound_file):
            if os.path.exists(sound_file):
                winsound.PlaySound(sound_file, winsound.SND_FILENAME)
            else:
                winsound.Beep(1000, 1000)  # Fallback beep
    except ImportError:
        def play_alert(sound_file):
            print('\a')  # Console bell as fallback

class PostureMonitor:
    def __init__(self, config=None):
        # Default configuration
        self.config = {
            'calibration_frames': 30,
            'posture_threshold': 10,
            'alert_cooldown': 5,
            'sound_file': "C:\\Users\\aziz\\Downloads\\bell-notification-337658.mp3",
            'record_stats': True,
            'camera_id': 0,
            'side_camera_id': None,  # Optional side camera
            'show_angles': True,
            'show_landmarks': True,
            'break_reminder': 20,  # minutes
            'side_view_enabled': False,  # By default, side view is disabled
            'side_threshold': 15  # Threshold for side view angles
        }
        
        # Load user config if provided
        if config and os.path.exists(config):
            try:
                with open(config, 'r') as f:
                    user_config = json.load(f)
                    self.config.update(user_config)
            except:
                print(f"Warning: Could not load config file: {config}")
        
        # Initialize MediaPipe pose detection
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5)
        
        # Initialize variables
        self.calibration_angles = []
        self.side_calibration_angles = []
        self.calibration_frames = 0
        self.is_calibrated = False
        self.is_side_calibrated = False
        self.last_alert_time = 0
        self.posture_history = []
        self.session_start = datetime.now()
        self.last_break_reminder = datetime.now()
        self.good_posture_time = 0
        self.bad_posture_time = 0
        self.running = True
        self.frame = None
        self.side_frame = None
        self.lock = threading.Lock()
        self.side_view_mode = False  # Toggle between front and side views
        
        # Posture tracking variables
        self.avg_left = 0
        self.avg_right = 0
        self.avg_back = 0
        self.avg_spine = 0  # New for side view - spine angle
        self.avg_neck = 0   # New for side view - neck angle
        self.current_status = "Calibrating..."
        
        # Statistics tracking
        self.stats = {
            'good_posture': 0,
            'bad_posture': 0,
            'session_duration': 0,
            'side_view_stats': {
                'good_spine': 0,
                'bad_spine': 0,
                'good_neck': 0,
                'bad_neck': 0
            }
        }

    def calculate_angle(self, a, b, c):
        """Calculate angle between three points"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        ba = a - b
        bc = c - b
        
        dot_product = np.dot(ba, bc)
        magnitude_ba = np.linalg.norm(ba)
        magnitude_bc = np.linalg.norm(bc)
        
        # Handle edge cases to avoid division by zero
        if magnitude_ba * magnitude_bc < 1e-10:
            return 0
            
        cosine = dot_product / (magnitude_ba * magnitude_bc)
        # Clamp to avoid numerical issues
        cosine = max(min(cosine, 1.0), -1.0)
        
        angle = np.arccos(cosine)
        return np.degrees(angle)

    def calibrate(self, side_view=False):
        """Reset and begin calibration process"""
        if not side_view:
            self.calibration_angles = []
            self.calibration_frames = 0
            self.is_calibrated = False
            self.current_status = "Calibrating front view..."
            print("Front view calibration started. Please maintain good posture...")
        else:
            self.side_calibration_angles = []
            self.calibration_frames = 0
            self.is_side_calibrated = False
            self.current_status = "Calibrating side view..."
            print("Side view calibration started. Please maintain good posture from the side...")

    def start_monitoring(self):
        """Start the posture monitoring loop"""
        print("Starting posture monitor...")
        print("Press 'q' to quit, 'c' to recalibrate, 's' to save stats, 'b' for break, 'v' to toggle view")
        
        # Create front capture object
        self.cap = cv2.VideoCapture(self.config['camera_id'])
        if not self.cap.isOpened():
            print(f"Error: Could not open camera {self.config['camera_id']}")
            return
            
        # Set resolution if possible
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Initialize side camera if available and enabled
        self.side_cap = None
        if self.config['side_view_enabled'] and self.config['side_camera_id'] is not None:
            self.side_cap = cv2.VideoCapture(self.config['side_camera_id'])
            if not self.side_cap.isOpened():
                print(f"Error: Could not open side camera {self.config['side_camera_id']}")
                self.config['side_view_enabled'] = False
            else:
                self.side_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self.side_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                print("Side view enabled with separate camera")
        
        # Start stats thread if enabled
        if self.config['record_stats']:
            self.stats_thread = threading.Thread(target=self.update_stats)
            self.stats_thread.daemon = True
            self.stats_thread.start()
        
        last_time = time.time()
        fps_counter = 0
        fps = 0
        
        while self.running and self.cap.isOpened():
            # Calculate FPS
            current_time = time.time()
            fps_counter += 1
            if current_time - last_time >= 1:
                fps = fps_counter
                fps_counter = 0
                last_time = current_time
            
            # Determine which camera to use based on view mode
            if not self.side_view_mode or self.side_cap is None:
                # Read frame from front camera
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to grab frame from front camera")
                    break
                    
                # Flip frame horizontally for a mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process the frame for front view
                self.process_frame(frame, side_view=False)
                
                # Display view mode indicator
                cv2.putText(frame, "Front View", (frame.shape[1] - 150, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                # Read frame from side camera
                ret, frame = self.side_cap.read()
                if not ret:
                    print("Failed to grab frame from side camera")
                    self.side_view_mode = False
                    continue
                    
                # Flip frame horizontally
                frame = cv2.flip(frame, 1)
                
                # Process the frame for side view
                self.process_side_frame(frame)
                
                # Display view mode indicator
                cv2.putText(frame, "Side View", (frame.shape[1] - 150, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Check for break reminder
            self.check_break_reminder()
            
            # Display FPS
            cv2.putText(frame, f"FPS: {fps}", (frame.shape[1] - 120, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Update the frame for visualization
            with self.lock:
                self.frame = frame.copy()
            
            # Display frame
            cv2.imshow('Posture Monitor', frame)
            
            # Check for keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
            elif key == ord('c'):
                self.calibrate(side_view=self.side_view_mode)
            elif key == ord('s'):
                self.save_stats()
            elif key == ord('b'):
                self.take_break()
            elif key == ord('v'):
                # Toggle between front and side views if side view is enabled
                if self.config['side_view_enabled'] and self.side_cap is not None:
                    self.side_view_mode = not self.side_view_mode
                    print(f"Switched to {'side' if self.side_view_mode else 'front'} view")
        
        # Clean up
        self.cap.release()
        if self.side_cap:
            self.side_cap.release()
        cv2.destroyAllWindows()
        self.save_stats()

    def process_frame(self, frame, side_view=False):
        """Process a video frame for posture detection (front view)"""
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Get pose landmarks
        results = self.pose.process(rgb_frame)
        
        if results.pose_landmarks:
            # Draw landmarks if enabled
            if self.config['show_landmarks']:
                self.mp_drawing.draw_landmarks(
                    frame, 
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS)
            
            # Get landmarks
            landmarks = results.pose_landmarks.landmark
            
            # Check if required landmarks are visible
            required_landmarks = [
                self.mp_pose.PoseLandmark.NOSE,
                self.mp_pose.PoseLandmark.LEFT_SHOULDER,
                self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
                self.mp_pose.PoseLandmark.LEFT_EAR,
                self.mp_pose.PoseLandmark.RIGHT_EAR
            ]
            
            if not all(landmarks[lm.value].visibility > 0.7 for lm in required_landmarks):
                cv2.putText(frame, "Position yourself in frame", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                return
            
            # Get coordinates
            h, w, c = frame.shape
            nose = (int(landmarks[self.mp_pose.PoseLandmark.NOSE.value].x * w),
                    int(landmarks[self.mp_pose.PoseLandmark.NOSE.value].y * h))
            
            left_shoulder = (int(landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * w),
                             int(landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * h))
            
            right_shoulder = (int(landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w),
                              int(landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h))
            
            left_ear = (int(landmarks[self.mp_pose.PoseLandmark.LEFT_EAR.value].x * w),
                        int(landmarks[self.mp_pose.PoseLandmark.LEFT_EAR.value].y * h))
            
            right_ear = (int(landmarks[self.mp_pose.PoseLandmark.RIGHT_EAR.value].x * w),
                         int(landmarks[self.mp_pose.PoseLandmark.RIGHT_EAR.value].y * h))
            
            # Calculate midpoint between shoulders
            mid_shoulder = ((left_shoulder[0] + right_shoulder[0]) // 2, 
                            (left_shoulder[1] + right_shoulder[1]) // 2)
            
            # Calculate angles
            left_neck_angle = self.calculate_angle(left_shoulder, left_ear, nose)
            right_neck_angle = self.calculate_angle(right_shoulder, right_ear, nose)
            back_neck_angle = self.calculate_angle(mid_shoulder, nose, (nose[0], 0))
            
            # Calibration phase
            if not self.is_calibrated:
                if self.calibration_frames < self.config['calibration_frames']:
                    self.calibration_angles.append((left_neck_angle, right_neck_angle, back_neck_angle))
                    self.calibration_frames += 1
                    
                    # Show progress
                    progress = int((self.calibration_frames / self.config['calibration_frames']) * 100)
                    cv2.putText(frame, f"Calibrating: {progress}%", (10, 60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                else:
                    # Finalize calibration
                    self.avg_left, self.avg_right, self.avg_back = np.mean(self.calibration_angles, axis=0)
                    self.is_calibrated = True
                    self.current_status = "Good Posture"
                    print("Front view calibration complete!")
                    
                    # Show reference values
                    print(f"Reference angles - Left: {self.avg_left:.1f}, Right: {self.avg_right:.1f}, Back: {self.avg_back:.1f}")
            
            # Monitoring phase
            else:
                threshold = self.config['posture_threshold']
                current_time = time.time()
                
                # Check posture criteria
                angle_diff = abs(left_neck_angle - right_neck_angle)
                neck_angle_too_low = back_neck_angle < self.avg_back - threshold
                left_angle_too_low = left_neck_angle < self.avg_left - threshold
                right_angle_too_low = right_neck_angle < self.avg_right - threshold
                
                # Determine posture status
                is_bad_posture = angle_diff > threshold or neck_angle_too_low or left_angle_too_low or right_angle_too_low
                
                if is_bad_posture:
                    self.current_status = "Poor Posture"
                    color = (0, 0, 255)  # Red
                    self.bad_posture_time += 1
                    
                    # Play alert sound if cooldown passed
                    if current_time - self.last_alert_time > self.config['alert_cooldown']:
                        threading.Thread(target=play_alert, args=(self.config['sound_file'],)).start()
                        self.last_alert_time = current_time
                else:
                    self.current_status = "Good Posture"
                    color = (0, 255, 0)  # Green
                    self.good_posture_time += 1
                
                # Update status display
                cv2.putText(frame, self.current_status, (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                
                # Draw posture indicators
                self.draw_posture_indicators(frame, left_neck_angle, right_neck_angle, back_neck_angle)
                
                # Record posture data for statistics
                if self.config['record_stats']:
                    time_now = datetime.now()
                    self.posture_history.append({
                        'time': time_now,
                        'status': self.current_status,
                        'view': 'front',
                        'left_angle': left_neck_angle,
                        'right_angle': right_neck_angle,
                        'back_angle': back_neck_angle
                    })
    
    def process_side_frame(self, frame):
        """Process a video frame for posture detection (side view)"""
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Get pose landmarks
        results = self.pose.process(rgb_frame)
        
        if results.pose_landmarks:
            # Draw landmarks if enabled
            if self.config['show_landmarks']:
                self.mp_drawing.draw_landmarks(
                    frame, 
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS)
            
            # Get landmarks
            landmarks = results.pose_landmarks.landmark
            
            # Check if required landmarks are visible for side view
            required_landmarks = [
                self.mp_pose.PoseLandmark.NOSE,
                self.mp_pose.PoseLandmark.LEFT_SHOULDER,
                self.mp_pose.PoseLandmark.LEFT_HIP,
                self.mp_pose.PoseLandmark.LEFT_EAR,
            ]
            
            if not all(landmarks[lm.value].visibility > 0.7 for lm in required_landmarks):
                cv2.putText(frame, "Position yourself sideways", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                return
            
            # Get coordinates for side view analysis
            h, w, c = frame.shape
            nose = (int(landmarks[self.mp_pose.PoseLandmark.NOSE.value].x * w),
                    int(landmarks[self.mp_pose.PoseLandmark.NOSE.value].y * h))
            
            shoulder = (int(landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * w),
                        int(landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * h))
            
            hip = (int(landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].x * w),
                   int(landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].y * h))
            
            ear = (int(landmarks[self.mp_pose.PoseLandmark.LEFT_EAR.value].x * w),
                   int(landmarks[self.mp_pose.PoseLandmark.LEFT_EAR.value].y * h))
            
            knee = (int(landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].x * w),
                    int(landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].y * h))
            
            # Calculate spine angle (shoulder-hip-knee)
            spine_angle = self.calculate_angle(shoulder, hip, knee)
            
            # Calculate neck angle (ear-shoulder-hip)
            neck_angle = self.calculate_angle(ear, shoulder, hip)
            
            # Draw reference lines on the frame
            cv2.line(frame, shoulder, hip, (0, 255, 0), 2)  # Spine line
            cv2.line(frame, ear, shoulder, (0, 255, 0), 2)  # Neck line
            
            # Calibration phase for side view
            if not self.is_side_calibrated:
                if self.calibration_frames < self.config['calibration_frames']:
                    self.side_calibration_angles.append((spine_angle, neck_angle))
                    self.calibration_frames += 1
                    
                    # Show progress
                    progress = int((self.calibration_frames / self.config['calibration_frames']) * 100)
                    cv2.putText(frame, f"Calibrating side view: {progress}%", (10, 60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                else:
                    # Finalize side view calibration
                    self.avg_spine, self.avg_neck = np.mean(self.side_calibration_angles, axis=0)
                    self.is_side_calibrated = True
                    self.current_status = "Good Posture"
                    print("Side view calibration complete!")
                    
                    # Show reference values
                    print(f"Side view reference angles - Spine: {self.avg_spine:.1f}, Neck: {self.avg_neck:.1f}")
            
            # Monitoring phase for side view
            else:
                threshold = self.config['side_threshold']
                current_time = time.time()
                
                # Check side view posture criteria
                spine_angle_diff = abs(spine_angle - self.avg_spine)
                neck_angle_diff = abs(neck_angle - self.avg_neck)
                
                # Hunched back detection - spine angle too curved
                is_hunched = spine_angle_diff > threshold
                
                # Forward head detection - neck angle too far forward
                is_forward_head = neck_angle_diff > threshold
                
                # Determine overall posture status
                is_bad_posture = is_hunched or is_forward_head
                
                if is_bad_posture:
                    # Determine specific posture issue
                    if is_hunched and is_forward_head:
                        self.current_status = "Hunched Back & Forward Head"
                    elif is_hunched:
                        self.current_status = "Hunched Back"
                    elif is_forward_head:
                        self.current_status = "Forward Head"
                    else:
                        self.current_status = "Poor Posture"
                        
                    color = (0, 0, 255)  # Red
                    
                    # Play alert sound if cooldown passed
                    if current_time - self.last_alert_time > self.config['alert_cooldown']:
                        threading.Thread(target=play_alert, args=(self.config['sound_file'],)).start()
                        self.last_alert_time = current_time
                else:
                    self.current_status = "Good Posture"
                    color = (0, 255, 0)  # Green
                
                # Update status display
                cv2.putText(frame, self.current_status, (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                
                # Draw side view angle indicators
                self.draw_side_posture_indicators(frame, spine_angle, neck_angle)
                
                # Record side view posture data for statistics
                if self.config['record_stats']:
                    time_now = datetime.now()
                    self.posture_history.append({
                        'time': time_now,
                        'status': self.current_status,
                        'view': 'side',
                        'spine_angle': spine_angle,
                        'neck_angle': neck_angle
                    })
    
    def draw_posture_indicators(self, frame, left_angle, right_angle, back_angle):
        """Draw visual indicators for posture angles (front view)"""
        if not self.config['show_angles']:
            return
            
        h, w, c = frame.shape
        
        # Draw angle values
        cv2.putText(frame, f"Left: {left_angle:.1f}", (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Right: {right_angle:.1f}", (10, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Back: {back_angle:.1f}", (10, 150), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw reference values
        if self.is_calibrated:
            cv2.putText(frame, f"Ref L: {self.avg_left:.1f}", (w - 150, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Ref R: {self.avg_right:.1f}", (w - 150, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Ref B: {self.avg_back:.1f}", (w - 150, 150), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    def draw_side_posture_indicators(self, frame, spine_angle, neck_angle):
        """Draw visual indicators for posture angles (side view)"""
        if not self.config['show_angles']:
            return
            
        h, w, c = frame.shape
        
        # Draw angle values
        cv2.putText(frame, f"Spine: {spine_angle:.1f}", (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Neck: {neck_angle:.1f}", (10, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw reference values
        if self.is_side_calibrated:
            cv2.putText(frame, f"Ref S: {self.avg_spine:.1f}", (w - 150, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Ref N: {self.avg_neck:.1f}", (w - 150, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw posture status indicators for spine and neck
            spine_diff = abs(spine_angle - self.avg_spine)
            neck_diff = abs(neck_angle - self.avg_neck)
            
            spine_color = (0, 255, 0) if spine_diff <= self.config['side_threshold'] else (0, 0, 255)
            neck_color = (0, 255, 0) if neck_diff <= self.config['side_threshold'] else (0, 0, 255)
            
            cv2.putText(frame, f"Spine Status: {'Good' if spine_diff <= self.config['side_threshold'] else 'Bad'}", 
                        (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, spine_color, 2)
            cv2.putText(frame, f"Neck Status: {'Good' if neck_diff <= self.config['side_threshold'] else 'Bad'}", 
                        (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, neck_color, 2)
    
    def update_stats(self):
        """Update statistics in a separate thread"""
        while self.running:
            if self.is_calibrated:
                # Calculate statistics
                total_time = self.good_posture_time + self.bad_posture_time
                if total_time > 0:
                    good_percentage = (self.good_posture_time / total_time) * 100
                    self.stats['good_posture'] = good_percentage
                    self.stats['bad_posture'] = 100 - good_percentage
                
                # Calculate session duration
                self.stats['session_duration'] = (datetime.now() - self.session_start).total_seconds() / 60
                
                # Calculate side view statistics if we have side view data
                if self.is_side_calibrated and len(self.posture_history) > 0:
                    side_entries = [entry for entry in self.posture_history if entry.get('view') == 'side']
                    if side_entries:
                        good_spine = sum(1 for entry in side_entries if 'spine_angle' in entry and 
                                         abs(entry['spine_angle'] - self.avg_spine) <= self.config['side_threshold'])
                        
                        good_neck = sum(1 for entry in side_entries if 'neck_angle' in entry and 
                                        abs(entry['neck_angle'] - self.avg_neck) <= self.config['side_threshold'])
                        
                        total_side = len(side_entries)
                        
                        if total_side > 0:
                            self.stats['side_view_stats']['good_spine'] = (good_spine / total_side) * 100
                            self.stats['side_view_stats']['bad_spine'] = 100 - self.stats['side_view_stats']['good_spine']
                            
                            self.stats['side_view_stats']['good_neck'] = (good_neck / total_side) * 100
                            self.stats['side_view_stats']['bad_neck'] = 100 - self.stats['side_view_stats']['good_neck']
            
            # Sleep to prevent high CPU usage
            time.sleep(1)
    
    def save_stats(self):
        """Save session statistics to file"""
        if not self.config['record_stats'] or not self.is_calibrated:
            print("Statistics recording is disabled or not calibrated yet")
            return
            
        # Create directory if it doesn't exist
        os.makedirs('posture_stats', exist_ok=True)
        
        # Generate filename with current date and time
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"posture_stats/session_{timestamp}.json"
        
        # Calculate final statistics
        total_time = self.good_posture_time + self.bad_posture_time
        if total_time > 0:
            good_percentage = (self.good_posture_time / total_time) * 100
            bad_percentage = 100 - good_percentage
        else:
            good_percentage = 0
            bad_percentage = 0
            
        # Create stats dictionary
        stats = {
            'session_start': self.session_start.strftime("%Y-%m-%d %H:%M:%S"),
            'session_end': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'session_duration_minutes': (datetime.now() - self.session_start).total_seconds() / 60,
            'good_posture_percentage': good_percentage,
            'bad_posture_percentage': bad_percentage,
            'posture_threshold': self.config['posture_threshold'],
            'reference_angles': {
                'front_view': {
                    'left': self.avg_left,
                    'right': self.avg_right,
                    'back': self.avg_back
                }
            }
        }
        
        # Add side view stats if available
        if self.is_side_calibrated:
            stats['reference_angles']['side_view'] = {
                'spine': self.avg_spine,
                'neck': self.avg_neck
            }
            
            stats['side_view_stats'] = {
                'good_spine_percentage': self.stats['side_view_stats']['good_spine'],
                'bad_spine_percentage': self.stats['side_view_stats']['bad_spine'],
                'good_neck_percentage': self.stats['side_view_stats']['good_neck'],
                'bad_neck_percentage': self.stats['side_view_stats']['bad_neck']
            }
        
        # Save to file
        try:
            with open(filename, 'w') as f:
                json.dump(stats, f, indent=4)
            print(f"Statistics saved to {filename}")
            
            # Generate and save plot
            self.generate_stats_plot(stats, filename.replace('.json', '.png'))
        except Exception as e:
            print(f"Error saving statistics: {e}")
    
    def generate_stats_plot(self, stats, filename):
        """Generate a visualization of session statistics"""
        # Create figure with subplots
        if self.is_side_calibrated:
            fig, axs = plt.subplots(2, 1, figsize=(12, 10))
            fig.suptitle(f"Posture Statistics - {stats['session_start']}", fontsize=16)
            
            # Front view statistics plot
            labels = ['Good Posture', 'Poor Posture']
            values = [stats['good_posture_percentage'], stats['bad_posture_percentage']]
            colors = ['#4CAF50', '#F44336']
            
            axs[0].pie(values, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            axs[0].set_title('Front View Posture')
            axs[0].axis('equal')
            
            # Side view statistics plot
            if 'side_view_stats' in stats:
                # Prepare data for side view stats
                labels_spine = ['Good Spine', 'Poor Spine']
                values_spine = [stats['side_view_stats']['good_spine_percentage'], 
                               stats['side_view_stats']['bad_spine_percentage']]
                
                labels_neck = ['Good Neck', 'Poor Neck']
                values_neck = [stats['side_view_stats']['good_neck_percentage'], 
                              stats['side_view_stats']['bad_neck_percentage']]
                
                # Create a nested pie chart for spine and neck stats
                size = 0.3
                axs[1].pie(values_spine, radius=1, colors=['#4CAF50', '#F44336'], 
                         wedgeprops=dict(width=size, edgecolor='w'), 
                         autopct='%1.1f%%', startangle=90)
                
                axs[1].pie(values_neck, radius=1-size, colors=['#8BC34A', '#FF5722'], 
                         wedgeprops=dict(width=size, edgecolor='w'), 
                         autopct='%1.1f%%', startangle=90)
                
                axs[1].set_title('Side View Posture (Outer: Spine, Inner: Neck)')
                axs[1].axis('equal')
                
                # Add legend
                axs[1].legend(labels_spine + labels_neck, loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2)
        else:
            # Just front view statistics
            plt.figure(figsize=(10, 6))
            
            # Plot posture percentages
            labels = ['Good Posture', 'Poor Posture']
            values = [stats['good_posture_percentage'], stats['bad_posture_percentage']]
            colors = ['#4CAF50', '#F44336']
            
            plt.pie(values, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            plt.axis('equal')
            plt.title(f"Posture Statistics - {stats['session_start']}")
        
        # Add info about session duration
        plt.figtext(0.5, 0.01, f"Session Duration: {stats['session_duration_minutes']:.1f} minutes", 
                  ha="center", fontsize=10)
        
        # Save to file
        plt.savefig(filename)
        print(f"Statistics plot saved to {filename}")
    
    def check_break_reminder(self):
        """Check if it's time for a break reminder"""
        if not self.is_calibrated:
            return
            
        now = datetime.now()
        reminder_interval = timedelta(minutes=self.config['break_reminder'])
        
        if now - self.last_break_reminder > reminder_interval:
            print("\nTime for a break! Stand up and stretch for a minute.")
            threading.Thread(target=play_alert, args=(self.config['sound_file'],)).start()
            self.last_break_reminder = now
    
    def take_break(self):
        """Handle break time"""
        print("\nTaking a break. Stand up and stretch!")
        cv2.destroyWindow('Posture Monitor')
        
        # Create break window
        break_img = np.zeros((400, 600, 3), dtype=np.uint8)
        cv2.putText(break_img, "BREAK TIME", (150, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        cv2.putText(break_img, "Stand up and stretch", (150, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(break_img, "Press any key to continue", (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow('Break Time', break_img)
        cv2.waitKey(0)
        cv2.destroyWindow('Break Time')
        
        # Reset last break reminder
        self.last_break_reminder = datetime.now()
        
        # Re-create monitoring window
        cv2.namedWindow('Posture Monitor')


def get_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Posture Monitor')
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--camera', type=int, default=0, help='Front camera ID')
    parser.add_argument('--side-camera', type=int, help='Side camera ID')
    parser.add_argument('--no-stats', action='store_true', help='Disable statistics recording')
    parser.add_argument('--threshold', type=int, help='Posture threshold')
    parser.add_argument('--side-threshold', type=int, help='Side view posture threshold')
    parser.add_argument('--sound', type=str, help='Path to sound file')
    parser.add_argument('--enable-side', action='store_true', help='Enable side view with a single camera (toggle between views)')
    return parser.parse_args()


def main():
    """Main function"""
    # Get arguments
    args = get_arguments()
    
    # Create config
    config_file = args.config
    
    # Create monitor
    monitor = PostureMonitor(config=config_file)
    
    # Override config with command line arguments
    if args.camera is not None:
        monitor.config['camera_id'] = args.camera
    if args.no_stats:
        monitor.config['record_stats'] = False
    if args.threshold:
        monitor.config['posture_threshold'] = args.threshold
    if args.side_threshold:
        monitor.config['side_threshold'] = args.side_threshold
    if args.sound:
        monitor.config['sound_file'] = args.sound
    if args.side_camera:
        monitor.config['side_camera_id'] = args.side_camera
        monitor.config['side_view_enabled'] = True
    if args.enable_side:
        monitor.config['side_view_enabled'] = True
    
    # Start monitoring
    try:
        monitor.start_monitoring()
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        monitor.running = False
        if monitor.config['record_stats'] and monitor.is_calibrated:
            monitor.save_stats()


if __name__ == "__main__":
    main()