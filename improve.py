import cv2
import mediapipe as mp
import numpy as np
import time
import threading
from datetime import datetime, timedelta
import json
import tkinter as tk
from tkinter import ttk, messagebox
import queue
import os

class ProctoringSystem:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=5,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Warning system
        self.warnings = {
            'multiple_faces': 0,
            'looking_away': 0,
            'no_face': 0,
            'suspicious_movement': 0,
            'total': 0
        }
        self.max_warnings = 3
        self.session_active = True
        
        # Timer settings - reduced to 10 seconds
        self.last_face_time = time.time()
        self.no_face_threshold = 5.0  # Changed from 15.0
        self.looking_away_threshold = 5.0  # Changed from 15.0
        self.last_proper_gaze_time = time.time()
        
        # Movement detection variables
        self.suspicious_movement_count = 0
        self.last_face_position = None
        self.movement_threshold = 50
        self.last_multiface_warning = 0
        self.multiface_warning_interval = 5.0  # Changed from 15.0
        
        # Enhanced movement detection timing
        self.movement_detection_window = 5.0  # Changed from 15.0
        self.movement_start_time = None
        self.continuous_movement_threshold = 8  # Reduced from 10
        
        # Eye landmarks for gaze detection
        self.LEFT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
        # Exam timer settings
        self.exam_duration = 60 * 60  # 1 hour in seconds (adjustable)
        self.exam_start_time = None
        self.exam_paused = False
        self.pause_start_time = None
        self.total_pause_time = 0
        
        # Audio alerts
        self.audio_enabled = True
        
        # Log file
        self.log_file = f"proctoring_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        self.violations_log = []
        
        # Grace period tracking
        self.grace_periods = {
            'looking_away_start': None,
            'no_face_start': None,
            'multiple_faces_start': None,
            'movement_start': None
        }
        
        # UI Colors
        self.colors = {
            'success': (0, 255, 0),
            'warning': (0, 255, 255),
            'danger': (0, 0, 255),
            'info': (255, 255, 0),
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'blue': (255, 0, 0),
            'purple': (255, 0, 255)
        }
        
        # Font settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.7
        self.font_thickness = 2
        
    def start_exam_timer(self, duration_minutes=60):
        """Start the exam timer"""
        self.exam_duration = duration_minutes * 60
        self.exam_start_time = time.time()
        self.exam_paused = False
        self.total_pause_time = 0
        
    def get_exam_time_remaining(self):
        """Get remaining exam time"""
        if not self.exam_start_time:
            return self.exam_duration
        
        elapsed = time.time() - self.exam_start_time - self.total_pause_time
        if self.exam_paused:
            elapsed -= (time.time() - self.pause_start_time)
        
        return max(0, self.exam_duration - elapsed)
    
    def format_time(self, seconds):
        """Format seconds into HH:MM:SS"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        seconds = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    
    def draw_enhanced_header(self, frame):
        """Draw enhanced header with timer and status"""
        h, w = frame.shape[:2]
        
        # Header background
        header_height = 120
        cv2.rectangle(frame, (0, 0), (w, header_height), (40, 40, 40), -1)
        cv2.rectangle(frame, (0, 0), (w, header_height), self.colors['white'], 2)
        
        # Title
        title = "AI PROCTORING SYSTEM"
        title_size = cv2.getTextSize(title, self.font, 1.2, 3)[0]
        title_x = (w - title_size[0]) // 2
        cv2.putText(frame, title, (title_x, 35), self.font, 1.2, self.colors['info'], 3)
        
        # Session status
        status_color = self.colors['success'] if self.session_active else self.colors['danger']
        status_text = "ACTIVE" if self.session_active else "TERMINATED"
        cv2.putText(frame, f"Status: {status_text}", (20, 65), self.font, 0.8, status_color, 2)
        
        # Timer display
        if self.exam_start_time:
            remaining_time = self.get_exam_time_remaining()
            timer_text = f"Time: {self.format_time(remaining_time)}"
            timer_color = self.colors['success'] if remaining_time > 600 else self.colors['warning'] if remaining_time > 300 else self.colors['danger']
            cv2.putText(frame, timer_text, (w - 250, 65), self.font, 0.8, timer_color, 2)
            
            # Progress bar
            progress = 1 - (remaining_time / self.exam_duration)
            bar_width = 200
            bar_x = w - 250
            bar_y = 75
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 10), self.colors['white'], 1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + 10), timer_color, -1)
        
        # Warnings counter
        warning_text = f"Warnings: {self.warnings['total']}/{self.max_warnings}"
        warning_color = self.colors['success'] if self.warnings['total'] == 0 else self.colors['warning'] if self.warnings['total'] < self.max_warnings else self.colors['danger']
        cv2.putText(frame, warning_text, (20, 95), self.font, 0.7, warning_color, 2)
        
        # Warning breakdown
        breakdown = f"Multi-face: {self.warnings['multiple_faces']} | Looking away: {self.warnings['looking_away']} | No face: {self.warnings['no_face']} | Movement: {self.warnings['suspicious_movement']}"
        cv2.putText(frame, breakdown, (250, 95), self.font, 0.5, self.colors['white'], 1)
        
    def draw_violation_panel(self, frame, violation_type, start_time, threshold, message, y_offset=140):
        """Draw violation panel with countdown timer"""
        if start_time is None:
            return y_offset
        
        current_time = time.time()
        elapsed = current_time - start_time
        remaining = max(0, threshold - elapsed)
        
        if remaining > 0:
            h, w = frame.shape[:2]
            panel_height = 80
            
            # Panel background
            cv2.rectangle(frame, (20, y_offset), (w - 20, y_offset + panel_height), (60, 60, 60), -1)
            cv2.rectangle(frame, (20, y_offset), (w - 20, y_offset + panel_height), self.colors['danger'], 2)
            
            # Violation message
            cv2.putText(frame, f" {message}", (30, y_offset + 25), self.font, 0.8, self.colors['danger'], 2)
            
            # Countdown timer
            timer_text = f"Warning in: {remaining:.1f} seconds"
            cv2.putText(frame, timer_text, (30, y_offset + 50), self.font, 0.6, self.colors['warning'], 2)
            
            # Progress bar
            progress = elapsed / threshold
            bar_width = w - 100
            bar_x = 30
            bar_y = y_offset + 60
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 8), self.colors['white'], 1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + 8), self.colors['warning'], -1)
            
            return y_offset + panel_height + 10
        
        return y_offset
    
    def draw_gaze_indicator(self, frame, gaze_direction):
        """Draw gaze direction indicator"""
        h, w = frame.shape[:2]
        
        # Gaze panel
        panel_x = w - 200
        panel_y = 140
        panel_width = 180
        panel_height = 150
        
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (50, 50, 50), -1)
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), self.colors['white'], 2)
        
        # Title
        cv2.putText(frame, "GAZE TRACKING", (panel_x + 10, panel_y + 25), self.font, 0.5, self.colors['white'], 1)
        
        # Direction indicator
        center_x = panel_x + panel_width // 2
        center_y = panel_y + 80
        
        # Draw face outline
        cv2.circle(frame, (center_x, center_y), 30, self.colors['white'], 2)
        
        # Draw gaze direction
        gaze_color = self.colors['success'] if gaze_direction == "CENTER" else self.colors['warning']
        
        if gaze_direction == "LEFT":
            cv2.arrowedLine(frame, (center_x, center_y), (center_x - 25, center_y), gaze_color, 3)
        elif gaze_direction == "RIGHT":
            cv2.arrowedLine(frame, (center_x, center_y), (center_x + 25, center_y), gaze_color, 3)
        elif gaze_direction == "UP":
            cv2.arrowedLine(frame, (center_x, center_y), (center_x, center_y - 25), gaze_color, 3)
        elif gaze_direction == "DOWN":
            cv2.arrowedLine(frame, (center_x, center_y), (center_x, center_y + 25), gaze_color, 3)
        else:
            cv2.circle(frame, (center_x, center_y), 8, gaze_color, -1)
        
        # Direction text
        cv2.putText(frame, gaze_direction, (panel_x + 10, panel_y + 130), self.font, 0.6, gaze_color, 2)
    
    def draw_face_detection_info(self, frame, num_faces):
        """Draw face detection information"""
        h, w = frame.shape[:2]
        
        # Face count panel
        panel_x = w - 200
        panel_y = 300
        panel_width = 180
        panel_height = 80
        
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (50, 50, 50), -1)
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), self.colors['white'], 2)
        
        # Title
        cv2.putText(frame, "FACE DETECTION", (panel_x + 10, panel_y + 25), self.font, 0.5, self.colors['white'], 1)
        
        # Face count
        face_color = self.colors['success'] if num_faces == 1 else self.colors['danger']
        cv2.putText(frame, f"Faces: {num_faces}", (panel_x + 10, panel_y + 50), self.font, 0.6, face_color, 2)
        
        # Status
        status = "NORMAL" if num_faces == 1 else "VIOLATION" if num_faces > 1 else "NO FACE"
        cv2.putText(frame, status, (panel_x + 10, panel_y + 70), self.font, 0.5, face_color, 1)
    
    def get_eye_center(self, landmarks, eye_indices):
        """Calculate eye center from landmarks"""
        eye_points = np.array([(landmarks[i].x, landmarks[i].y) for i in eye_indices])
        return np.mean(eye_points, axis=0)
    
    def calculate_gaze_direction(self, landmarks, img_shape):
        """Calculate gaze direction based on eye landmarks"""
        h, w = img_shape[:2]
        
        # Get eye centers
        left_eye_center = self.get_eye_center(landmarks, self.LEFT_EYE_LANDMARKS)
        right_eye_center = self.get_eye_center(landmarks, self.RIGHT_EYE_LANDMARKS)
        
        # Convert to pixel coordinates
        left_eye_pixel = (int(left_eye_center[0] * w), int(left_eye_center[1] * h))
        right_eye_pixel = (int(right_eye_center[0] * w), int(right_eye_center[1] * h))
        
        # Calculate face center
        face_center_x = (left_eye_pixel[0] + right_eye_pixel[0]) // 2
        face_center_y = (left_eye_pixel[1] + right_eye_pixel[1]) // 2
        
        # Get nose tip for reference
        nose_tip = landmarks[1]
        nose_pixel = (int(nose_tip.x * w), int(nose_tip.y * h))
        
        # Calculate gaze direction
        gaze_x = face_center_x - nose_pixel[0]
        gaze_y = face_center_y - nose_pixel[1]
        
        # Determine gaze direction
        if abs(gaze_x) > 15:
            if gaze_x > 0:
                return "RIGHT"
            else:
                return "LEFT"
        elif abs(gaze_y) > 10:
            if gaze_y > 0:
                return "DOWN"
            else:
                return "UP"
        else:
            return "CENTER"
    
    def add_warning(self, warning_type, message):
        """Add a warning and check if session should be terminated"""
        self.warnings[warning_type] += 1
        self.warnings['total'] += 1
        
        violation = {
            'timestamp': datetime.now().isoformat(),
            'type': warning_type,
            'message': message,
            'warning_count': self.warnings[warning_type]
        }
        self.violations_log.append(violation)
        
        print(f" WARNING {self.warnings['total']}/{self.max_warnings}: {message}")
        
        if self.warnings['total'] >= self.max_warnings:
            self.terminate_session()
    
    def terminate_session(self):
        """Terminate the proctoring session"""
        self.session_active = False
        print("\n SESSION TERMINATED: Too many violations detected!")
        print("Reason: Maximum warnings exceeded")
        
        # Save violations log
        with open(self.log_file, 'w') as f:
            json.dump({
                'session_terminated': True,
                'termination_time': datetime.now().isoformat(),
                'total_warnings': self.warnings['total'],
                'warning_breakdown': self.warnings,
                'violations': self.violations_log,
                'exam_duration': self.exam_duration,
                'exam_time_used': self.exam_duration - self.get_exam_time_remaining() if self.exam_start_time else 0
            }, f, indent=2)
        
        print(f" Violation log saved to: {self.log_file}")
    
    def detect_suspicious_movement(self, face_landmarks, frame_shape):
        """Detect suspicious head movements"""
        h, w = frame_shape[:2]
        current_time = time.time()
        
        # Get face center
        nose_tip = face_landmarks.landmark[1]
        current_position = (int(nose_tip.x * w), int(nose_tip.y * h))
        
        if self.last_face_position is not None:
            # Calculate movement distance
            movement = np.sqrt((current_position[0] - self.last_face_position[0])**2 + 
                             (current_position[1] - self.last_face_position[1])**2)
            
            if movement > self.movement_threshold:
                if self.movement_start_time is None:
                    self.movement_start_time = current_time
                
                self.suspicious_movement_count += 1
                
                # Check if movement has been continuous for the threshold period
                if (current_time - self.movement_start_time > self.movement_detection_window and
                    self.suspicious_movement_count > self.continuous_movement_threshold):
                    self.movement_start_time = None
                    return True
            else:
                self.movement_start_time = None
                self.suspicious_movement_count = 0
        
        self.last_face_position = current_position
        return False
    
    def run(self):
        """Main proctoring loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print(" Error: Could not open camera")
            return
        
        # Set camera properties for better quality
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print(" AI Proctoring System Started")
        print(" Enhanced Interface Version")
        print(" Timer: 10 seconds for all violations")
        print(" Monitoring for:")
        print("   - Multiple faces (10s grace period)")
        print("   - Looking away from screen (10s grace period)")
        print("   - No face detected (10s grace period)")
        print("   - Suspicious head movements (10s detection window)")
        print(f"   - Maximum {self.max_warnings} warnings allowed")
        print("\nControls:")
        print("   - Press 'q' to quit")
        print("   - Press 's' to start exam timer")
        print("   - Press 'p' to pause/resume timer")
        print("\n Session started...\n")
        
        while cap.isOpened() and self.session_active:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame
            results = self.face_mesh.process(rgb_frame)
            
            current_time = time.time()
            
            # Check for exam time expiry
            if self.exam_start_time and self.get_exam_time_remaining() <= 0:
                print(" Exam time expired!")
                self.terminate_session()
                break
            
            # Draw enhanced header
            self.draw_enhanced_header(frame)
            
            y_offset = 140
            
            if results.multi_face_landmarks:
                num_faces = len(results.multi_face_landmarks)
                
                # Draw face mesh for ALL detected faces
                for i, face_landmarks in enumerate(results.multi_face_landmarks):
                    mesh_color = self.colors['success'] if i == 0 else self.colors['danger']
                    
                    self.mp_drawing.draw_landmarks(
                        frame, face_landmarks, self.mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=mesh_color, thickness=1, circle_radius=1))
                
                # Enhanced multiple faces detection
                if num_faces > 1:
                    if self.grace_periods['multiple_faces_start'] is None:
                        self.grace_periods['multiple_faces_start'] = current_time
                    
                    y_offset = self.draw_violation_panel(
                        frame, 'multiple_faces', 
                        self.grace_periods['multiple_faces_start'], 
                        self.multiface_warning_interval,
                        f"MULTIPLE FACES DETECTED ({num_faces})",
                        y_offset
                    )
                    
                    elapsed_time = current_time - self.grace_periods['multiple_faces_start']
                    if elapsed_time >= self.multiface_warning_interval:
                        self.add_warning('multiple_faces', 
                                       f"Multiple faces detected: {num_faces} people")
                        self.grace_periods['multiple_faces_start'] = None
                else:
                    self.grace_periods['multiple_faces_start'] = None
                
                # Process first face for gaze detection
                face_landmarks = results.multi_face_landmarks[0]
                gaze_direction = self.calculate_gaze_direction(
                    face_landmarks.landmark, frame.shape)
                
                # Draw gaze indicator
                self.draw_gaze_indicator(frame, gaze_direction)
                
                # Enhanced looking away detection
                if gaze_direction in ["LEFT", "RIGHT"]:
                    if self.grace_periods['looking_away_start'] is None:
                        self.grace_periods['looking_away_start'] = current_time
                    
                    y_offset = self.draw_violation_panel(
                        frame, 'looking_away', 
                        self.grace_periods['looking_away_start'], 
                        self.looking_away_threshold,
                        f"LOOKING AWAY ({gaze_direction})",
                        y_offset
                    )
                    
                    elapsed_time = current_time - self.grace_periods['looking_away_start']
                    if elapsed_time >= self.looking_away_threshold:
                        self.add_warning('looking_away', 
                                       f"Student looking {gaze_direction.lower()}")
                        self.grace_periods['looking_away_start'] = None
                else:
                    self.grace_periods['looking_away_start'] = None
                
                # Enhanced suspicious movement detection
                if self.detect_suspicious_movement(face_landmarks, frame.shape):
                    self.add_warning('suspicious_movement', "Suspicious head movement detected")
                    self.suspicious_movement_count = 0
                
                # Draw face detection info
                self.draw_face_detection_info(frame, num_faces)
                
                # Reset no face grace period
                self.grace_periods['no_face_start'] = None
                self.last_face_time = current_time
                
            else:
                # Enhanced no face detection
                if self.grace_periods['no_face_start'] is None:
                    self.grace_periods['no_face_start'] = current_time
                
                y_offset = self.draw_violation_panel(
                    frame, 'no_face', 
                    self.grace_periods['no_face_start'], 
                    self.no_face_threshold,
                    "NO FACE DETECTED",
                    y_offset
                )
                
                elapsed_time = current_time - self.grace_periods['no_face_start']
                if elapsed_time >= self.no_face_threshold:
                    self.add_warning('no_face', "No face detected for extended period")
                    self.grace_periods['no_face_start'] = None
                
                # Draw face detection info
                self.draw_face_detection_info(frame, 0)
            
            # Display frame
            cv2.imshow('AI Proctoring System - Enhanced Interface', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                if not self.exam_start_time:
                    self.start_exam_timer(60)  # 60 minutes
                    print(" Exam timer started!")
            elif key == ord('p'):
                if self.exam_start_time:
                    if self.exam_paused:
                        self.total_pause_time += time.time() - self.pause_start_time
                        self.exam_paused = False
                        print(" Timer resumed")
                    else:
                        self.pause_start_time = time.time()
                        self.exam_paused = True
                        print(" Timer paused")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Save final log
        if self.violations_log or self.exam_start_time:
            with open(self.log_file, 'w') as f:
                json.dump({
                    'session_completed': self.session_active,
                    'session_terminated': not self.session_active,
                    'end_time': datetime.now().isoformat(),
                    'total_warnings': self.warnings['total'],
                    'warning_breakdown': self.warnings,
                    'violations': self.violations_log,
                    'exam_duration': self.exam_duration,
                    'exam_time_used': self.exam_duration - self.get_exam_time_remaining() if self.exam_start_time else 0,
                    'enhanced_interface_version': True,
                    'grace_periods_used': {
                        'no_face_threshold': self.no_face_threshold,
                        'looking_away_threshold': self.looking_away_threshold,
                        'multiface_warning_interval': self.multiface_warning_interval,
                        'movement_detection_window': self.movement_detection_window
                    }
                }, f, indent=2)
            print(f"\n Final log saved to: {self.log_file}")


if __name__ == "__main__":
    print(" Enhanced AI Proctoring System")
    print("=" * 50)
    
    # Initialize Enhanced Proctoring System
    system = ProctoringSystem()
    
    try:
        system.run()
    except KeyboardInterrupt:
        print("\n System stopped by user")
    except Exception as e:
        print(f"\n Error: {e}")
    finally:
        print(" Proctoring session ended")
        print("=" * 50)