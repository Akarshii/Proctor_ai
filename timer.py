import cv2
import mediapipe as mp
import numpy as np
import time
import threading
from datetime import datetime
import json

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
        
        # Enhanced timing variables with longer thresholds
        self.last_face_time = time.time()                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            
        self.no_face_threshold = 15.0  
        self.looking_away_threshold = 15.0  
        self.last_proper_gaze_time = time.time()
        
        # Movement detection variables with extended timing                                                                                
        self.suspicious_movement_count = 0
        self.last_face_position = None
        self.movement_threshold = 50  # pixels
        self.last_multiface_warning = 0  # Track last multiface warning time
        self.multiface_warning_interval = 15.0                                                                                                                                                                                                                                                                                                                                                                                                                                          
                                          
        # Enhanced movement detection timing
        self.movement_detection_window = 15.0  # seconds
        self.movement_start_time = None
        self.continuous_movement_threshold = 10  # Increased threshold for suspicious movement
        
        # Eye landmarks for gaze detection
        self.LEFT_EYE_LANDMARKS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_LANDMARKS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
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
        if abs(gaze_x) > 15:  # Threshold for horizontal movement
            if gaze_x > 0:
                return "RIGHT"
            else:
                return "LEFT"
        elif abs(gaze_y) > 10:  # Threshold for vertical movement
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
                'violations': self.violations_log
            }, f, indent=2)
        
        print(f"Violation log saved to: {self.log_file}")
    
    def detect_suspicious_movement(self, face_landmarks, frame_shape):
        """Detect suspicious head movements with extended timing"""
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
                    self.movement_start_time = None  # Reset
                    return True
            else:
                # Reset movement tracking if movement stops
                self.movement_start_time = None
                self.suspicious_movement_count = 0
        
        self.last_face_position = current_position
        return False
    
    def draw_status(self, frame):
        """Draw status information on frame with grace period indicators"""
        # Status background
        cv2.rectangle(frame, (10, 10), (420, 100), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (420, 100), (255, 255, 255), 2)
        
        # Status text
        status_color = (0, 255, 0) if self.session_active else (0, 0, 255)
        status_text = "ACTIVE" if self.session_active else "TERMINATED"
        cv2.putText(frame, f"Session: {status_text}", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Warnings
        cv2.putText(frame, f"Warnings: {self.warnings['total']}/{self.max_warnings}", 
                   (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Warning breakdown
        cv2.putText(frame, f"Multi-face: {self.warnings['multiple_faces']} | "
                          f"Looking away: {self.warnings['looking_away']} | "
                          f"No face: {self.warnings['no_face']} | "
                          f"Movement: {self.warnings['suspicious_movement']}", 
                   (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
    
    
    def draw_grace_period_timer(self, frame, violation_type, start_time, threshold):
        """Draw grace period timer for active violations"""
        if start_time is None:
            return
        
        current_time = time.time()
        elapsed = current_time - start_time
        remaining = max(0, threshold - elapsed)
        
        if remaining > 0:
            timer_text = f"{violation_type}: {remaining:.1f}s remaining"
            cv2.putText(frame, timer_text, (50, 350), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    def run(self):
        """Main proctoring loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print(" AI Proctoring System Started ")
        print(" Monitoring for:")
        print("   - Multiple faces ")
        print("   - Looking away from screen ")
        print("   - No face detected ")
        print("   - Suspicious head movements ")
        print(f"   - Maximum {self.max_warnings} warnings allowed")
        print("\nPress 'q' to quit\n")
        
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
            
            if results.multi_face_landmarks:
                num_faces = len(results.multi_face_landmarks)
                
                # Draw face mesh for ALL detected faces
                for i, face_landmarks in enumerate(results.multi_face_landmarks):
                    # Use different colors for different faces
                    if i == 0:
                        mesh_color = (0, 255, 0)  # Green for primary face
                    else:
                        mesh_color = (0, 0, 255)  # Red for additional faces
                    
                    self.mp_drawing.draw_landmarks(
                        frame, face_landmarks, self.mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=mesh_color, thickness=1, circle_radius=1))
                
                # Enhanced multiple faces detection with immediate notification
                if num_faces > 1:
                    # Immediate notification
                    cv2.putText(frame, f"  {num_faces} MULTIPLE FACES DETECTED!", 
                               (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.putText(frame, "  REMOVE EXTRA PERSON IMMEDIATELY!", 
                               (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Start grace period timer
                    if self.grace_periods['multiple_faces_start'] is None:
                        self.grace_periods['multiple_faces_start'] = current_time
                    
                    elapsed_time = current_time - self.grace_periods['multiple_faces_start']
                    remaining_time = max(0, self.multiface_warning_interval - elapsed_time)
                    
                    cv2.putText(frame, f"Warning in: {remaining_time:.1f}s", 
                               (50, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    # Trigger warning after grace period
                    if elapsed_time >= self.multiface_warning_interval:
                        self.add_warning('multiple_faces', 
                                       f"Multiple faces detected: {num_faces} people")
                        self.grace_periods['multiple_faces_start'] = None
                else:
                    # Reset grace period when violation stops
                    self.grace_periods['multiple_faces_start'] = None
                
                # Process first face for gaze detection
                face_landmarks = results.multi_face_landmarks[0]
                
                # Calculate gaze direction
                gaze_direction = self.calculate_gaze_direction(
                    face_landmarks.landmark, frame.shape)
                
                # Display gaze direction
                cv2.putText(frame, f"Gaze: {gaze_direction}", 
                           (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                
                # Enhanced looking away detection with immediate notification
                if gaze_direction in ["LEFT", "RIGHT"]:
                    # Immediate notification
                    cv2.putText(frame, f"  LOOKING AWAY ({gaze_direction})!", 
                               (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.putText(frame, "  LOOK AT THE SCREEN!", 
                               (50, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Start grace period timer
                    if self.grace_periods['looking_away_start'] is None:
                        self.grace_periods['looking_away_start'] = current_time
                    
                    elapsed_time = current_time - self.grace_periods['looking_away_start']
                    remaining_time = max(0, self.looking_away_threshold - elapsed_time)
                    
                    cv2.putText(frame, f"Warning in: {remaining_time:.1f}s", 
                               (50, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    
                    # Trigger warning after grace period
                    if elapsed_time >= self.looking_away_threshold:
                        self.add_warning('looking_away', 
                                       f"Student looking {gaze_direction.lower()}")
                        self.grace_periods['looking_away_start'] = None
                else:
                    # Reset grace period when student looks back
                    self.grace_periods['looking_away_start'] = None
                
                # Enhanced suspicious movement detection
                if self.detect_suspicious_movement(face_landmarks, frame.shape):
                    cv2.putText(frame, " SUSPICIOUS MOVEMENT DETECTED!", 
                               (50, 340), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.putText(frame, " STAY STILL AND FOCUSED!", 
                               (50, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    self.add_warning('suspicious_movement', "Suspicious head movement detected")
                    self.suspicious_movement_count = 0  # Reset counter after warning
                
                # Reset no face grace period when face is detected
                self.grace_periods['no_face_start'] = None
                self.last_face_time = current_time
                
            else:
                # Enhanced no face detection with immediate notification
                cv2.putText(frame, " NO FACE DETECTED!", 
                           (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, " POSITION YOURSELF IN FRONT OF CAMERA!", 
                           (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Start grace period timer
                if self.grace_periods['no_face_start'] is None:
                    self.grace_periods['no_face_start'] = current_time
                
                elapsed_time = current_time - self.grace_periods['no_face_start']
                remaining_time = max(0, self.no_face_threshold - elapsed_time)
                
                cv2.putText(frame, f"Warning in: {remaining_time:.1f}s", 
                           (50, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                # Trigger warning after grace period
                if elapsed_time >= self.no_face_threshold:
                    self.add_warning('no_face', "No face detected for extended period")
                    self.grace_periods['no_face_start'] = None
            
            # Draw status
            self.draw_status(frame)
            
            # Display frame
            cv2.imshow('AI Proctoring System - Enhanced', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Save final log
        if self.violations_log:
            with open(self.log_file, 'w') as f:
                json.dump({
                    'session_completed': not self.session_active,
                    'session_terminated': not self.session_active,
                    'end_time': datetime.now().isoformat(),
                    'total_warnings': self.warnings['total'],
                    'warning_breakdown': self.warnings,
                    'violations': self.violations_log,
                    'enhanced_version': True,
                    'grace_periods_used': {
                        'no_face_threshold': self.no_face_threshold,
                        'looking_away_threshold': self.looking_away_threshold,
                        'multiface_warning_interval': self.multiface_warning_interval,
                        'movement_detection_window': self.movement_detection_window
                    }
                }, f, indent=2)
            print(f"\nFinal log saved to: {self.log_file}")



if __name__ == "__main__":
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