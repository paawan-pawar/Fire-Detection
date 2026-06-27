import cv2
import numpy as np
import pygame
import threading
import time
from pathlib import Path

class FireDetectionSystem:
    def __init__(self, audio_file_path="AB_mkba.mp3"):
        """
        Initialize the fire detection system
        
        Args:
            audio_file_path: Path to your custom alert audio file
        """
        # Initialize pygame for audio playback
        pygame.mixer.init()
        
        # Audio settings
        # Resolve audio path: use provided path or look relative to this script
        try:
            candidate = Path(audio_file_path)
            if not candidate.exists():
                candidate = Path(__file__).parent.joinpath(audio_file_path)
        except Exception:
            candidate = Path(audio_file_path)
        self.audio_file = str(candidate)
        self.audio_playing = False
        self.audio_thread = None
        
        # Detection settings
        self.fire_detected = False
        self.detection_threshold = 0.7  # Confidence threshold
        self.min_contour_area = 500  # Minimum fire region area
        
        # Color ranges for fire detection (in HSV)
        self.lower_fire1 = np.array([0, 100, 100])      # Red-Yellow range
        self.upper_fire1 = np.array([25, 255, 255])
        self.lower_fire2 = np.array([0, 150, 100])      # Bright fire range
        self.upper_fire2 = np.array([35, 255, 255])
        
        # For deep learning model (optional)
        self.model = None
        self.use_deep_learning = False
        
    def load_deep_learning_model(self):
        """Load a pre-trained fire detection model"""
        try:
            # Option 1: Using a pre-trained CNN model
            import torch
            import torchvision.models as models
            import torchvision.transforms as transforms
            
            # Load a pre-trained model and modify for fire detection
            self.model = models.resnet18(pretrained=True)
            # Modify last layer for binary classification (fire/no-fire)
            num_features = self.model.fc.in_features
            self.model.fc = torch.nn.Linear(num_features, 2)
            
            # Load your trained weights here
            # model.load_state_dict(torch.load('fire_model.pth'))
            
            self.model.eval()
            self.use_deep_learning = True
            print("Deep learning model loaded successfully")
            
        except Exception as e:
            print(f"Could not load deep learning model: {e}")
            print("Falling back to traditional image processing methods")
            self.use_deep_learning = False
    
    def traditional_fire_detection(self, frame):
        """
        Detect fire using traditional image processing techniques
        Based on color, intensity, and flicker analysis
        """
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create masks for fire colors
        mask1 = cv2.inRange(hsv, self.lower_fire1, self.upper_fire1)
        mask2 = cv2.inRange(hsv, self.lower_fire2, self.upper_fire2)
        fire_mask = cv2.bitwise_or(mask1, mask2)
        
        # Apply morphological operations to reduce noise
        kernel = np.ones((5, 5), np.uint8)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_CLOSE, kernel)
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours in the fire mask
        contours, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        fire_regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_contour_area:
                # Calculate fire-like features
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / float(h) if h > 0 else 0
                
                # Additional checks for fire characteristics
                roi = frame[y:y+h, x:x+w]
                if roi.size > 0:
                    # Check for high intensity variation (flicker)
                    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    intensity_std = np.std(gray_roi)
                    
                    if intensity_std > 20:  # Fire typically has high intensity variation
                        fire_regions.append((x, y, w, h))
        
        return fire_regions, fire_mask
    
    def deep_learning_detection(self, frame):
        """Detect fire using deep learning model"""
        # This is a placeholder - implement with your actual model
        # You would typically:
        # 1. Preprocess the frame (resize, normalize)
        # 2. Run through the model
        # 3. Return detection results
        
        # For now, fall back to traditional method
        return self.traditional_fire_detection(frame)
    
    def play_alert_audio(self):
        """Play alert audio in a separate thread"""
        try:
            # Ensure file exists before attempting to play
            if not Path(self.audio_file).exists():
                print(f"Alert audio not found: {self.audio_file}")
                return
            pygame.mixer.music.load(self.audio_file)
            pygame.mixer.music.play(-1)  # -1 means loop indefinitely
            self.audio_playing = True
            print(f"Playing alert: {self.audio_file}")
        except Exception as e:
            print(f"Error playing audio: {e}")
            # Fallback to system beep
            import sys
            if sys.platform == 'win32':
                import winsound
                winsound.Beep(1000, 500)
    
    def stop_alert_audio(self):
        """Stop the alert audio"""
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
        self.audio_playing = False
        print("Alert stopped")
    
    def process_frame(self, frame):
        """Process a single frame for fire detection"""
        # Resize for faster processing
        processing_frame = cv2.resize(frame, (640, 480))
        
        # Detect fire using selected method
        if self.use_deep_learning and self.model:
            fire_regions, fire_mask = self.deep_learning_detection(processing_frame)
        else:
            fire_regions, fire_mask = self.traditional_fire_detection(processing_frame)
        
        # Check if fire is detected
        fire_detected = len(fire_regions) > 0
        
        # Update audio based on detection
        if fire_detected and not self.audio_playing:
            # Start audio in a separate thread
            self.audio_thread = threading.Thread(target=self.play_alert_audio)
            self.audio_thread.daemon = True
            self.audio_thread.start()
        elif not fire_detected and self.audio_playing:
            self.stop_alert_audio()
        
        # Draw detection results
        output_frame = processing_frame.copy()
        
        for (x, y, w, h) in fire_regions:
            # Draw bounding box
            cv2.rectangle(output_frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(output_frame, "FIRE DETECTED!", (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Draw filled rectangle with transparency for warning
            overlay = output_frame.copy()
            cv2.rectangle(overlay, (x, y), (x+w, y+h), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.3, output_frame, 0.7, 0, output_frame)
        
        # Display status
        status_text = f"Fire Detected: {len(fire_regions)} regions" if fire_regions else "No Fire Detected"
        status_color = (0, 0, 255) if fire_regions else (0, 255, 0)
        
        cv2.putText(output_frame, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        
        # Show fire mask (for debugging)
        if fire_mask is not None:
            fire_mask_colored = cv2.cvtColor(fire_mask, cv2.COLOR_GRAY2BGR)
            output_frame = np.hstack([output_frame, fire_mask_colored])
        
        return output_frame, fire_detected
    
    def run(self, camera_index=0):
        """
        Main function to run the fire detection system
        
        Args:
            camera_index: Index of camera to use (0 for default webcam)
        """
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Fire Detection System Started")
        print("Press 'q' to quit")
        print("Press 't' to toggle between traditional and deep learning methods")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break
                
                # Process frame
                processed_frame, fire_detected = self.process_frame(frame)
                
                # Display the result
                cv2.imshow('Fire Detection System', processed_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('t'):
                    self.use_deep_learning = not self.use_deep_learning
                    method = "Deep Learning" if self.use_deep_learning else "Traditional"
                    print(f"Switched to {method} method")
                elif key == ord('s'):
                    # Save screenshot
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(f"fire_detection_{timestamp}.jpg", processed_frame)
                    print(f"Screenshot saved: fire_detection_{timestamp}.jpg")
                
        finally:
            # Cleanup
            self.stop_alert_audio()
            cap.release()
            cv2.destroyAllWindows()
            pygame.quit()
            print("System stopped")

# 3. How to Integrate Your Custom Voice/Audio

def prepare_custom_audio():
    """
    Steps to integrate your custom voice/audio:
    
    1. Supported Audio Formats:
       - MP3 (recommended)
       - WAV
       - OGG
    
    2. Create your alert audio file:
       You can:
       - Record your own voice using a microphone
       - Use text-to-speech to generate audio
       - Use any existing audio file
    
    3. Text-to-Speech Example (using gTTS):
    """
    from gtts import gTTS
    import os
    
    # Create custom alert message
    alert_text = "Warning! Fire detected! Please evacuate immediately!"
    
    # Generate speech
    tts = gTTS(text=alert_text, lang='en')
    tts.save("custom_alert.mp3")
    print("Custom audio file created: custom_alert.mp3")

# 4. Alternative: Using pyttsx3 for Text-to-Speech (no audio file needed)
class VoiceAlertSystem:
    def __init__(self):
        import pyttsx3
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)  # Speed of speech
        self.engine.setProperty('volume', 1.0)  # Volume 0.0 to 1.0
        
        # Get available voices
        voices = self.engine.getProperty('voices')
        # For female voice (if available)
        # self.engine.setProperty('voice', voices[1].id)
    
    def speak_alert(self, text="Fire detected! Warning!"):
        """Speak alert message"""
        self.engine.say(text)
        self.engine.runAndWait()

# 5. Main execution
if __name__ == "__main__":
    # Option 1: Using pre-recorded audio file
    # system = FireDetectionSystem(audio_file_path="your_custom_alert.mp3")
    
    # Prefer the provided AB_mkba.mp3 in the same folder as this script
    audio_candidate = Path(__file__).parent.joinpath("AB_mkba.mp3")
    if audio_candidate.exists():
        audio_file = str(audio_candidate)
    else:
        print("Warning: AB_mkba.mp3 not found in script directory; using fallback audio.")
        audio_file = Path("custom_alert.mp3")
        if not audio_file.exists():
            print("Creating default alert audio...")
            prepare_custom_audio()
        audio_file = str(Path("custom_alert.mp3"))

    # Initialize and run the system
    system = FireDetectionSystem(audio_file_path=audio_file)
    
    # Optional: Load deep learning model
    # system.load_deep_learning_model()
    
    # Run the system (0 for default webcam, or use video file path)
    system.run(camera_index=0)
    
    # For using a video file instead of camera:
    # system.run(camera_index="path/to/video.mp4")