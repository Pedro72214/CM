from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import QTimer, Qt
import cv2

class CameraView(QWidget):
    """
    A QWidget that displays a camera feed and performs object and face detection.
    """
    def __init__(self, camera_index, detector, face_recognizer, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.camera_index = camera_index
        self.cap = cv2.VideoCapture(camera_index)
        self.face_recognizer = face_recognizer # Use the shared instance

        self.image_label = QLabel(self)
        self.image_label.setScaledContents(True)

        self.camera_name_label = QLabel(f"Camera {self.camera_index + 1}", self)

        self.layout = QVBoxLayout(self)
        self.layout.addWidget(self.camera_name_label)
        self.layout.addWidget(self.image_label)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.setMinimumSize(320, 240)

        self.detected_count = {label: 0 for label in self.detector.target_classes}

    def start_camera(self):
        """
        Starts the camera feed.
        """
        if not self.cap.isOpened():
            print(f"Error: Camera {self.camera_index} couldn't be opened.")
            return
        self.timer.start(30)

    def stop_camera(self):
        """
        Stops the camera feed.
        """
        self.timer.stop()
        if self.cap.isOpened():
            self.cap.release()

    def update_frame(self):
        """
        Updates the camera view with a new frame, including detection results.
        """
        success, frame = self.cap.read()
        if success:
            # Object detection
            frame, label_counts = self.detector.detect_objects(frame)

            # Face recognition
            results = self.face_recognizer.recognize_face(frame)
            if results:
                frame = self.face_recognizer.draw_results(frame, results)

            # Convert to displayable format
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = frame_rgb.shape
            bytes_per_line = ch * w
            q_img = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            self.image_label.setPixmap(QPixmap.fromImage(q_img))

            # Update the main window with detection info
            detected_count = sum(label_counts.values())
            if self.detector.main_window:
                self.detector.main_window.gui_update(self.camera_index, detected_count, label_counts)

    def closeEvent(self, event):
        """
        Handles the widget close event.
        """
        self.stop_camera()
        super().closeEvent(event)
