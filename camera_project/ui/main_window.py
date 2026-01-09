from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QGridLayout, QListWidget,
                               QStackedWidget, QMessageBox, QDialog, QComboBox)
from PyQt6.QtCore import Qt, QTimer
import pyttsx3
import time
import pandas as pd
import os
from collections import Counter

from ..core.object_detection import ObjectDetection
from ..core.face_recognition import FaceRecognitionSystem
from ..threads.voice_listener_thread import VoiceListenerBot
from .camera_view import CameraView
from .control_panel import Control_Panel
from .excel_widget import Excel_Widget
from .management_dialog import Management_Dialog
from ..utils.message_dialogs import MessagesDialog

class MainWindow(QMainWindow, MessagesDialog):
    """
    The main window of the application, integrating all components.
    """
    def __init__(self, typeAccont):
        super().__init__()
        self.setWindowTitle("Object Detection with Multiple Cameras")
        self.type_accont = typeAccont

        # Initialize core components
        self.detector = ObjectDetection()
        self.detector.main_window = self
        self.face_recognizer = FaceRecognitionSystem() # Create a single shared instance
        self.engine = pyttsx3.init()

        # UI state
        self.camera_views = []
        self.camera_info = {}
        self.alert_label = []
        self.report_data = []
        self.temp_detected = []
        self.last_save_time = time.time()

        self.init_ui()

        # Timer for saving reports
        self.save_timer = QTimer(self)
        self.save_timer.timeout.connect(self.save_report)
        self.save_timer.start(30000) # Save every 30 seconds

        # Voice listener thread
        vosk_model_path = './model/vosk-model-ar-0.22-linto-1.1.0/vosk-model-ar-0.22-linto-1.1.0'
        if os.path.exists(vosk_model_path):
            self.recognition_thread = VoiceListenerBot(vosk_model_path)
            self.recognition_thread.text_detected.connect(self.fun_bot)
            self.recognition_thread.start()
        else:
            print("Vosk model not found, voice commands will be disabled.")

    def init_ui(self):
        """Initializes the main user interface."""
        main_widget = QWidget()
        parent_layout = QVBoxLayout()
        main_layout = QHBoxLayout()

        # Header
        header_layout = self.create_header()
        parent_layout.addLayout(header_layout)

        # Control Panel
        self.control = Control_Panel(self.detector, self)
        self.control.start_button.clicked.connect(self.start_cameras)
        self.control.stop_button.clicked.connect(self.stop_cameras)
        self.control.alert_settings_button.clicked.connect(self.open_alert_settings)
        self.control.set_alert_button.clicked.connect(self.open_alert_dialog)
        self.control.target_classes_list.itemSelectionChanged.connect(self.up_data_class_name)
        self.control.num_cameras_spinbox.valueChanged.connect(self.start_cameras)

        # Main Display (stacked widget for different views)
        self.main_display = QStackedWidget()
        self.main_display.addWidget(self.control)
        self.Excel_gui = Excel_Widget(self)
        self.main_display.addWidget(self.Excel_gui)

        # Camera Views
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        scroll_content = QWidget()
        self.scroll_layout = QGridLayout(scroll_content)
        self.scroll_area.setWidget(scroll_content)

        # Camera List
        self.camera_list_widget = QListWidget(self)
        self.camera_list_widget.setFixedWidth(200)

        main_layout.addWidget(self.main_display)
        main_layout.addWidget(self.scroll_area)
        main_layout.addWidget(self.camera_list_widget)

        parent_layout.addLayout(main_layout)
        main_widget.setLayout(parent_layout)
        self.setCentralWidget(main_widget)
        self.apply_stylesheet(main_widget)

    def create_header(self):
        """Creates the header section of the UI."""
        header_layout = QHBoxLayout()
        header_label = QLabel("Object Detection System", self)
        header_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #fff;")

        main_button = QPushButton('Main Page')
        main_button.clicked.connect(lambda: self.display_page(0))

        excel_button = QPushButton('Reports')
        excel_button.clicked.connect(lambda: self.display_page(1))

        admin_button = QPushButton('Admin')
        admin_button.clicked.connect(self.open_window_admin)

        header_layout.addWidget(header_label)
        header_layout.addStretch()
        header_layout.addWidget(main_button)
        header_layout.addWidget(excel_button)
        header_layout.addWidget(admin_button)
        return header_layout

    def apply_stylesheet(self, widget):
        """Applies a stylesheet to the main widget."""
        widget.setStyleSheet("""
            QWidget { background-color: #2c2f38; color: #fff; }
            QPushButton { background-color: #444; border-radius: 5px; padding: 8px; }
            QLabel { color: #fff; font-size: 16px; }
            QListWidget { border: 1px solid #444; }
        """)

    def display_page(self, index):
        self.main_display.setCurrentIndex(index)

    def start_cameras(self):
        """Starts the camera feeds based on the control panel settings."""
        self.stop_cameras()
        max_cameras = self.control.num_cameras_spinbox.value()
        target_classes = [item.text() for item in self.control.target_classes_list.selectedItems()]
        self.detector.target_classes = target_classes

        # Reload labels in case they have changed
        self.face_recognizer.load_labels()

        for i in range(max_cameras):
            # Pass the shared face_recognizer instance to each view
            camera_view = CameraView(i, self.detector, self.face_recognizer, self)
            self.camera_views.append(camera_view)
            self.scroll_layout.addWidget(camera_view, i // 2, i % 2)
            camera_view.start_camera()
            self.camera_list_widget.addItem(f"Camera {i + 1}")
            self.camera_info[f"Camera {i + 1}"] = {'count': 0, 'types': {}}

    def stop_cameras(self):
        """Stops all active camera feeds."""
        for view in self.camera_views:
            view.stop_camera()
            self.scroll_layout.removeWidget(view)
            view.deleteLater()
        self.camera_views.clear()
        self.camera_list_widget.clear()

    def up_data_class_name(self):
        """Updates the target classes for detection."""
        self.detector.target_classes = [item.text() for item in self.control.target_classes_list.selectedItems()]

    def gui_update(self, camera_index, detected_count, label_counts):
        """Updates the GUI with detection information from a camera."""
        camera_name = f"Camera {camera_index + 1}"
        self.camera_info[camera_name] = {"count": detected_count, "types": label_counts}

        detected_shapes = [label for label, count in label_counts.items() if count > 0 for _ in range(count)]
        if detected_shapes:
            self.temp_detected.append((camera_name, detected_shapes))
            for label in detected_shapes:
                if label in self.alert_label:
                    self.speak_alert(f"Alert: {label} detected at {camera_name}")
                    QMessageBox.warning(self, "Alert!", f"Alert!\nCamera: {camera_name}\nShape: {label}")

        self.update_camera_list()

    def update_camera_list(self):
        """Updates the list of cameras with current detection stats."""
        self.camera_list_widget.clear()
        for camera, info in self.camera_info.items():
            details = "\n".join([f" - {label}: {count}" for label, count in info["types"].items() if count > 0])
            self.camera_list_widget.addItem(f"{camera}\nDetected: {info['count']}\n{details}")

    def open_window_admin(self):
        """Opens the admin management dialog."""
        if self.type_accont == 'Administrator': # Assuming this is the admin type
            dialog = Management_Dialog(self)
            dialog.exec()
        else:
            self.Window_Warning('Access denied. Administrator privileges required.')

    def open_alert_settings(self):
        """Opens the alert settings dialog."""
        dialog = self.control.open_alert_settings()

    def open_alert_dialog(self):
        """Opens a dialog to set a specific alert shape."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Set Alert Shape")
        layout = QVBoxLayout(dialog)
        combo_box = QComboBox(dialog)
        combo_box.addItems(self.detector.classnames)
        select_button = QPushButton("Set Alert", dialog)
        select_button.clicked.connect(lambda: self.set_alert_label(combo_box.currentText(), dialog))
        layout.addWidget(QLabel("Select a shape for alerts:", dialog))
        layout.addWidget(combo_box)
        layout.addWidget(select_button)
        dialog.exec()

    def set_alert_label(self, label, dialog):
        """Sets the shape for which to trigger alerts."""
        if label not in self.alert_label:
            self.alert_label.append(label)
        QMessageBox.information(self, "Alert Set", f"Alert set for shape: {label}")
        dialog.close()

    def speak_alert(self, message):
        """Uses text-to-speech to voice an alert."""
        self.engine.say(message)
        self.engine.runAndWait()

    def save_report(self):
        """Saves the detection report to a CSV file."""
        if not self.temp_detected:
            return

        report_data = []
        for camera_name, shapes in self.temp_detected:
            shape_counts = Counter(shapes)
            for shape, count in shape_counts.items():
                report_data.append({
                    "Time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "Camera": camera_name,
                    "Shape": shape,
                    "Count": count
                })

        if report_data:
            df = pd.DataFrame(report_data)
            file_path = "detection_report.csv"
            df.to_csv(file_path, mode='a', header=not os.path.exists(file_path), index=False)
            print(f"Report saved at {time.ctime()}")
            self.temp_detected.clear()

    def fun_bot(self, text):
        """Handles voice commands."""
        print(f"Received command: {text}")
        # Command processing logic here...

    def closeEvent(self, event):
        """Handles the main window close event."""
        self.stop_cameras()
        if hasattr(self, 'recognition_thread'):
            self.recognition_thread.stop()
        self.save_report()
        event.accept()
