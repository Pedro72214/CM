# Camera Project

This project is a comprehensive surveillance and monitoring application built with Python and PyQt6. It provides a flexible multi-camera interface for real-time object detection and face recognition, along with user management and reporting features.

## Architecture

The project has been refactored from a single script into a scalable, modular architecture to improve maintainability and extensibility. The key components are:

- **`main.py`**: The entry point of the application. It handles user authentication through a login dialog before launching the main window.
- **`camera_project/`**: The main package containing the application's source code.
    - **`core/`**: Contains the backend logic for computer vision tasks.
        - `object_detection.py`: Manages the loading of the object detection model (SSD MobileNet) and processing video frames to detect objects.
        - `face_recognition.py`: Handles the face recognition logic using a pre-trained LBPH Face Recognizer model.
        - `face_training.py`: Manages the process of training the face recognition model with new face images.
    - **`ui/`**: Contains all the PyQt6 user interface components.
        - `main_window.py`: The central hub of the application, bringing together the camera feeds, control panel, and other UI elements.
        - `add_face_window.py`: A dedicated window for capturing and adding new faces to the recognition system.
        - `camera_view.py`: A widget that displays a single camera feed and overlays detection results.
        - `control_panel.py`: Provides controls for starting/stopping cameras and configuring detection parameters.
        - `excel_widget.py`: A widget for viewing and filtering detection reports.
        - `management_dialog.py`: A comprehensive dialog for user account management and configuring detectable objects.
    - **`threads/`**: Contains `QThread` workers for running background tasks to keep the UI responsive.
        - `image_capture_thread.py`: Captures images from the camera for face recognition training.
        - `training_thread.py`: Runs the face model training process in the background.
        - `voice_listener_thread.py`: Listens for voice commands using the Vosk toolkit.
    - **`utils/`**: Contains utility classes and functions.
        - `message_dialogs.py`: Provides standardized message boxes for errors, warnings, and information.
- **`tests/`**: Contains unit tests for the project.
    - `test_auth.py`: Tests the password hashing and verification logic.
- **`data/`**: Directory for storing data like face recognition models and training images.
- **`model/`**: Directory for storing the object detection model files (`.pb`, `.pbtxt`) and class names (`coco.names`).

## Features

- **Multi-Camera Support**: View and process feeds from multiple cameras simultaneously.
- **Object Detection**: Real-time detection of 80 common objects using a pre-trained COCO model.
- **Face Recognition**: Recognize known individuals and identify unknown ones.
- **User Management**: A secure login system with hashed passwords and different user roles (Administrator, Regular User).
- **Voice Commands**: Control the application using Arabic voice commands.
- **Reporting**: Automatically saves detection events to a CSV file for later analysis.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install system dependencies:**
    - **PortAudio** (for voice commands):
      ```bash
      sudo apt-get update && sudo apt-get install -y portaudio19-dev
      ```
    - **Qt XCB Plugin Libraries** (for the GUI):
      ```bash
      sudo apt-get install -y libxcb-cursor0 libxcb-xinerama0 libxcb-xkb1 libxcb-render0 libxcb-image0 libxcb-icccm4 libxcb-sync1 libxcb-keysyms1 libxcb-randr0 libxcb-shape0
      ```

3.  **Install Python dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: A `requirements.txt` file should be created for a clean setup. For now, install manually as done during testing)*
    ```bash
    pip install PyQt6 opencv-python-headless pandas pyttsx3 vosk pyaudio bcrypt
    ```

4. **Download Models:**
   - **Object Detection Model:** Make sure the `model` directory contains the `frozen_inference_graph.pb`, `ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt`, and `coco.names` files.
   - **Vosk Voice Model:** Download the Arabic model from the [Vosk website](https://alphacephei.com/vosk/models) and place it in the `model` directory.

## How to Run

1.  **Run the application:**
    ```bash
    python main.py
    ```

2.  **First-time Login:**
    - The application will create a `users.db` file.
    - A default administrator account is created with:
        - **Username:** `admin`
        - **Password:** `admin`
    - Log in with these credentials to start the application. You can create new users in the "Admin" panel.

## Testing

To run the unit tests, execute the following command from the root directory:
```bash
python -m unittest discover tests
```
