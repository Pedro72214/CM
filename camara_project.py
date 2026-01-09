import sys
import pyaudio
import time,os,pyttsx3
from PyQt6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget, QSpinBox, QPushButton, QGridLayout, QListWidget, QScrollArea, QHBoxLayout, QFileDialog, QMessageBox, QSplitter,QComboBox,QMenuBar,QCompleter,QMainWindow,QLineEdit,QTableWidget,QTableWidgetItem,QLabel,QHBoxLayout,QStackedWidget,QToolBar,QScrollArea,QVBoxLayout,QPushButton,QGridLayout,QSpinBox,QCheckBox,QTextBrowser,QSlider,QFileDialog,QMessageBox,QDialog,QDialogButtonBox, QTabWidget, QGraphicsView,QInputDialog
import sys
from PyQt6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget, QSpinBox, QPushButton, QGridLayout, QListWidget, QScrollArea, QHBoxLayout,QFileDialog, QMessageBox, QSplitter,QComboBox,QMenuBar,QCompleter,QMainWindow,QLineEdit,QTableWidget,QTableWidgetItem,QLabel,QHBoxLayout,QStackedWidget,QToolBar,QScrollArea,QVBoxLayout,QPushButton,QGridLayout,QSpinBox,QCheckBox,QTextBrowser,QSlider,QMessageBox,QDialog,QDialogButtonBox, QTabWidget, QGraphicsView,QInputDialog,QWidget, QSpacerItem, QSizePolicy, QProgressBar
from PyQt6.QtGui import QAction ,QIcon, QImage,QPixmap,QFont
from PyQt6.QtCore import Qt ,QStringListModel ,QTimer, QThread, pyqtSignal
import pandas as pd
import numpy as np
import sqlite3
import pickle
import os
from vosk import Model, KaldiRecognizer
import cv2
import json
import shutil
import sys
import time
import threading
from collections import Counter
import numpy as np
import sqlite3
from PyQt6.QtCore import QTimer

import matplotlib.pyplot as plt



class ObjectDetection:
    def __init__(self, max_cameras=1, target_classes=None):
        self.classnames = []
        self.classfile = './model/coco.names'
        with open(self.classfile, 'r+') as f:
            self.classnames = f.read().rstrip('\n').split('\n')

        self.target_classes = target_classes if target_classes else self.classnames
        self.config = './model/ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
        self.weights = './model/frozen_inference_graph.pb'
        self.net = cv2.dnn_DetectionModel(self.weights, self.config)
        self.net.setInputSize(224, 224)
        self.net.setInputScale(1.0 / 127.5)
        self.net.setInputMean((127.5, 127.5, 127.5))
        self.net.setInputSwapRB(True)

        self.max_cameras = max_cameras
        self.video_sources = [cv2.VideoCapture(i) for i in range(self.max_cameras)]

    def detect_objects(self, img):
        classIds, confs, bbox = self.net.detect(img, confThreshold=0.5)
        detected_labels = set()
        label_counts = {label: 0 for label in self.target_classes}

        if len(classIds) != 0:
            for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
                label = ''
                try:
                    label = self.classnames[classId - 1]
                    
                    if label not in self.target_classes:
                        continue
                except Exception as e:
                    print(e)
                color = (200, 0, 0) if label == 'person' else (0, 255, 0)
                cv2.rectangle(img, box, color=color, thickness=2)
                cv2.putText(img, label, (box[0] + 10, box[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, thickness=2)

                detected_labels.add(label)
                label_counts[label] += 1

        return img, label_counts

class TrainingThread(QThread):
    progress_updated = pyqtSignal(int)
    training_finished = pyqtSignal()

    def __init__(self, path_folder, haar_cascade_path, model_path, parent=None):
        super().__init__(parent)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + haar_cascade_path)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.path_folder = path_folder
        self.model_path = model_path
        self.DATA_FACE_FILE = './data/data_FaceRecognitionSystem/labels_face.json'

    def _prepare_training_data(self):
        faces = []
        ids = []
        face_count = 0  # العد للتحقق من عدد الوجوه المكتشفة
        for path, subdirnames, filenames in os.walk(self.path_folder):
            for filename in filenames:
                if filename.startswith("."):
                    continue
                img_path = os.path.join(path, filename)
                id_ = int(os.path.basename(path))
                img = cv2.imread(img_path)
                if img is None:
                    continue
                gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                face_rects = self.face_cascade.detectMultiScale(gray_img, scaleFactor=1.32, minNeighbors=5)
                if len(face_rects) != 1:
                    continue
                (x, y, w, h) = face_rects[0]
                roi_gray = gray_img[y:y + h, x:x + w]
                faces.append(roi_gray)
                ids.append(id_)
                face_count += 1  # زيادة العداد عندما يتم اكتشاف وجه

        if face_count == 0:
            print("لا توجد وجوه مكتشفة. تأكد من وجود صور لوجوه صالحة.")
            return [], []

        return faces, ids

    def run(self):
        faces, ids = self._prepare_training_data()

        if len(faces) == 0 or len(ids) == 0:
            print("بيانات التدريب غير كافية.")
            self.training_finished.emit()
            return

        self.recognizer.train(faces, np.array(ids))
        self.recognizer.save(self.model_path)
        self.up_data_json()
        self.delete_temp()
        self.training_finished.emit()

class FaceRecognitionSystem:
    def __init__(self, haar_cascade_path='haarcascade_frontalface_default.xml', model_path='./data/data_FaceRecognitionSystem/trained_model.yml'):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades+haar_cascade_path)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.labels = {}
        self.model_path = model_path
        if self.model_path and os.path.exists(self.model_path):
            self.recognizer.read(self.model_path)

    def train_model(self):
        faces, ids = self._prepare_training_data('./data/training_images')
        self.recognizer.train(faces, np.array(ids))
        self.recognizer.save(self.model_path)
        print(f"Model trained and saved at {self.model_path}")

    def recognize_face(self, frame):
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray_frame, scaleFactor=1.32, minNeighbors=5)

        results = []
        for (x, y, w, h) in faces:
            roi_gray = gray_frame[y:y+h, x:x+w]
            label, confidence = self.recognizer.predict(roi_gray)
            if confidence < 50:  
                name = self.labels.get(label, "Unknown")
                results.append(((x, y, w, h), name))
            else:
                return None

        return results

    def draw_results(self, frame, results):
        for (x, y, w, h), name in results:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            if name:
                cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        return frame

    def _prepare_training_data(self, directory):
        faces = []
        ids = []
        for path, subdirnames, filenames in os.walk(directory):
            for filename in filenames:
                if filename.startswith("."):
                    continue
                img_path = os.path.join(path, filename)
                id_ = int(os.path.basename(path))
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Image {img_path} not loaded properly")
                    continue
                gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                face_rects = self.face_cascade.detectMultiScale(gray_img, scaleFactor=1.32, minNeighbors=5)
                if len(face_rects) != 1:
                    continue
                (x, y, w, h) = face_rects[0]
                roi_gray = gray_img[y:y+h, x:x+w]
                faces.append(roi_gray)
                ids.append(id_)
        return faces, ids

    def load_labels(self):
        labels = {}
        for path ,dir,names in os.walk('./data/training_images'):
            for name in names:
                if name.lower().endswith(('.png','.jpg','.jpeg')):
                    labels[int(os.path.basename(path))] = name.split('.')[0]
                    break
        self.labels = labels

class ImageCaptureThread(QThread):
    progress_updated = pyqtSignal(int)

    def __init__(self, subfolder_path, cap, face_cascade_path):
        super().__init__()
        self.subfolder_path = subfolder_path
        self.cap = cap
        self.train = Training_Face_Model()
        
        self.running = True
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades+face_cascade_path)

    def detect_face(self, image):
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return self.face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5)

    def crop_faces(self, image, faces):
        return [image[y:y+h, x:x+w] for (x, y, w, h) in faces]

    def run(self):
        base_size, size_step, number_of_resizes = 480, 100, 5
        sizes = [(base_size - i * size_step, base_size - i * size_step) for i in range(number_of_resizes)]
        for i in range(100):
            if not self.running:
                break
            ret, frame = self.cap.read()
            if ret:
                faces = self.detect_face(frame)
                if len(faces) > 0:
                    cropped_images = self.crop_faces(frame, faces)
                    for j, img in enumerate(cropped_images):
                        for k, size in enumerate(sizes):
                            resized_image = cv2.resize(img, size)
                            output_path = os.path.join(self.subfolder_path, f'image_{i}_face{j}_size{k}.jpg')
                            cv2.imwrite(output_path, resized_image)
                            output_path = os.path.join(self.subfolder_path, f'image_{i+100}_face{j+100}_size{k+100}.jpg')
                            cv2.imwrite(output_path, frame)
                self.progress_updated.emit(i + 1)
            self.msleep(200)
        self.stop()

    def stop(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.train.run()
        self.running = False
        self.wait()

class Training_Face_Model:
    def __init__(self, haar_cascade_path='haarcascade_frontalface_default.xml', model_path='./data/data_FaceRecognitionSystem/trained_model.yml',path_folder='./data/training_images'):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades+haar_cascade_path)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.DATA_FACE_FILE = './data/data_FaceRecognitionSystem/labels_face.json'
        self.path_folder = path_folder
        self.progress_bar = None
        self.model_path = model_path
        if self.model_path and os.path.exists(self.model_path):
            self.recognizer.read(self.model_path)
    def set_ProgressBar(self,ProgressBar):
        self.progress_bar = ProgressBar
    def up_data_json(self):
        if os.path.exists(self.DATA_FACE_FILE):
            with open(self.DATA_FACE_FILE, "r+") as file:
                labels = json.load(file)
                labels = {int(k):v for k,v in labels.items()}
            file.close()
        else:
            labels = {}
        
        for path ,dir,names in os.walk('./data/training_images'):
            for name in names:
                if name.lower().endswith(('.png','.jpg','.jpeg')):
                    labels[int(os.path.basename(path))] = name.split('.')[0]
                    break
        with open(self.DATA_FACE_FILE, "w+") as file:
            json.dump(labels,file)
            
        file.close()
    def _prepare_training_data(self):
        faces = []
        ids = []
        for path, subdirnames, filenames in os.walk(self.path_folder):
            for filename in filenames:
                if filename.startswith("."):
                    continue
                img_path = os.path.join(path, filename)
                id_ = int(os.path.basename(path))
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Image {img_path} not loaded properly")
                    continue
                gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                face_rects = self.face_cascade.detectMultiScale(gray_img, scaleFactor=1.32, minNeighbors=5)
                if len(face_rects) != 1:
                    continue
                (x, y, w, h) = face_rects[0]
                roi_gray = gray_img[y:y+h, x:x+w]
                faces.append(roi_gray)
                ids.append(id_)
        return faces, ids

    def delete_temp(self):
        subfolders = [f for f in os.listdir(self.path_folder) if os.path.isdir(os.path.join(self.path_folder, f))]
        
        for subfolder in subfolders:
            subfolder_path = os.path.join(self.path_folder, subfolder)
            shutil.rmtree(subfolder_path)
            print(f"تم حذف المجلد: {subfolder_path}")
    
    def run(self):
        faces, ids = self._prepare_training_data()
        self.recognizer.train(faces, np.array(ids))
        self.recognizer.save(self.model_path)
        self.up_data_json()
        self.delete_temp()

class Add_Face_In_Training(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Face Recognition System")
        self.setGeometry(100, 100, 800, 600)
        self.setStyleSheet(self.get_stylesheet())
        self.main_layout = QVBoxLayout(self)
        self.cap = None
        self.timer = QTimer(self)
        self.capture_thread = None
        
        self.face_cascade_path = "haarcascade_frontalface_default.xml"
        self.init_ui()

    def init_ui(self):
        title_label = QLabel("Face Recognition System")
        title_label.setFont(QFont("Arial", 20, QFont.Weight.Bold))
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(title_label)

        self.video_label = QLabel("Camera Feed")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setFixedSize(640, 480)
        self.main_layout.addWidget(self.video_label)

        self.start_camera_button = QPushButton("Start Camera")
        self.start_camera_button.setFont(QFont("Arial", 14))
        self.start_camera_button.clicked.connect(self.start_capture)
        self.main_layout.addWidget(self.start_camera_button)

        self.start_capture_button = QPushButton("Capture Images")
        self.start_capture_button.setFont(QFont("Arial", 14))
        self.start_capture_button.clicked.connect(self.start_image_capture)
        self.start_capture_button.hide()
        self.main_layout.addWidget(self.start_capture_button)

        # Renaming input field (previously in TrainingFaceModel)
        self.label = QLabel("اسم البصمه الجديده")
        self.main_layout.addWidget(self.label)

        self.input_field = QLineEdit()
        self.main_layout.addWidget(self.input_field)

        # Progress bar (shared with TrainingFaceModel)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setFormat("")
        self.progress_bar.hide()
        self.main_layout.addWidget(self.progress_bar)

        self.main_layout.addSpacerItem(QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding))

        self.status_label = QLabel("")
        self.status_label.setFont(QFont("Arial", 12))
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(self.status_label)

    def start_capture(self):
        base_folder = './data/training_images'
        if not os.path.exists(base_folder):
            self.status_label.setText("Please select a valid base folder.")
            return

        self.status_label.setText("Starting the camera...")
        self.subfolder_path = self.create_subfolder(base_folder)

        self.cap = cv2.VideoCapture(0)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
        self.start_capture_button.show()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width, channel = frame.shape
            bytes_per_line = channel * width
            q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_RGB888)
            self.video_label.setPixmap(QPixmap.fromImage(q_image))

    def start_image_capture(self):
        self.progress_bar.show()
        self.progress_bar.setValue(0)
        self.status_label.setText("Capturing images...")
        self.capture_thread = ImageCaptureThread(self.subfolder_path, self.cap, self.face_cascade_path)
        self.capture_thread.progress_updated.connect(self.update_progress)
        self.capture_thread.finished.connect(self.capture_complete)
        self.capture_thread.start()

    def update_progress(self, value):
        self.progress_bar.setValue(value)

    def capture_complete(self):
        self.status_label.setText(f"Capturing complete. Images saved in: {self.subfolder_path}")
        self.progress_bar.hide()
        self.rename_and_start_training()

    def rename_and_start_training(self):
        new_name = self.input_field.text().strip()
        if new_name:
            for root, dirs, files in os.walk(self.subfolder_path):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        old_path = os.path.join(root, file)
                        new_path = os.path.join(root, f"{new_name}.jpg")
                        os.rename(old_path, new_path)
                        break
            self.start_training_thread()

    def start_training_thread(self):
        self.thread = TrainingThread(self.subfolder_path, self.face_cascade_path, './data/data_FaceRecognitionSystem/trained_model.yml')
        self.thread.progress_updated.connect(self.update_progress)
        self.thread.training_finished.connect(self.training_complete)
        self.thread.start()

    def training_complete(self):
        self.status_label.setText("تم اضافه بصمه الوجه بنجاح")
        self.start_capture_button.setEnabled(True)

    def create_subfolder(self, base_folder):
        new_subfolder_name = str(self.load_data())
        new_subfolder_path = os.path.join(base_folder, new_subfolder_name)
        os.makedirs(new_subfolder_path, exist_ok=True)
        return new_subfolder_path

    def load_data(self):
        labels_file = './data/data_FaceRecognitionSystem/labels_face.json'
        if os.path.exists(labels_file):
            with open(labels_file, "r") as file:
                data = json.load(file)
                return int(list(data.keys())[-1]) + 1
        return 0

    def closeEvent(self, event):
        if self.capture_thread and self.capture_thread.isRunning():
            self.capture_thread.stop()
        if self.cap and self.cap.isOpened():
            self.cap.release()
        event.accept()

    @staticmethod
    def get_stylesheet():
        return """
        QWidget {
            background-color: #f0f0f0;
        }
        QLabel {
            color: #333;
        }
        QPushButton {
            background-color: #007BFF;
            color: white;
            border: none;
            border-radius: 5px;
            padding: 10px;
        }
        QProgressBar {
        border: 1px solid #ccc;
        border-radius: 5px;
        background-color: #f0f0f0;
        }
        QProgressBar::chunk {
            background-color: #007BFF;
        }
        QProgressBar::text {
            color: transparent;
        }
        """

class Management_Dialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle("User Management Interface")
        self.setGeometry(100, 100, 800, 600)
        self.count_ceckBox = {}
        self.db_connection = sqlite3.connect("users.db")
        self.db_connection.commit()
        self.create_tables()


        self.object_select = self.loadData()

        main_tap = QTabWidget()
        
        widgrt_1 = QWidget()
        widgrt_2 = QWidget()
        user_table_layout = QVBoxLayout()

        signup_layout = QVBoxLayout()

        self.signup_username_input = QLineEdit()
        self.signup_username_input.setPlaceholderText("الاسم")
        signup_layout.addWidget(QLabel("Username"))
        signup_layout.addWidget(self.signup_username_input)

        self.signup_confpassword_input = QLineEdit()
        self.signup_confpassword_input.setPlaceholderText("كلمه السر")
        
        

        self.signup_password_input = QLineEdit()
        self.signup_password_input.setPlaceholderText("تاكيد كلمه السر")
        self.signup_password_input.setEchoMode(QLineEdit.EchoMode.Password)
        signup_layout.addWidget(QLabel("Create Password"))
        signup_layout.addWidget(self.signup_password_input)
        signup_layout.addWidget(QLabel("confing password"))
        signup_layout.addWidget(self.signup_confpassword_input)
        
        self.account_type_combo = QComboBox()
        self.account_type_combo.addItems(["Regular User", "Administrator"])
        signup_layout.addWidget(self.account_type_combo)


        create_account_button = QPushButton("تفعيل الحساب")
        create_account_button.setStyleSheet("background-color: #4e6ef2; color: white; padding: 10px; font-size: 16px;")
        create_account_button.clicked.connect(self.create_account)
        signup_layout.addWidget(create_account_button)
        
        

        



        self.user_table = QTableWidget()
        self.user_table.setColumnCount(5)
        self.user_table.setHorizontalHeaderLabels(["ID", "Name", "Account Type", "Login Count", "Total Time Spent"])
        self.user_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        user_table_layout.addWidget(self.user_table)

        action_layout = QHBoxLayout()
        
        self.update_button = QPushButton("تعديل")
        self.update_button.clicked.connect(self.update_user)
        action_layout.addWidget(self.update_button)
        
        self.delete_button = QPushButton("حذف")
        self.delete_button.clicked.connect(self.delete_user)
        action_layout.addWidget(self.delete_button)
        
        user_table_layout.addLayout(action_layout)
        
        seting_layout = QVBoxLayout()
        obj_list = ['person', 'bicycle', 'car', 'motorbike', 'aeroplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
            'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant',
            'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
            'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
            'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
            'hot dog', 'pizza', 'donut', 'cake', 'chair', 'sofa', 'pottedplant', 'bed', 'diningtable', 'toilet', 'tvmonitor', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
            'scissors', 'teddy bear', 'hair drier', 'toothbrush']
        seting_layout.addWidget(QLabel('العناصر المراد اكتشافه'))
        self.object_layout = QGridLayout()
        row = 0
        col = 0
        for name in obj_list:
            
            self.object_layout.addWidget(self.Creat_CeckBox(name),row,col)
            row+=1
            if row >9:
                col+=1
                row=0
        seting_layout.addLayout(self.object_layout)
        self.save_classname_button = QPushButton("حفظ التغيرات")
        self.save_classname_button.setStyleSheet("background-color: #4e6ef2; color: white; padding: 10px; font-size: 16px;")
        self.save_classname_button.clicked.connect(lambda:self.Save_Data())
        seting_layout.addWidget(self.save_classname_button)
        widgrt_3 = QWidget()
        widgrt_3.setLayout(seting_layout)
        widgrt_1.setLayout(signup_layout)
        widgrt_2.setLayout(user_table_layout)
        main_tap.addTab(widgrt_1,"انشاء الحسابات")
        main_tap.addTab(widgrt_2,"معلومات قاعده البيانات")
        main_tap.addTab(widgrt_3,"اعدادات الاكتشاف")
        add_face_widget = Add_Face_In_Training(self)
        main_tap.addTab(add_face_widget,"اضافه بصمه وجه")
        
        main_layout = QVBoxLayout()
        main_layout.addWidget(main_tap)
        self.setLayout(main_layout)
        self.load_users()
    def Save_Data(self):
        with open('./model/coco.name', "w+",encoding='utf-8') as file:
            for name in self.object_select:
                file.write(name + '\n')
        file.close()
        self.accept
    def add_all_dectad_object(self):
        object_select = ['person', 'bicycle', 'car', 'motorbike', 'aeroplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
            'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant',
            'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
            'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
            'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
            'hot dog', 'pizza', 'donut', 'cake', 'chair', 'sofa', 'pottedplant', 'bed', 'diningtable', 'toilet', 'tvmonitor', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
            'scissors', 'teddy bear', 'hair drier', 'toothbrush']
        for i in object_select:
            checkbox = self.count_ceckBox[i]
            if checkbox:
                checkbox.setChecked(True)
            if i not in object_select:
                object_select.append(i)
        with open('./model/coco.name', "a+",encoding='utf-8') as file:
            for name in object_select:
                file.write(name + '\n')
        file.close()
        self.accept
    def add_dectad_object(self,port_list):
        object_select = self.loadData()
        print(f"==>> losd object_select: {object_select}")
        if port_list:
            print(f"==>> port_list: {port_list}")
            for i in port_list:
                
                if i not in self.object_select:
                    object_select.append(i)
                checkbox = self.count_ceckBox[i]
                if checkbox:
                    checkbox.setChecked(True)
        print(f"==>> write object_select: {object_select}")
        with open('./model/coco.name', "w+",encoding='utf-8') as file:
            for name in object_select:
                
                file.write(name + '\n')
        file.close()
        self.accept
    def remove_all_dectad_object(self):
        with open('./model/coco.name', "w+",encoding='utf-8') as file:
            file.write(' ')
        file.close()
        self.accept
    def remove_dectad_object(self,port_list):
        object_select = self.loadData()
        if port_list:
            for i in port_list:
                if i in object_select:
                    object_select.remove(i)
                checkbox = self.count_ceckBox[i]
                if checkbox:
                    checkbox.setChecked(False)
                
        with open('./model/coco.name', "w+",encoding='utf-8') as file:
            for name in object_select:
                file.write(name + '\n')
        file.close()
        self.accept
    def Creat_CeckBox(self,name):
        checkbox = QCheckBox(name)
        self.count_ceckBox[name] = checkbox
        if name in self.object_select:
            checkbox.setChecked(True)
        
        checkbox.stateChanged.connect(lambda:self.addItem_WithObj(checkbox))
        return checkbox
    def addItem_WithObj(self,obj):
        if obj.isChecked():
            if obj.text() not in self.object_select:
                self.object_select.append(obj.text())
        else:
            self.object_select.remove(obj.text())
    def create_account(self):
        name = self.signup_username_input.text()
        password = self.signup_password_input.text()
        confirm_password = self.signup_confpassword_input.text()
        account_type = self.account_type_combo.currentText()

        if not name or not password or not confirm_password:
            QMessageBox.warning(self, "Input Error", "All fields are required.")
            return

        if password != confirm_password:
            QMessageBox.warning(self, "Input Error", "Passwords do not match.")
            return

        cursor = self.db_connection.cursor()
        cursor.execute("INSERT INTO users (name, password, account_type) VALUES (?, ?, ?)", (name, password, account_type))
        self.db_connection.commit()
        QMessageBox.information(self, "Success", "Account created successfully.")
        self.load_users()
    def create_tables(self):
        cursor = self.db_connection.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                password TEXT NOT NULL,
                account_type TEXT NOT NULL,
                login_count INTEGER DEFAULT 0,
                total_time_spent REAL DEFAULT 0
            )
        ''')
        self.db_connection.commit()

    def loadData(self):
        if os.path.exists('./model/coco.name'):
            with open('./model/coco.name', "r+",encoding='utf-8') as file:
                lines = file.readlines()
                return [line.split('\n')[0] for line in lines]
            
        return []
    def load_users(self):
        cursor = self.db_connection.cursor()
        cursor.execute("SELECT id, name, account_type, login_count, total_time_spent FROM users")
        users = cursor.fetchall()

        self.user_table.setRowCount(len(users))
        for row_idx, user in enumerate(users):
            for col_idx, value in enumerate(user):
                self.user_table.setItem(row_idx, col_idx, QTableWidgetItem(str(value)))
    
    def update_user(self):
        current_row = self.user_table.currentRow()
        if current_row == -1:
            QMessageBox.warning(self, "Selection Error", "Please select a user to update.")
            return

        user_id = self.user_table.item(current_row, 0).text()
        new_name, ok = QInputDialog.getText(self, "Update User", "Enter new name:")

        if ok and new_name:
            cursor = self.db_connection.cursor()
            cursor.execute("UPDATE users SET name = ? WHERE id = ?", (new_name, user_id))
            self.db_connection.commit()
            QMessageBox.information(self, "Success", "User updated successfully.")
            self.load_users()

    def delete_user(self):
        current_row = self.user_table.currentRow()
        if current_row == -1:
            QMessageBox.warning(self, "Selection Error", "Please select a user to delete.")
            return

        user_id = self.user_table.item(current_row, 0).text()

        confirm = QMessageBox.question(self, "Confirm Deletion", "Are you sure you want to delete this user?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if confirm == QMessageBox.StandardButton.Yes:
            cursor = self.db_connection.cursor()
            cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
            self.db_connection.commit()
            QMessageBox.information(self, "Success", "User deleted successfully.")
            self.load_users()

    def closeEvent(self, event):
        self.db_connection.close()
        event.accept()

class MessagesDialog:
    def Window_Erorr(self,erorr):
        window = QMessageBox()
        window.setWindowTitle("خطاء")
        window.setText(str(erorr))
        window.setIcon(QMessageBox.Icon.Critical)
        window.setStandardButtons(QMessageBox.StandardButton.Ok)
        window.exec()
    def Window_Information(self,info,titel):
        window = QMessageBox()
        window.setWindowTitle(titel)
        window.setText(str(info))
        window.setIcon(QMessageBox.Icon.Information)
        window.setStandardButtons(QMessageBox.StandardButton.Ok)
        window.exec()
    def Window_Warning(self,warning):
        window = QMessageBox()
        window.setWindowTitle("تحذير")
        window.setText(str(warning))
        window.setIcon(QMessageBox.Icon.Warning)
        window.setStandardButtons(QMessageBox.StandardButton.Ok)
        window.exec()

class Excel_Widget(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle("Excel Report Viewer")
        self.resize(1200, 800)

        self.current_file = "detection_report.csv"  
        self.data = None
        self.original_data = None  
        self.previous_data = None  # للاحتفاظ بنسخة للتراجع

        main_layout = QVBoxLayout()

        # Menu Bar
        self.menu_bar = QMenuBar()
        self.init_menu_bar()
        main_layout.addWidget(self.menu_bar)

        # Main Sections
        self.init_main_sections(main_layout)

        self.setLayout(main_layout)

        self.load_excel_from_path(self.current_file)

    def init_menu_bar(self):
        file_menu = self.menu_bar.addMenu("File")
        
        save_action = QAction("Save", self)
        save_action.triggered.connect(self.save_excel_file)

        undo_action = QAction("Undo", self)
        undo_action.triggered.connect(self.undo_last_action)

        new_file_action = QAction("New File", self)
        new_file_action.triggered.connect(self.create_new_file)

        load_file_action = QAction("Load File", self)
        load_file_action.triggered.connect(self.load_excel_file)

        file_menu.addAction(save_action)
        file_menu.addAction(undo_action)
        file_menu.addAction(new_file_action)
        file_menu.addAction(load_file_action)

    def init_main_sections(self, main_layout):
        layout = QVBoxLayout()

        file_section_layout = QHBoxLayout()
        self.file_label = QLabel("No file loaded")
        file_section_layout.addWidget(self.file_label)
        layout.addLayout(file_section_layout)

        # Data Table Section
        self.data_table = QTableWidget()
        layout.addWidget(self.data_table)

        # Filter Section with Autocomplete
        filter_section_layout = QHBoxLayout()
        self.filter_input = QLineEdit()
        self.filter_input.setPlaceholderText("Enter filter criteria")
        self.filter_input.textChanged.connect(self.apply_filter)

        self.completer = QCompleter()
        self.filter_input.setCompleter(self.completer)
        filter_section_layout.addWidget(self.filter_input)
        layout.addLayout(filter_section_layout)

        main_layout.addLayout(layout)

    def load_excel_file(self):
        file_dialog = QFileDialog(self)
        file_dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        file_dialog.setNameFilter("Excel Files (*.xlsx *.csv)")
        if file_dialog.exec():
            self.current_file = file_dialog.selectedFiles()[0]
            self.load_excel_from_path(self.current_file)

    def load_excel_from_path(self, path):
        try:
            self.data = pd.read_csv(path)
            self.original_data = self.data.copy() 
            self.file_label.setText(f"Loaded: {path}")
            self.populate_data_table()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load Excel file:\n{e}")

    def save_excel_file(self):
        if self.current_file:
            self.data.to_csv(self.current_file, index=False)
            QMessageBox.information(self, "Save", "File saved successfully.")

    def undo_last_action(self):
        if self.previous_data is not None:
            self.data = self.previous_data.copy()
            self.populate_data_table()
            QMessageBox.information(self, "Undo", "Last action undone.")

    def create_new_file(self):
        self.data = pd.DataFrame()  
        self.original_data = self.data.copy()
        self.current_file = None
        self.populate_data_table()
        self.file_label.setText("New file created.")

    def populate_data_table(self):
        if self.data is not None:
            self.previous_data = self.data.copy()  
            self.data_table.setColumnCount(len(self.data.columns))
            self.data_table.setRowCount(len(self.data))
            self.data_table.setHorizontalHeaderLabels(self.data.columns.tolist())

            for row_idx, row_data in self.data.iterrows():
                for col_idx, value in enumerate(row_data):
                    self.data_table.setItem(row_idx, col_idx, QTableWidgetItem(str(value)))

            self.update_autocomplete()

    def apply_filter(self):
        filter_text = self.filter_input.text().lower()

        if filter_text == "":
            self.data = self.original_data.copy()
        else:
            self.data = self.original_data[self.original_data.apply(
                lambda row: filter_text in " ".join(row.astype(str).str.lower()), axis=1
            )]

        self.populate_data_table()

    def update_autocomplete(self):
        if self.original_data is not None:
            all_words = set(" ".join(self.original_data.astype(str).apply(" ".join, axis=1)).split())
            self.completer.setModel(QStringListModel(list(all_words)))

    def show_about_dialog(self):
        QMessageBox.information(self, "About", "Excel Report Viewer\nVersion 1.0")

class VoiceLisnerBot(QThread):
    text_detected = pyqtSignal(str)  
    partial_text = pyqtSignal(str)  

    def __init__(self, model_path):
        super().__init__()
        self.model_path = model_path
        self.running = True  

    def run(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError("يرجى تحميل نموذج اللغة العربية ووضعه في المسار المحدد.")
        model = Model(self.model_path)

        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=4000
        )
        stream.start_stream()

        recognizer = KaldiRecognizer(model, 16000)

        try:
            while self.running:
                data = stream.read(4000, exception_on_overflow=False)
                if recognizer.AcceptWaveform(data):  
                    result = recognizer.Result()
                    text = eval(result).get("text", "")  
                    if text.strip():
                        self.text_detected.emit(text)  
                else:
                    partial_result = recognizer.PartialResult()
                    partial_text = eval(partial_result).get("partial", "")  
                    self.partial_text.emit(partial_text)  
        except Exception as e:
            print(f"خطأ: {e}")
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

    def stop(self):
        self.running = False

class CameraView(QWidget):
    def __init__(self, camera_index, detector, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.camera_index = camera_index
        self.cap = cv2.VideoCapture(camera_index)
        
        self.image_label = QLabel(self)
        self.image_label.setScaledContents(True)
        
        self.camera_name_label = QLabel(f"Camera {self.camera_index + 1}", self)
        self.face_recognizer = FaceRecognitionSystem()
        self.layout = QVBoxLayout(self)
        self.layout.addWidget(self.camera_name_label)
        self.layout.addWidget(self.image_label)
        
        self.setLayout(self.layout)
        
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        
        self.setMinimumSize(320, 240)
        
        self.detected_count = {label: 0 for label in self.detector.target_classes}
    
    def start_camera(self):
        if not self.cap.isOpened():
            print(f"Error: Camera {self.camera_index} couldn't be opened.")
            return
        self.timer.start(30)
    
    def stop_camera(self):
        self.timer.stop()
        self.cap.release()

    def update_frame(self):
        success, frame = self.cap.read()
        if success:
            frame, label_counts = self.detector.detect_objects(frame)
            # ------------
            results = self.face_recognizer.recognize_face(frame)
            if results is not None:
                frame = self.face_recognizer.draw_results(frame, results)
            #------------------------------------
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width, channel = frame.shape
            step = channel * width
            q_img = QImage(frame.data, width, height, step, QImage.Format.Format_RGB888)
            self.image_label.setPixmap(QPixmap.fromImage(q_img))
            
            detected_count = sum(label_counts.values())
            self.detector.main_window.gui_update(self.camera_index, detected_count, label_counts)

    def closeEvent(self, event):
        self.stop_camera()
        super().closeEvent(event)

class Control_Panel(QWidget):
    def __init__(self,parent=None):
        super().__init__(parent=None)
        self.classnames = []  
        
        
        control_layout = QVBoxLayout(self)
        
        self.num_cameras_spinbox = QSpinBox(self)
        self.num_cameras_spinbox.setMinimum(1)
        self.num_cameras_spinbox.setMaximum(8)
        self.num_cameras_spinbox.setValue(1)
        
        self.target_classes_list = QListWidget(self)
        self.target_classes_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        

        self.start_button = QPushButton("Start", self)
        

        self.stop_button = QPushButton("Stop", self)
        self.alert_settings_button = QPushButton("Alert Settings", self)
   
       

        self.set_alert_button = QPushButton("Set Alert Shape", self)
       
        
        
        
        
        header_control_layout = QHBoxLayout()
        titel_control = QLabel("Select Target Classes")
        titel_control.setAlignment(Qt.AlignmentFlag.AlignLeft)
        header_control_layout.addWidget(titel_control)
        refresh_target_classes_list  =QPushButton('🔄️')
        refresh_target_classes_list.clicked.connect(lambda: self.loadData())
        header_control_layout.addWidget(refresh_target_classes_list)
        header_control_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        control_layout.addLayout(header_control_layout)
        control_layout.addWidget(self.target_classes_list)
        control_layout.addWidget(QLabel("Number of Cameras"))
        control_layout.addWidget(self.num_cameras_spinbox)
        control_layout.addWidget(self.start_button)
        control_layout.addWidget(self.stop_button)
        control_layout.addWidget(self.alert_settings_button)
        control_layout.addWidget(self.set_alert_button)
        
        
        self.setLayout(control_layout)
        self.loadData()
    def open_alert_settings(self):
        """فتح نافذة إعدادات التنبيه"""
        dialog = AlertSettingsDialog(self, self.detector.classnames)
        if dialog.exec():  # الانتظار حتى يتم إغلاق النافذة
            self.alert_labels = dialog.selected_alerts  # حفظ الأشكال المختارة
            QMessageBox.information(self, "Alert Settings", f"Alerts updated for: {', '.join(self.alert_labels)}")

    
    def open_MessagesDialog(self):
        window = Management_Dialog(self)
        window.exec()
        window.save_classname_button.clicked.connect(lambda:self.Save_Data())
    def loadData(self):
        if os.path.exists('./model/coco.name'):
            self.classnames.clear()
            self.target_classes_list.clear()
            with open('./model/coco.name', "r+",encoding='utf-8') as file:
                lines = file.readlines()
                self.classnames = [line.split('\n')[0] for line in lines]
                self.target_classes_list.addItems(self.classnames)
        return []

class AlertSettingsDialog(QDialog):
    def __init__(self, parent, classnames):
        super().__init__(parent)
        self.setWindowTitle("Alert Settings")
        self.setMinimumSize(300, 400)

        self.selected_alerts = []

        # إنشاء عناصر الواجهة
        self.layout = QVBoxLayout(self)

        self.instructions_label = QLabel("Select shapes to receive alerts for:", self)
        self.alert_shapes_list = QListWidget(self)
        self.alert_shapes_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self.alert_shapes_list.addItems(classnames)

        self.save_button = QPushButton("Save Alerts", self)
        self.save_button.clicked.connect(self.save_alerts)

        self.layout.addWidget(self.instructions_label)
        self.layout.addWidget(self.alert_shapes_list)
        self.layout.addWidget(self.save_button)

        self.setLayout(self.layout)

    def save_alerts(self):
        """حفظ الأشكال المحددة للتنبيهات"""
        self.selected_alerts = [item.text() for item in self.alert_shapes_list.selectedItems()]
        self.accept()  # إغلاق النافذة بعد الحفظ


# Class for main window and UI
class MainWindow(QMainWindow,MessagesDialog):
    def __init__(self,typeAccont):
        super().__init__()
        self.setWindowTitle("Object Detection with Multiple Cameras")
        self.type_accont = typeAccont
        self.object_ar_en = {
            "الأشخاص": "person",
            "الاشخاص": "person",
            "الدراجات": "bicycle",
            "السيارات": "car",
            "الدراجات النارية": "motorbike",
            "الطائرات": "aeroplane",
            "الحافلات": "bus",
            "القطارات": "train",
            "الشاحنات": "truck",
            "القوارب": "boat",
            "إشارات المرور": "traffic light",
            "صنابير الإطفاء": "fire hydrant",
            "لافتات التوقف": "stop sign",
            "عدادات مواقف السيارات": "parking meter",
            "المقاعد": "bench",
            "الطيور": "bird",
            "القطط": "cat",
            "الكلاب": "dog",
            "الأحصنة": "horse",
            "الأغنام": "sheep",
            "الأبقار": "cow",
            "الأفيال": "elephant",
            "الدببة": "bear",
            "الحمر الوحشية": "zebra",
            "الزرافات": "giraffe",
            "حقائب الظهر": "backpack",
            "المظلات": "umbrella",
            "حقائب اليد": "handbag",
            "ربطات العنق": "tie",
            "حقائب السفر": "suitcase",
            "الأقراص الطائرة": "frisbee",
            "الزلاجات": "skis",
            "ألواح التزلج على الثلج": "snowboard",
            "الكرات الرياضية": "sports ball",
            "الطائرات الورقية": "kite",
            "مضارب البيسبول": "baseball bat",
            "قفازات البيسبول": "baseball glove",
            "ألواح التزلج": "skateboard",
            "ألواح ركوب الأمواج": "surfboard",
            "مضارب التنس": "tennis racket",
            "الزجاجات": "bottle",
            "كؤوس النبيذ": "wine glass",
            "الأكواب": "cup",
            "الشوك": "fork",
            "السكاكين": "knife",
            "الملاعق": "spoon",
            "الأوعية": "bowl",
            "الموز": "banana",
            "التفاح": "apple",
            "السندويتشات": "sandwich",
            "البرتقال": "orange",
            "البروكلي": "broccoli",
            "الجزر": "carrot",
            "الهوت دوج": "hot dog",
            "البيتزا": "pizza",
            "الدونات": "donut",
            "الكيك": "cake",
            "الكراسي": "chair",
            "الأرائك": "sofa",
            "النباتات المزروعة": "pottedplant",
            "الأسرة": "bed",
            "طاولات الطعام": "diningtable",
            "المراحيض": "toilet",
            "التلفزيونات": "tvmonitor",
            "أجهزة اللابتوب": "laptop",
            "الفأرات": "mouse",
            "أجهزة التحكم": "remote",
            "لوحات المفاتيح": "keyboard",
            "الهواتف": "cell phone",
            "أجهزة الميكروويف": "microwave",
            "الأفران": "oven",
            "المحامص": "toaster",
            "المغاسل": "sink",
            "الثلاجات": "refrigerator",
            "الكتب": "book",
            "الساعات": "clock",
            "المزهريات": "vase",
            "المقصات": "scissors",
            "دمى الدببة": "teddy bear",
            "مجففات الشعر": "hair drier",
            "فرش الأسنان": "toothbrush"
        }
        self.detector = ObjectDetection()
        self.alert_label = []
        self.detector.main_window = self
    
        self.camera_info = {}
        self.camera_views = []
    
        self.report_data = []
        self.temp_detected = [] # مصفوفة مؤقتة لتخزين الأشكال المكتشفة
        

        # إضافة مؤقت لحفظ البيانات كل دقيقة
        self.save_timer = QTimer(self)
        # self.save_timer.timeout.connect(self.save_report)
        self.last_save_time = time.time()
        self.engine = pyttsx3.init()  # تهيئة محرك الصوت

        self.init_ui()

        
        # إعداد مؤقت لحفظ البيانات كل 30 ثانية
        self.save_timer = QTimer(self)
        self.save_timer.timeout.connect(self.save_report)
        self.save_timer.start(600000)  # 30000 ميلي ثانية = 30 ثانية
        #-----------------------------self.isd()
        
        self.recognition_thread = VoiceLisnerBot('./model/vosk-model-ar-0.22-linto-1.1.0/vosk-model-ar-0.22-linto-1.1.0')
        self.recognition_thread.text_detected.connect(self.fun_bot)
        self.recognition_thread.start()
        
    def cut_coomand(self,coomand,keyword=None,obj=False):

        if keyword:
            if keyword in coomand:
                index = coomand.index(keyword)
                
                coomand = coomand[index + len(keyword):].strip()
        else:
            print("الكلمة غير موجودة في النص.")
        list_coomand = [word.strip() for word in coomand.split("و")]
        if obj:
            list_object = []
            for i in list_coomand:
                if i in self.object_ar_en.keys():
                    list_object.append(self.object_ar_en[i])
            return list_object
            
        return list_coomand
    def fun_bot(self,text):
        print(f"==>> text: {text}")
        
        if 'حدث قائمة الرصد' in text:
            self.control.loadData()
        if 'افتح المسؤل' in text or 'افتح الاعدادت' in text: 
            self.open_window_admin()
            
        if 'برصد' in text:
            for i in self.cut_coomand(text,keyword='برصد',obj=True):
                print(f"==>> i: {type(i)}")
                item = self.control.target_classes_list.findItems(i,Qt.MatchFlag.MatchExactly)
                print(f"==>> item: {item}")
                if item :
                    print(f"==>> item[0]: {item[0]}")
                    self.control.target_classes_list.setCurrentItem(item[0])
                    
            self.up_data_class_name()
        if 'عطل رصد' in text:
            for i in self.cut_coomand(text,keyword='رصد',obj=True):
                items = self.control.target_classes_list.findItems(i, Qt.MatchFlag.MatchExactly)
                if items :
                    item = items[0]
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.up_data_class_name()
        if 'افتح التقرير' in text:
            self.display_page(1)
        if 'ابحث عن' in text:
            qoure = self.cut_coomand(text,keyword='عن')
            se = ''
            for i in qoure:
                if i != ' ':
                    se += i + ' '
            self.Excel_gui.filter_input.setText(se)
            self.Excel_gui.apply_filter()
        if 'افتح لوحه التحكم' in text:
            self.display_page(0)
        if 'ايقاف' in text:
            self.stop_cameras()
        if 'تشغيل' in text:
            self.start_cameras()
        if 'توقف عن العمل' in text:
            self.recognition_thread.stop()
            self.recognition_thread.wait()
        if 'اضف اكتشاف' in text:
            qoure = self.cut_coomand(text,keyword='اكتشاف',obj=True)
            self.Management_window.add_dectad_object(qoure)
            self.control.loadData()
        if 'ازل اكتشاف' in text:
            qoure = self.cut_coomand(text,keyword='اكتشاف',obj=True)
            self.Management_window.remove_dectad_object(qoure)
            self.control.loadData()
        if 'ازل جميع عناصر الاكتشاف' in text:
            self.Management_window.remove_all_dectad_object()
            self.control.loadData()
        if 'اضف كل عناصر الاكتشاف' in text:
            self.Management_window.add_all_dectad_object()
            self.control.loadData()
            
    def init_ui(self):
        main_widget = QWidget()
        
        parent_layout = QVBoxLayout()
        main_layout = QHBoxLayout(self)

        # Header Section
        header_layout = QHBoxLayout()
        header_botton_layout = QHBoxLayout()
        main_botton = QPushButton('الصفحه الرائيسية')
        ecsl_boutton = QPushButton('التقارير')
        admin_boutton = QPushButton('المسؤل')
        main_botton.clicked.connect(lambda:self.display_page(0))
        ecsl_boutton.clicked.connect(lambda:self.display_page(1))
        admin_boutton.clicked.connect(lambda: self.open_window_admin())
        self.header_label = QLabel("Object Detection System", self)
        self.header_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.header_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #fff;")
        header_layout.addWidget(self.header_label)
        header_botton_layout.addWidget(main_botton)
        header_botton_layout.addWidget(ecsl_boutton)
        header_botton_layout.addWidget(admin_boutton)
        header_botton_layout.setAlignment(Qt.AlignmentFlag.AlignRight)
        header_layout.addLayout(header_botton_layout)
        header_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        parent_layout.addLayout(header_layout)
        parent_layout.addLayout(main_layout)
        #self.header.setStyleSheet("background-color: #222; padding: 10px;")

        # Control Panel Section
        

        # Camera Views Section
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area_content = QWidget(self)
        self.scroll_area.setWidget(self.scroll_area_content)

        self.scroll_layout = QGridLayout(self.scroll_area_content)
        
        self.camera_list_widget = QListWidget(self)
        self.camera_list_widget.setFixedWidth(200)
        
        self.control = Control_Panel(self)
        self.control.start_button.clicked.connect(self.start_cameras)
        self.control.stop_button.clicked.connect(self.stop_cameras)
        self.control.alert_settings_button.clicked.connect(self.open_alert_settings)
        self.control.set_alert_button.clicked.connect(self.open_alert_dialog)
        self.control.target_classes_list.itemClicked.connect(lambda: self.up_data_class_name())
        self.control.num_cameras_spinbox.valueChanged.connect(lambda: self.start_cameras())
        
        self.Excel_gui = Excel_Widget(self)
        
        self.Management_window = Management_Dialog(self)
        
        self.main_display = QStackedWidget()
        self.main_display.addWidget(self.control)
        self.main_display.addWidget(self.Excel_gui)
        

        
        main_layout.addWidget(self.main_display)
        main_layout.addWidget(self.scroll_area)
        main_layout.addWidget(self.camera_list_widget)

        main_widget.setLayout(parent_layout)


        main_widget.setStyleSheet("""
            QWidget {
                background-color: #2c2f38;
                color: #fff;
            }
            QPushButton {
                background-color: #444;
                color: #fff;
                border-radius: 5px;
                padding: 8px;
            }
            QLabel {
                color: #fff;
                font-size: 16px;
            }
        """)
        self.setCentralWidget(main_widget)
    def display_page(self, index):
        print(index)
        self.main_display.setCurrentIndex(index)
    def start_cameras(self):
        self.stop_cameras()
        
        max_cameras = self.control.num_cameras_spinbox.value()
        target_classes = [item.text() for item in self.control.target_classes_list.selectedItems()]
        self.detector.target_classes = target_classes
        
        num_rows = (max_cameras + 1) // 2
        for i in range(max_cameras):
            camera_view = CameraView(i, self.detector, self)
            self.camera_views.append(camera_view)
            self.scroll_layout.addWidget(camera_view, (i // 2) + 1, i % 2)
            camera_view.start_camera()

            self.camera_list_widget.addItem(f"Camera {i + 1}")
            self.camera_info[f"Camera {i + 1}"] = {'count': 0, 'types': {}}
    def stop_cameras(self):
        for camera_view in self.camera_views:
            camera_view.stop_camera()
            self.scroll_layout.removeWidget(camera_view)
            camera_view.deleteLater()
        self.camera_views.clear()

        self.camera_list_widget.clear()
    def up_data_class_name(self):
        target_classes = [item.text() for item in self.control.target_classes_list.selectedItems()]
        self.detector.target_classes = target_classes
    def gui_update(self, camera_index, detected_count, label_counts):
        camera_name = f"Camera {camera_index + 1}"
        self.camera_info[camera_name] = {
            "count": detected_count,
            "types": label_counts
        }
        self.camera_list_widget.clear()
        for camera, info in self.camera_info.items():
            self.camera_list_widget.addItem(f"{camera}\nDetected: {info['count']}")

        self.update_graph()
    def open_window_admin(self):
        if self.type_accont == 'admin':
            
            self.Management_window.exec()
        else:
            self.Window_Warning('اضف كل عناصر الاكتشاف')
    def open_alert_settings(self):
        """فتح نافذة إعدادات التنبيه"""
        dialog = AlertSettingsDialog(self, self.detector.classnames)
        if dialog.exec():  # الانتظار حتى يتم إغلاق النافذة
            self.alert_labels = dialog.selected_alerts  # حفظ الأشكال المختارة
            QMessageBox.information(self, "Alert Settings", f"Alerts updated for: {', '.join(self.alert_labels)}")
    def open_alert_dialog(self):
        """فتح نافذة منبثقة لتحديد الشكل المطلوب للتنبيه الصوتي."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Set Alert Shape")
        dialog.setModal(True)

        layout = QVBoxLayout(dialog)

        label = QLabel("Select a shape for alerts:", dialog)
        combo_box = QComboBox(dialog)
        combo_box.addItems(self.detector.classnames)

        select_button = QPushButton("Set Alert", dialog)
        select_button.clicked.connect(lambda: self.set_alert_label(combo_box.currentText(), dialog))

        layout.addWidget(label)
        layout.addWidget(combo_box)
        layout.addWidget(select_button)

        dialog.setLayout(layout)
        dialog.exec()

   
    def set_alert_label(self, label, dialog):
        """تحديد الشكل المطلوب للتنبيه."""
        self.alert_label = label
        QMessageBox.information(self, "Alert Set", f"Alert set for shape: {label}")
        dialog.close()

    def speak_alert(self, message):
        """تشغيل التنبيه الصوتي مع نطق الرسالة."""
        self.engine.say(message)
        self.engine.runAndWait()
    def save_report(self):
        current_time = time.time()
        elapsed_time = current_time - self.last_save_time
        
        if elapsed_time >= 30:  # حفظ البيانات كل 30 ثانية
            # إعداد بيانات التقرير
            report_data = []
            for camera_name, shapes in self.temp_detected:
                shape_counts = Counter(shapes)
                for shape, count in shape_counts.items():
                    report_data.append({
                        "Time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(current_time)),
                        "Camera": camera_name,
                        "Shape": shape,
                        "Count": count
                    })

            if report_data:
                df = pd.DataFrame(report_data)

                # حفظ التقرير في ملف CSV
                file_path = "detection_report.csv"
                if not os.path.exists(file_path):
                    df.to_csv(file_path, mode='w', header=True, index=False)
                else:
                    df.to_csv(file_path, mode='a', header=False, index=False)

                print(f"Report saved at {time.ctime()}")
                self.temp_detected.clear()  # مسح المصفوفة بعد الحفظ
                self.last_save_time = current_time  # تحديث وقت الحفظ الأخير
    def gui_update(self, camera_index, detected_count, label_counts):
        camera_name = f"Camera {camera_index + 1}"

        # تحديث المعلومات الخاصة بالكاميرا
        self.camera_info[camera_name] = {
            "count": detected_count,
            "types": label_counts
        }
        
        for camera, info in self.camera_info.items():
            self.camera_list_widget.addItem(f"{camera}\nDetected: {info['count']}")

        # التحقق من الأشكال التي تحتاج إلى تنبيه
        for label, count in label_counts.items():
            if label in self.alert_label and count > 0:
                # إعداد الرسالة بتفاصيل أكثر
                message = f"Alert!\nCamera: {camera_name}\nShape: {label}\nCount: {count}"
                
                # تشغيل التنبيه الصوتي (إن وجد)
                self.speak_alert(label)
                
                # عرض الرسالة في نافذة تنبيه
                QMessageBox.warning(self, "Alert!", message)
                  


        # جمع الأشكال المكتشفة في المصفوفة المؤقتة
        detected_shapes = []
        for label, count in label_counts.items():
            if count > 0:
                detected_shapes.extend([label] * count)  # إضافة الشكل حسب التكرار

        if detected_shapes:
            # إضافة الأشكال المكتشفة مع الكاميرا إلى المصفوفة المؤقتة
            self.temp_detected.append((camera_name, detected_shapes))

        # مسح القائمة الحالية
        self.camera_list_widget.clear()

        # عرض تفاصيل كل كاميرا
        for camera, info in self.camera_info.items():
            camera_info_str = f"{camera}\nDetected: {info['count']} shapes\n"

            # إضافة تفاصيل الأشكال المكتشفة
            for label, count in info["types"].items():
                if count > 0:
                    camera_info_str += f" - {label}: {count}\n"

            # إضافة النص إلى القائمة الجانبية
            self.camera_list_widget.addItem(camera_info_str)

        # تحديث العرض الجانبي مع إضافة تفاصيل كل شكل تم اكتشافه
        self.camera_list_widget.setStyleSheet('''
            font-size: 14px;
            color: #fff;
            padding: 10px;
        ''')


    def generate_report(self):
        QMessageBox.information(self, "Generate Report", "Report generation feature has been disabled.")

    def view_reports(self):
        QMessageBox.information(self, "View Reports", "Report viewing feature has been disabled.")