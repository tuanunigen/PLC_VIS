
import os
from PyQt6.QtWidgets import  QDialog, QVBoxLayout,QMessageBox, QHBoxLayout, QComboBox,QLineEdit, QPushButton, QLabel as QtLabel
class SelectModelClassDialog(QDialog):
    def __init__(self, model_folder, model_loader, show_delete=True):
        super().__init__()
        self.setFixedSize(380, 280)
        self.setWindowTitle("Select ROI Settings")
        self.setStyleSheet("""
            QDialog {
                background-color: #2e2e2e;
                color: white;
            }
            QLabel {
                font-size: 13px;
                padding-bottom: 2px;
            }
            QComboBox, QLineEdit {
                height: 28px;
                font-size: 13px;
                padding: 2px;
            }
            QPushButton {
                height: 30px;
                min-width: 70px;
                font-size: 13px;
            }
        """)

        self.model_folder = model_folder
        self.model_loader = model_loader

        self.model_combo = QComboBox()
        self.class_combo = QComboBox()
        self.class_input = QLineEdit()
        self.class_input.setPlaceholderText("Enter expected value...")

        self.label_model = QtLabel("Model:")
        self.label_class = QtLabel("Class / Expected Value:")

        self.tolerance_input = QLineEdit()
        self.tolerance_input.setPlaceholderText("e.g. 30")
        self.label_tolerance = QtLabel("Tolerance:")

        self.type_combo = QComboBox()
        self.type_combo.addItems(["classification", "color", "ocr", "barcode", "template"])

        self.type_combo.currentTextChanged.connect(self.on_type_changed)

        self.ok_button = QPushButton("OK")
        self.cancel_button = QPushButton("Cancel")
        self.delete_button = QPushButton("Delete")
        self.delete_button.setVisible(show_delete)
        self.delete_requested = False

        self.ok_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        self.delete_button.clicked.connect(self.on_delete_clicked)
        self.class_input.textChanged.connect(self.check_template_name)


        # Layout cho nhóm nút
        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(self.cancel_button)
        button_layout.addWidget(self.delete_button)
        button_layout.addStretch()

        # Layout chính
        layout = QVBoxLayout()
        layout.setContentsMargins(20, 15, 20, 15)
        layout.setSpacing(10)

        layout.addWidget(QtLabel("Type:"))
        layout.addWidget(self.type_combo)
        layout.addWidget(self.label_model)
        layout.addWidget(self.model_combo)
        layout.addWidget(self.label_class)
        layout.addWidget(self.class_combo)
        layout.addWidget(self.class_input)
        layout.addWidget(self.label_tolerance)
        layout.addWidget(self.tolerance_input)
        layout.addSpacing(5)
        layout.addLayout(button_layout)

        self.setLayout(layout)

        self.original_template_name = None


        # Load model danh sách
        self.model_files = [f for f in os.listdir(model_folder) if f.endswith(".pt")]
        self.model_combo.addItems(self.model_files)
        self.model_combo.currentIndexChanged.connect(self.update_class_list)
        if self.model_files:
            self.update_class_list()

        # Mặc định: classification
        self.class_input.setVisible(False)
        self.label_tolerance.setVisible(False)
        self.tolerance_input.setVisible(False)
        self.on_type_changed("classification")

    def set_original_template_name(self, name: str):
        self.original_template_name = name

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setFixedSize(self.size())

    def update_class_list(self):
        model_path = os.path.join(self.model_folder, self.model_combo.currentText())
        try:
            model = self.model_loader(model_path)
            class_list = list(model.names.values())
            self.class_combo.clear()
            self.class_combo.addItems(class_list)
        except Exception as e:
            print(f"[ERROR] Cannot load model at {model_path}: {e}")
            self.class_combo.clear()
            self.class_combo.addItem("Error loading model")

    def get_selection(self):
        model_name = self.model_combo.currentText()
        roi_type = self.type_combo.currentText()

        if roi_type == "classification":
            class_name = self.class_combo.currentText()
        else:
            class_name = self.class_input.text().strip()

        # Xử lý tolerance nếu là color
        tolerance = None
        if roi_type == "color":
            try:
                tolerance = int(self.tolerance_input.text().strip())
            except:
                tolerance = 30  # fallback nếu không nhập

        return os.path.join(self.model_folder, model_name), class_name, roi_type, tolerance

    def on_delete_clicked(self):
        self.delete_requested = True
        self.done(2)

    def on_type_changed(self, value):
        is_classification = value == "classification"
        is_color = value == "color"

        self.model_combo.setVisible(is_classification)
        self.label_model.setVisible(is_classification)

        self.class_combo.setVisible(is_classification)
        self.class_combo.setEnabled(is_classification)

        self.class_input.setVisible(not is_classification)
        self.class_input.setEnabled(not is_classification)

        self.label_tolerance.setVisible(is_color)
        self.tolerance_input.setVisible(is_color)
        self.tolerance_input.setEnabled(is_color)

        # Cập nhật label
        if value == "classification":
            self.label_class.setText("Class:")
        elif value == "color":
            self.label_class.setText("Expected BGR (e.g. 120,80,60):")
        elif value == "ocr":
            self.label_class.setText("Expected Text:")
        elif value == "barcode":
            self.label_class.setText("Expected Barcode:")
        elif value == "template":
            self.label_class.setText("Template Name:")
            self.check_template_name()


    def check_template_name(self):
        if self.type_combo.currentText() != "template":
            return

        name = self.class_input.text().strip()
        if not name:
            self.ok_button.setEnabled(False)
            return

        template_path = os.path.join("templates", f"{name}.png")
        
        if os.path.exists(template_path) and name != self.original_template_name:
            self.ok_button.setEnabled(False)
            self.class_input.setStyleSheet("background-color: #440000; color: white;")
        else:
            self.ok_button.setEnabled(True)
            self.class_input.setStyleSheet("")
