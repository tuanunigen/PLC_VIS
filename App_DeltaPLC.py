# App.py
import sys, os
import numpy as np
import cv2
import time
import json
import DmvSDK
from PyQt6 import QtCore,QtWidgets
from PyQt6.QtWidgets import QApplication, QMainWindow,QLabel,QFileDialog
from PyQt6.QtGui import QPixmap, QImage,QColor, QPalette,QStandardItemModel, QStandardItem
from PyQt6.QtCore import Qt, QTimer,QRect
from ultralytics import YOLO
from MainUI import Ui_MainWindow
from RoiLabel import RoiLabel
from plc_controller import PLCController
from plc_ui_handler import PLCUIHandler

def qpixmap_to_cvimg(pixmap: QPixmap):
    image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
    width = image.width()
    height = image.height()
    bytes_per_line = image.bytesPerLine()

    ptr = image.bits()
    ptr.setsize(height * bytes_per_line)
    arr = np.array(ptr, dtype=np.uint8).reshape((height, bytes_per_line))

    arr = arr[:, :width * 3].reshape((height, width, 3))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def set_label_format(label: QLabel, text: str, back_color: QColor, fore_color: QColor):
    label.setText(text)
    
    palette = label.palette()
    palette.setColor(QPalette.ColorRole.Window, back_color)
    palette.setColor(QPalette.ColorRole.WindowText, fore_color)
    label.setAutoFillBackground(True)
    label.setPalette(palette)
    
    label.update()

class MainApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.group_model = QStandardItemModel()

        self.plc = PLCController(ip='192.168.3.10', port=502)

        if not self.plc.is_connected():
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Lỗi", "Không kết nối được PLC")
            sys.exit(1)
        
        # Giao diện và PLC đã sẵn sàng, giao cho handler xử lý
        self.handler = PLCUIHandler(self.ui, self.plc)

        
        self.reparent_layout()

        self.camera = None
        self.timer = None
        self.live_on = False
        self.TestReRult=""

        self.group_data = None
        self.current_group_index = 0

        self.model = ""
        class_names = []

        self.roi_label = RoiLabel(self, class_names)
        self.roi_label.model = self.model
        self.roi_label.qpixmap_to_cvimg = qpixmap_to_cvimg
        self.roi_label.set_model_loader(lambda path: YOLO(path))  # ✅ Bổ sung để tránh lỗi
        
        self.ui.horizontalLayout.replaceWidget(self.ui.lblImage, self.roi_label)
        self.ui.lblImage.deleteLater()
        self.ui.lblImage = self.roi_label
        self.roi_label.setAlignment(Qt.AlignmentFlag.AlignCenter)  # ✅ căn giữa nội dung của QLabel

        self.ui.lblImage.setSizePolicy(
            self.ui.lblImage.sizePolicy().horizontalPolicy(),
            self.ui.lblImage.sizePolicy().verticalPolicy()
        )

        self.roi_label.roi_mouse_moving.connect(self.update_mouse_position)
        self.ui.pushButton_2.clicked.connect(self.crop_rois)
        self.roi_label.roi_created.connect(self.add_roi_to_text)
        self.ui.actionDebug_Mode.triggered.connect(self.set_debug_mode)
        self.ui.actionProduction_Mode.triggered.connect(self.set_production_mode)
        self.ui.actionSave.triggered.connect(self.save_test_program)
        self.ui.actionOpen.triggered.connect(self.open_test_program)
        self.ui.actionOpen_Camera.triggered.connect(self.toggle_camera)
        self.ui.actionClose_Camera.triggered.connect(self.toggle_camera)
        self.ui.txtSerial.installEventFilter(self)


        set_label_format(self.ui.label, "No Program", QColor("gray"), QColor("black"))
        self.original_pixmap = None

        self.toggle_camera()

    def toggle_camera(self):
        if not self.live_on:
            try:
                self.system = DmvSDK.DcSystemCreate()
                self.device = DmvSDK.DcSystemGetDevice(self.system, None)
                if not self.device:
                    self.ui.plainTextEdit.appendPlainText("❌ Không tìm thấy camera DMV.")
                    return

                DmvSDK.DcDeviceOpen(self.device, DmvSDK.DC_DEVICE_ACCESS_TYPE_CONTROL)
                self.nodelist = DmvSDK.DcDeviceGetRemoteNodeList(self.device)

                DmvSDK.DcNodeListSetValue(self.nodelist, "AcquisitionMode", "Continuous")
                DmvSDK.DcNodeListSetSelectedValue(self.nodelist, "TriggerSelector", "", "TriggerMode", "Off")

                self.data_stream = DmvSDK.DcDeviceGetDataStream(self.device, 0)

                self.buffers = []
                for _ in range(8):
                    buf = DmvSDK.DcDataStreamAllocAndAnnounceBuffer(self.data_stream)
                    DmvSDK.DcDataStreamQueueBuffer(self.data_stream, buf)
                    self.buffers.append(buf)

                DmvSDK.DcDataStreamStartAcquisition(self.data_stream)

                self.timer = QTimer(self)
                self.timer.timeout.connect(self.update_frame)
                self.timer.start(30)

                self.ui.actionOpen_Camera.setEnabled(False)
                self.ui.actionClose_Camera.setEnabled(True)
                self.live_on = True
                self.ui.plainTextEdit.appendPlainText("✅ Camera DMV đã bắt đầu.")
            except Exception as e:
                self.ui.plainTextEdit.appendPlainText(f"❌ Không thể khởi động camera: {e}")
        else:
            if self.timer:
                self.timer.stop()
                self.timer = None

            try:
                DmvSDK.DcDataStreamStopAcquisition(self.data_stream, True)
                DmvSDK.DcDeviceClose(self.device)
                DmvSDK.DcSystemDestroy(self.system)
            except Exception as e:
                self.ui.plainTextEdit.appendPlainText(f"⚠️ Lỗi dừng camera: {e}")

            self.device = None
            self.ui.actionOpen_Camera.setEnabled(True)
            self.ui.actionClose_Camera.setEnabled(False)
            self.live_on = False


    def update_frame(self):
        try:
            buffer = DmvSDK.DcDataStreamGetFilledBuffer(self.data_stream, 300)
            if not DmvSDK.DcBufferIsComplete(buffer):
                DmvSDK.DcDataStreamQueueBuffer(self.data_stream, buffer)
                return

            image = DmvSDK.DcBufferGetImage(buffer)
            width = DmvSDK.DcImageGetWidth(image)
            height = DmvSDK.DcImageGetHeight(image)
            pixel_format = DmvSDK.DcImageGetPixelFormat(image)

            if pixel_format == DmvSDK.Mono8:
                image_array = DmvSDK.DcImageGetData(image)
                img_np = np.array(image_array).reshape(height, width)
                qimg = QImage(img_np.data, width, height, width, QImage.Format.Format_Grayscale8)
            else:
                image2 = DmvSDK.DcImageCreate()
                DmvSDK.DcImageConvertFormat(image, image2, DmvSDK.BGR8)
                bgr_data = DmvSDK.DcImageGetData(image2)
                img_np = np.array(bgr_data).reshape(height, width, 3)
                qimg = QImage(img_np.data, width, height, 3 * width, QImage.Format.Format_BGR888)
                DmvSDK.DcImageDestroy(image2)

            pixmap = QPixmap.fromImage(qimg)
            self.original_pixmap = pixmap
            self.display_scaled_pixmap()

            # 🔁 Trả buffer về lại hàng đợi
            DmvSDK.DcDataStreamQueueBuffer(self.data_stream, buffer)

        except Exception as e:
            self.ui.plainTextEdit.appendPlainText(f"⚠️ Lỗi bắt ảnh: {e}")
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_F12:
            self.ui.plainTextEdit.appendPlainText("🛠️ Debug kiểm tra group hiện tại (F12)")            
            self.crop_rois()
            QTimer.singleShot(5000, lambda: set_label_format(self.ui.lblJudge, "Waiting", QColor("gray"), QColor("black")))

        if event.key() == Qt.Key.Key_F11:  # F11
            self.ui.plainTextEdit.appendPlainText("🖼️ Bắt đầu chạy lưới chụp & ghép ảnh...")

            # Hàm chụp ảnh từ frame hiện tại (pixmap -> np.ndarray BGR)
            def capture_frame_np():
                if self.original_pixmap is None:
                    return None
                return qpixmap_to_cvimg(self.original_pixmap)

            # Gọi test_moveLoop với capture_func
            ok, big_img = self.handler.test_moveLoop(
                cols=9, rows=4,
                x_step=5000, y_step=5000,
                x_speed=60000, y_speed=60000,
                start_x=3644, start_y=136284,
                snake=True, word_swap=True,
                capture_func=capture_frame_np,
                settle_ms=120,
                show_in_label=self.ui.lblMap,
                out_path="stitched_map.jpg"
            )

            if ok:
                self.ui.plainTextEdit.appendPlainText("✅ Hoàn tất chụp & ghép ảnh.")
            else:
                self.ui.plainTextEdit.appendPlainText("❌ Lỗi trong quá trình ghép ảnh.")            

    def set_debug_mode(self):
        self.roi_label.display_mode = "debug"
        self.ui.plainTextEdit.appendPlainText("🛠️ Switched to Debug Mode")
        self.roi_label.update()

    def set_production_mode(self):
        self.roi_label.display_mode = "production"
        self.ui.plainTextEdit.appendPlainText("🏭 Switched to Production Mode")
        self.roi_label.update()


    def reparent_layout(self):
        layout = self.ui.horizontalLayout
        self.ui.horizontalLayoutWidget.setParent(None)
        self.ui.centralwidget.setLayout(layout)

    def crop_rois(self):
        self.TestReRult = "PASS"
        self.ui.plainTextEdit.clear()
        if not self.original_pixmap:
            self.ui.plainTextEdit.appendPlainText("❌ No image loaded to crop.")
            return
        try:
            results = self.roi_label.crop_all_rois_and_check()
            for fname, expected, status, predicted in results:
                self.ui.plainTextEdit.appendPlainText(
                    f"{fname}: {expected} → {predicted} → {status}"
                )
                if(status=="FAIL"): self.TestReRult = "FAIL"
            if self.TestReRult == "PASS":
                set_label_format(self.ui.lblJudge,"PASS",QColor("green"), QColor("white"))
            else:
                set_label_format(self.ui.lblJudge,"FAIL",QColor("red"), QColor("black"))
            
           

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            self.ui.plainTextEdit.appendPlainText(f"❌ Error during crop/check: {e}\n{tb}")
            
    def eventFilter(self, obj, event):
        if obj == self.ui.txtSerial and event.type() == QtCore.QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                serial = self.ui.txtSerial.toPlainText().strip()
                if serial:
                    self.ui.plainTextEdit.appendPlainText(f"🔍 Checking Serial: {serial}")

                    # ✅ Capture và lưu ảnh
                    if self.original_pixmap:
                        os.makedirs("TestImg", exist_ok=True)
                        image_path = os.path.join("TestImg", f"{serial}.jpg")
                        self.original_pixmap.save(image_path)
                        self.ui.plainTextEdit.appendPlainText(f"📸 Đã lưu ảnh tại: {image_path}")
                    else:
                        self.ui.plainTextEdit.appendPlainText("⚠️ Không có ảnh để lưu.")

                    # ✅ Thực hiện kiểm tra
                    self.crop_rois()

                    # ✅ Xoá textbox
                    self.ui.txtSerial.clear()

                else:
                    self.ui.plainTextEdit.appendPlainText("⚠️ Vui lòng nhập Serial Number trước.")
                return True
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        self.display_scaled_pixmap()
        super().resizeEvent(event)

    def display_scaled_pixmap(self):
        if self.original_pixmap:
            display_pixmap = self.original_pixmap.scaled(
                self.ui.lblImage.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.ui.lblImage.setPixmap(display_pixmap)
            self.roi_label.original_pixmap = self.original_pixmap
            self.roi_label.display_pixmap = display_pixmap

    def add_roi_to_text(self, class_name, x, y, w, h):
        self.ui.plainTextEdit.appendPlainText(f"{class_name}: x={x}, y={y}, w={w}, h={h}")

    def update_mouse_position(self, x, y):
        self.ui.labelX.setText(f"X: {x}")
        self.ui.labelY.setText(f"Y: {y}")


    def closeEvent(self, event):
        if self.timer:
            self.timer.stop()
            self.timer = None

        # Nếu là camera Basler (Pylon)
        if self.camera:
            try:
                if hasattr(self.camera, "IsGrabbing") and self.camera.IsGrabbing():
                    self.camera.StopGrabbing()
                if hasattr(self.camera, "Close"):
                    self.camera.Close()
            except Exception as e:
                self.ui.plainTextEdit.appendPlainText(f"⚠️ Error closing camera: {e}")
            try:
                # Nếu là camera OpenCV (USB)
                if isinstance(self.camera, cv2.VideoCapture):
                    self.camera.release()
            except Exception as e:
                pass
            
        # Thêm xử lý cho camera Delta
        if hasattr(self, "timer") and self.timer:
            self.timer.stop()
            self.timer = None
        try:
            if hasattr(self, "data_stream"):
                DmvSDK.DcDataStreamStopAcquisition(self.data_stream, True)
            if hasattr(self, "device"):
                DmvSDK.DcDeviceClose(self.device)
            if hasattr(self, "system"):
                DmvSDK.DcSystemDestroy(self.system)
        except Exception as e:
            self.ui.plainTextEdit.appendPlainText(f"⚠️ Lỗi khi dừng camera: {e}")

        self.camera = None
        self.plc.servo_off(1)
        self.plc.servo_off(14)
        self.plc.close()
        event.accept()

    def save_test_program(self):
        if not self.roi_label.roi_rects or not self.roi_label.original_pixmap:
            self.ui.plainTextEdit.appendPlainText("⚠️ Không có ROI hoặc ảnh để lưu.")
            return

        save_path, _ = QFileDialog.getSaveFileName(self, "Lưu chương trình kiểm tra", "", "JSON Files (*.json)")
        if not save_path:
            return

        fileName = os.path.basename(save_path)
        set_label_format(self.ui.label, fileName, QColor("green"), QColor("white"))

        img_width = self.roi_label.original_pixmap.width()
        img_height = self.roi_label.original_pixmap.height()

        data = {
            "image_width": img_width,
            "image_height": img_height,
            "rois": []
        }

        for model_path, class_name, roi_type, rect, tolerance in self.roi_label.roi_rects:
            roi_data = {
                "model": model_path.replace("/", "\\"),
                "class": class_name,
                "type": roi_type,
                "x_pct": rect.x() / img_width,
                "y_pct": rect.y() / img_height,
                "w_pct": rect.width() / img_width,
                "h_pct": rect.height() / img_height
            }

            if roi_type == "color":
                roi_data["tolerance"] = tolerance

            data["rois"].append(roi_data)

        try:
            with open(save_path, "w") as f:
                json.dump(data, f, indent=4)
            self.ui.plainTextEdit.appendPlainText(f"✅ Đã lưu chương trình vào: {save_path}")
        except Exception as e:
            self.ui.plainTextEdit.appendPlainText(f"❌ Lỗi khi lưu file: {e}")


    def open_test_program(self):
        open_path, _ = QFileDialog.getOpenFileName(self, "Mở chương trình kiểm tra", "", "JSON Files (*.json)")
        if not open_path:
            return

        fileName = os.path.basename(open_path)
        set_label_format(self.ui.label, fileName, QColor("green"), QColor("white"))

        try:
            with open(open_path, "r") as f:
                data = json.load(f)

            self.roi_label.roi_rects.clear()
            img_width = data.get("image_width", 1280)
            img_height = data.get("image_height", 1024)

            for roi in data.get("rois", []):
                rx = int(roi["x_pct"] * img_width)
                ry = int(roi["y_pct"] * img_height)
                rw = int(roi["w_pct"] * img_width)
                rh = int(roi["h_pct"] * img_height)
                rect = QRect(rx, ry, rw, rh)
                tolerance = roi.get("tolerance", 30 if roi["type"] == "color" else None)
                self.roi_label.roi_rects.append((roi["model"], roi["class"], roi["type"], rect, tolerance))

            self.roi_label.update()
            self.ui.plainTextEdit.appendPlainText(f"✅ Đã load {len(data['rois'])} ROI từ chương trình.")
        except Exception as e:
            self.ui.plainTextEdit.appendPlainText(f"❌ Lỗi khi mở file: {e}")
    
     
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainApp()
    window.show()
    sys.exit(app.exec())
