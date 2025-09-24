# App.py
import sys, os
import numpy as np
import cv2
import time
import json
import DmvSDK
from PyQt6.QtWidgets import QApplication, QMainWindow,QLabel,QFileDialog,QMessageBox
from PyQt6.QtGui import QPixmap, QImage,QColor, QPalette,QStandardItemModel, QStandardItem
from PyQt6.QtCore import Qt, QTimer,QRect
from ultralytics import YOLO
from MainUI import Ui_MainWindow
from robotic_control import XYZController
from RoiLabel import RoiLabel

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
        self.ui.lvGroup.setModel(self.group_model)

        self.xyz_widget = XYZController()
        self.ui.RobotLayout.addWidget(self.xyz_widget)
        self.xyz_widget.connect_serial()

        self.map_stage = 0  # 0: chưa bắt đầu, 1: chọn gốc, 2: chọn góc đối diện
        self.ui.instruction_label.setText("")
        self.ui.instruction_label.hide()
        self.ui.btnMoveMap.hide()
        self.ui.btnMoveMap.clicked.connect(self.on_next_map_step)
                

        self.reparent_layout()

        self.camera = None
        self.timer = None
        self.live_on = False
        self.TestReRult=""

        self.map_origin = None
        self.map_corner = None


        self.group_data = None
        self.current_group_index = 0

        # self.model = YOLO("best_forpure.pt")
        self.model = YOLO("best.pt")
        class_names = list(self.model.names.values())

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
        self.ui.pushButton_2.clicked.connect(self.check_all_groups)
        self.roi_label.roi_created.connect(self.add_roi_to_text)
        self.ui.actionDebug_Mode.triggered.connect(self.set_debug_mode)
        self.ui.actionProduction_Mode.triggered.connect(self.set_production_mode)
        # self.ui.actionSave.triggered.connect(self.save_test_program)
        self.ui.actionSave.triggered.connect(self.save_all_groups_to_file)
        self.ui.actionOpen.triggered.connect(self.open_test_program)
        self.ui.actionOpen_Camera.triggered.connect(self.toggle_camera)
        self.ui.actionClose_Camera.triggered.connect(self.toggle_camera)
        self.ui.btnAddgroup.clicked.connect(self.add_current_position_to_group_list)
        self.ui.btnSaveGoup.clicked.connect(self.save_group)
        self.ui.lvGroup.clicked.connect(self.on_group_selected)
        self.ui.actionMake_Map.triggered.connect(self.create_map)



        set_label_format(self.ui.label, "No Program", QColor("gray"), QColor("black"))
        self.original_pixmap = None

        self.toggle_camera()
        self.xyz_widget.send_command("HOME_ALL")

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
        if event.key() == Qt.Key.Key_Launch5:
            self.ui.plainTextEdit.appendPlainText("🛠️ Debug kiểm tra group hiện tại (F12)")
            self.crop_rois()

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
    def add_current_position_to_group_list(self):
        # Xoá tất cả ROI đang có
        self.roi_label.roi_rects.clear()
        self.roi_label.update()

        x = self.xyz_widget.X
        y = self.xyz_widget.Y
        z = self.xyz_widget.Z
        item_text = f"Group {self.group_model.rowCount()+1}: X={x:.1f}, Y={y:.1f}, Z={z:.1f}"
        item = QStandardItem(item_text)
        item.setEditable(False)
        self.group_model.appendRow(item)
        self.ui.plainTextEdit.appendPlainText(f"✅ Thêm group: {item_text}")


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
        event.accept()
    def save_test_program(self):
        if not self.roi_label.roi_rects or not self.roi_label.original_pixmap:
            self.ui.plainTextEdit.appendPlainText("⚠️ No ROI or image to save.")
            return

        save_path, _ = QFileDialog.getSaveFileName(self, "Save Test Program", "", "JSON Files (*.json)")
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
                "model": model_path,
                "class": class_name,
                "type": roi_type,
                "x_pct": rect.x() / img_width,
                "y_pct": rect.y() / img_height,
                "w_pct": rect.width() / img_width,
                "h_pct": rect.height() / img_height
            }

            if roi_type == "color":
                roi_data["tolerance"] = tolerance  # chỉ thêm tolerance nếu là kiểm tra màu

            data["rois"].append(roi_data)

        try:
            with open(save_path, "w") as f:
                json.dump(data, f, indent=4)
            self.ui.plainTextEdit.appendPlainText(f"✅ Test program saved to: {save_path}")
        except Exception as e:
            self.ui.plainTextEdit.appendPlainText(f"❌ Failed to save: {e}")

    def save_all_groups_to_file(self):
        if not self.group_data or "groups" not in self.group_data or not self.group_data["groups"]:
            self.ui.plainTextEdit.appendPlainText("⚠️ Không có group nào để lưu.")
            return

        save_path, _ = QFileDialog.getSaveFileName(self, "Lưu chương trình kiểm tra", "", "JSON Files (*.json)")
        if not save_path:
            return

        try:
            with open(save_path, "w") as f:
                json.dump(self.group_data, f, indent=4)
            self.ui.plainTextEdit.appendPlainText(f"✅ Đã lưu chương trình gồm {len(self.group_data['groups'])} group vào: {save_path}")
        except Exception as e:
            self.ui.plainTextEdit.appendPlainText(f"❌ Lỗi khi lưu file: {e}")

    
    def save_group(self):
        if not self.roi_label.original_pixmap or not self.roi_label.roi_rects:
            self.ui.plainTextEdit.appendPlainText("⚠️ Không có ảnh hoặc ROI để lưu group.")
            return

        img_width = self.roi_label.original_pixmap.width()
        img_height = self.roi_label.original_pixmap.height()

        # Lấy danh sách ROI hiện tại
        rois = []
        for model_path, class_name, roi_type, rect, tolerance in self.roi_label.roi_rects:
            roi_data = {
                "model": model_path,
                "class": class_name,
                "type": roi_type,
                "x_pct": round(rect.x() / img_width, 3),
                "y_pct": round(rect.y() / img_height, 3),
                "w_pct": round(rect.width() / img_width, 3),
                "h_pct": round(rect.height() / img_height, 3),
            }
            if roi_type == "color":
                roi_data["tolerance"] = tolerance
            rois.append(roi_data)

        # Nếu chưa có group_data, khởi tạo
        if not self.group_data:
            self.group_data = {
                "image_width": img_width,
                "image_height": img_height,
                "groups": []
            }

        # ⚠️ Nếu đang chọn 1 group ⇒ cập nhật
        if hasattr(self, "selected_group_index") and self.selected_group_index is not None:
            if 0 <= self.selected_group_index < len(self.group_data["groups"]):
                self.group_data["groups"][self.selected_group_index]["rois"] = rois
                self.ui.plainTextEdit.appendPlainText(f"🔄 Đã cập nhật {len(rois)} ROI cho Group {self.selected_group_index + 1}")
                return

        # ✅ Nếu không chọn group nào ⇒ thêm mới
        x = self.xyz_widget.X
        y = self.xyz_widget.Y
        z = self.xyz_widget.Z
        cords = [x, y, z]
        new_group = {
            "cords": cords,
            "rois": rois
        }
        self.group_data["groups"].append(new_group)
        self.ui.plainTextEdit.appendPlainText(f"✅ Đã thêm Group mới tại X={x:.1f}, Y={y:.1f}, Z={z:.1f} với {len(rois)} ROI.")

    def open_test_program(self):
        open_path, _ = QFileDialog.getOpenFileName(self, "Open Test Program", "", "JSON Files (*.json)")
        if not open_path:
            return

        fileName = os.path.basename(open_path)
        set_label_format(self.ui.label, fileName, QColor("green"), QColor("white"))

        try:
            with open(open_path, "r") as f:
                data = json.load(f)

            # ❌ Không hỗ trợ định dạng cũ
            if "groups" not in data:
                self.ui.plainTextEdit.appendPlainText("❌ File không hợp lệ: thiếu trường 'groups'.")
                return

            # ✅ Xóa trước khi load mới
            self.group_data = data
            self.selected_group_index = None
            self.group_model.clear()
            self.roi_label.roi_rects.clear()
            self.roi_label.update()

            # ✅ Cập nhật danh sách group
            for i, group in enumerate(data["groups"]):
                x, y, z = group["cords"]
                num_rois = len(group.get("rois", []))
                item_text = f"Group {i+1}: X={x:.1f}, Y={y:.1f}, Z={z:.1f} | {num_rois} ROI"
                item = QStandardItem(item_text)
                item.setEditable(False)
                self.group_model.appendRow(item)

            self.ui.plainTextEdit.appendPlainText(f"✅ Loaded {len(data['groups'])} groups from program.")

        except Exception as e:
            self.ui.plainTextEdit.appendPlainText(f"❌ Lỗi khi mở file: {e}")

    
    def on_group_selected(self, index):
        print("selct group",index)
        if not self.group_data or "groups" not in self.group_data:
            self.ui.plainTextEdit.appendPlainText("⚠️ Không có dữ liệu group.")
            return

        group_index = index.row()
        if group_index >= len(self.group_data["groups"]):
            self.ui.plainTextEdit.appendPlainText(f"⚠️ Group index {group_index} vượt quá giới hạn.")
            return

        group = self.group_data["groups"][group_index]
        x, y, z = group["cords"]

        # Gửi G-code để di chuyển
        gcode = f"G1 X{x:.2f} Y{y:.2f} Z{z:.2f}"
        self.xyz_widget.dataRead = ""
        self.xyz_widget.tb_gcode.setText(gcode)
        self.xyz_widget.send_gcode()

        # Chờ phản hồi GCODE_OK tối đa 10 giây
        timeout = 10
        start_time = time.time()
        while self.xyz_widget.dataRead != "GCODE_OK":
            QApplication.processEvents()
            if time.time() - start_time > timeout:
                self.ui.plainTextEdit.appendPlainText("❌ Robot không phản hồi GCODE_OK.")
                return

        self.ui.plainTextEdit.appendPlainText(f"✅ Di chuyển đến Group {group_index+1}: X={x}, Y={y}, Z={z}")

        # Load ROI tương ứng
        self.roi_label.roi_rects.clear()
        img_width = self.group_data["image_width"]
        img_height = self.group_data["image_height"]

        for roi in group["rois"]:
            rx = int(roi["x_pct"] * img_width)
            ry = int(roi["y_pct"] * img_height)
            rw = int(roi["w_pct"] * img_width)
            rh = int(roi["h_pct"] * img_height)
            rect = QRect(rx, ry, rw, rh)
            tolerance = roi.get("tolerance", 30 if roi["type"] == "color" else None)
            self.roi_label.roi_rects.append((roi["model"], roi["class"], roi["type"], rect, tolerance))

        self.roi_label.update()
        self.ui.plainTextEdit.appendPlainText(f"✅ Đã load {len(group['rois'])} ROI cho Group {group_index+1}")

    
    def check_all_groups(self):
        if not self.group_data:
            self.ui.plainTextEdit.appendPlainText("❌ No group data loaded.")
            return
        self.run_all_groups_check(self.group_data)
    


    def run_all_groups_check(self, data):
        self.ui.pushButton_2.setEnabled(False)
        img_width = data["image_width"]
        img_height = data["image_height"]

        for i, group in enumerate(data["groups"]):
            target_x, target_y, target_z = group["cords"]

            gcode = f"G1 X{target_x:.2f} Y{target_y:.2f} Z{target_z:.2f}"
            self.xyz_widget.dataRead = ""  # Reset trước khi gửi
            self.xyz_widget.tb_gcode.setText(gcode)
            self.xyz_widget.send_gcode()

            # ⏳ Chờ tối đa 10 giây để nhận GCODE_OK
            timeout = 10  # giây
            start_time = time.time()
            while self.xyz_widget.dataRead != "GCODE_OK":
                QApplication.processEvents()  # để không bị treo UI
                if time.time() - start_time > timeout:
                    self.ui.plainTextEdit.appendPlainText(f"❌ Robot không phản hồi GCODE_OK trong {timeout} giây.")
                    return

            self.ui.plainTextEdit.appendPlainText(f"🚀 Đã di chuyển đến Group {i+1}: {gcode}")
            # 👇 Load ROI tương ứng
            self.roi_label.roi_rects.clear()
            for roi in group["rois"]:
                x = int(roi["x_pct"] * img_width)
                y = int(roi["y_pct"] * img_height)
                w = int(roi["w_pct"] * img_width)
                h = int(roi["h_pct"] * img_height)
                tolerance = roi.get("tolerance", 30 if roi["type"] == "color" else None)
                rect = QRect(x, y, w, h)
                self.roi_label.roi_rects.append((roi["model"], roi["class"], roi["type"], rect, tolerance))

            self.roi_label.update()
            self.ui.plainTextEdit.appendPlainText(f"🔍 Bắt đầu kiểm tra Group {i+1}...")
            self.crop_rois()

        # 🔚 Sau khi hoàn tất, về gốc
        self.xyz_widget.send_command("HOME_ALL")
        self.ui.pushButton_2.setEnabled(True)
    
    def create_map(self):
        # 👉 Bật crosshair
        self.roi_label.display_mode = "crosshair"
        self.roi_label.update()

        # 🧭 Bước 1: Hướng dẫn đặt gốc
        QMessageBox.information(self, "Bước 1", "Di chuyển robot sao cho cross hair trùng với GỐC sản phẩm, sau đó nhấn OK.")
        self.map_origin = (self.xyz_widget.X, self.xyz_widget.Y)

        # 🧭 Bước 2: Hướng dẫn đặt góc đối diện
        QMessageBox.information(self, "Bước 2", "Di chuyển robot sao cho cross hair trùng với GÓC ĐỐI DIỆN của sản phẩm, sau đó nhấn OK.")
        self.map_corner = (self.xyz_widget.X, self.xyz_widget.Y)

        # 👉 Trở về gốc
        self.xyz_widget.send_command("HOME_ALL")

        # 📸 Bắt đầu chụp và ghép ảnh
        self.capture_and_stitch_images()

    def capture_and_stitch_images(self):
        if not self.map_origin or not self.map_corner:
            self.ui.plainTextEdit.appendPlainText("❌ Thiếu thông tin map.")
            return

        x0, y0 = self.map_origin
        x1, y1 = self.map_corner

        step = 10  # khoảng cách mỗi ảnh
        xs = np.arange(min(x0, x1), max(x0, x1)+1, step)
        ys = np.arange(min(y0, y1), max(y0, y1)+1, step)

        image_grid = []

        for j, y in enumerate(ys):
            row_imgs = []
            for i, x in enumerate(xs):
                gcode = f"G1 X{x:.2f} Y{y:.2f} Z{self.xyz_widget.Z:.2f}"
                self.xyz_widget.dataRead = ""
                self.xyz_widget.tb_gcode.setText(gcode)
                self.xyz_widget.send_gcode()

                # ⏳ Chờ GCODE_OK
                timeout = 10
                start_time = time.time()
                while self.xyz_widget.dataRead != "GCODE_OK":
                    QApplication.processEvents()
                    if time.time() - start_time > timeout:
                        self.ui.plainTextEdit.appendPlainText(f"❌ Robot không phản hồi GCODE_OK tại ({x}, {y})")
                        return

                # 📸 Lấy ảnh
                if self.camera and self.camera.IsGrabbing():
                    grab_result = self.camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
                    if grab_result.GrabSucceeded():
                        img = grab_result.Array
                        img_bgr = cv2.cvtColor(img, cv2.COLOR_BayerGB2RGB)
                        row_imgs.append(img_bgr)
                        grab_result.Release()

            if row_imgs:
                image_grid.append(row_imgs)

        # 🧵 Ghép ảnh
        full_image = self.stitch_images(image_grid)
        if full_image is not None:
            height, width, _ = full_image.shape
            qimg = QImage(full_image.data, width, height, 3 * width, QImage.Format.Format_BGR888)
            pixmap = QPixmap.fromImage(qimg)
            self.ui.lblMap.setPixmap(pixmap.scaled(self.ui.lblMap.size(), Qt.AspectRatioMode.KeepAspectRatio))
            self.ui.plainTextEdit.appendPlainText("✅ Tạo bản đồ hoàn tất.")
    def stitch_images(self, image_grid):
        try:
            stitched_rows = [cv2.hconcat(row) for row in image_grid]
            full_image = cv2.vconcat(stitched_rows)
            return full_image
        except Exception as e:
            self.ui.plainTextEdit.appendPlainText(f"❌ Lỗi ghép ảnh: {e}")
            return None
    
    def create_map(self):
        self.map_stage = 1
        self.roi_label.display_mode = "crosshair"
        self.roi_label.update()

        self.ui.instruction_label.setText("🧭 Bước 1: Di chuyển robot sao cho crosshair trùng GỐC sản phẩm.")
        self.ui.instruction_label.show()
        self.ui.btnMoveMap.setText("Lưu Gốc")
        self.ui.btnMoveMap.show()
    def on_next_map_step(self):
        if self.map_stage == 1:
            self.map_origin = (self.xyz_widget.X, self.xyz_widget.Y)
            self.ui.plainTextEdit.appendPlainText(f"✅ Đã lưu GỐC: X={self.map_origin[0]:.2f}, Y={self.map_origin[1]:.2f}")
            self.ui.instruction_label.setText("🧭 Bước 2: Di chuyển robot đến GÓC ĐỐI DIỆN sản phẩm.")
            self.ui.btnMoveMap.setText("Lưu Góc")
            self.map_stage = 2

        elif self.map_stage == 2:
            self.map_corner = (self.xyz_widget.X, self.xyz_widget.Y)
            self.ui.plainTextEdit.appendPlainText(f"✅ Đã lưu GÓC ĐỐI: X={self.map_corner[0]:.2f}, Y={self.map_corner[1]:.2f}")

            self.ui.instruction_label.setText("🔄 Đang tạo bản đồ...")
            self.ui.btnMoveMap.setText("Đang xử lý...")
            self.ui.btnMoveMap.setEnabled(False)

            self.xyz_widget.send_command("HOME_ALL")
            self.capture_and_stitch_images()

            self.ui.instruction_label.hide()
            self.ui.btnMoveMap.hide()
            self.map_stage = 0

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainApp()
    window.show()
    sys.exit(app.exec())
