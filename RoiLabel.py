# RoiLabel.py
import os,time
import numpy as np
from PyQt6.QtWidgets import QLabel, QDialog
from PyQt6.QtGui import QPixmap, QPainter, QPen,QFontMetrics
from PyQt6.QtCore import Qt, QRect, QPoint, pyqtSignal,QSize
import cv2
from EditDialog import SelectModelClassDialog

class RoiLabel(QLabel):
    roi_created = pyqtSignal(str, int, int, int, int)
    roi_mouse_moving = pyqtSignal(int, int)

    def __init__(self, parent=None, class_list=None):
        super().__init__(parent)
        self.display_mode = "debug"
        self.result_list = []
        self.class_list = class_list or ["object"]
        self.drawing = False
        self.start_point = QPoint()
        self.end_point = QPoint()
        self.roi_rects = []
        self.original_pixmap = None
        self.display_pixmap = None
        self.model_loader = None
        # Dialog will be set after model_loader is assigned
        self.dialog = None
        self.qpixmap_to_cvimg = None
        self.selected_index = None
        self.dragging = False
        self.drag_offset = QPoint()
        self.selected_index = None
        self.delete_requested = False

    def set_model_loader(self, loader):
        self.model_loader = loader
        self.dialog = SelectModelClassDialog("MODELS", self.model_loader, show_delete=False)

        self.setMouseTracking(True)

    def setPixmap(self, pixmap: QPixmap):
        self.original_pixmap = pixmap
        self.display_pixmap = pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        super().setPixmap(self.display_pixmap)
        self.update()

    def resizeEvent(self, event):
        if self.original_pixmap:
            self.setPixmap(self.original_pixmap)
        super().resizeEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.display_pixmap:
            pos = event.position().toPoint()
            display_rect = self._get_pixmap_rect()

            if not display_rect.contains(pos):
                return

            clicked = False
            for i, (_, class_name, _, rect,_) in enumerate(self.roi_rects): 

                if self._hit_text_area(class_name, rect, pos):
                    self.selected_index = i
                    self.dragging = True
                    self.drag_offset = pos - (rect.topLeft() + display_rect.topLeft())
                    clicked = True
                    break

            if not clicked:
                self.selected_index = None
                self.drawing = True
                self.start_point = pos
                self.end_point = pos

            self.update()

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        display_rect = self._get_pixmap_rect()

        if not display_rect.contains(pos):
            return

        x_in_image = pos.x() - display_rect.left()
        y_in_image = pos.y() - display_rect.top()
        self.roi_mouse_moving.emit(x_in_image, y_in_image)

        if self.drawing:
            self.end_point = pos
        elif self.dragging and self.selected_index is not None:
            dx = pos.x() - self.drag_offset.x() - display_rect.x()
            dy = pos.y() - self.drag_offset.y() - display_rect.y()

            roi = self.roi_rects[self.selected_index]
            if len(roi) >= 4:
                rect = roi[3]
                new_rect = QRect(dx, dy, rect.width(), rect.height())
                self.roi_rects[self.selected_index] = (
                    *roi[:3], new_rect, *roi[4:]  # giữ nguyên các trường còn lại nếu có
                )
        self.update()
    
    def mouseDoubleClickEvent(self, event):
        pos = event.position().toPoint()
        if self.selected_index is not None:
            model, class_name, roi_type, rect, tolerance = self.roi_rects[self.selected_index]
            if self._hit_text_area(class_name, rect, pos):
                dlg = SelectModelClassDialog("MODELS", self.model_loader, show_delete=True)
                if roi_type == "template":
                    dlg.set_original_template_name(class_name)
                dlg.type_combo.setCurrentText(roi_type)

                # Thiết lập expected value
                if roi_type == "classification":
                    dlg.model_combo.setCurrentText(os.path.basename(model))
                    dlg.class_combo.setCurrentText(class_name)
                else:
                    dlg.class_input.setText(class_name)

                # Thiết lập tolerance nếu là color
                if roi_type == "color":
                    dlg.tolerance_input.setText(str(tolerance or 30))

                result = dlg.exec()
                if result == QDialog.DialogCode.Accepted:
                    new_model, new_class, new_type, new_tol = dlg.get_selection()

                    if new_type == "template":
                        # cập nhật lại ảnh template từ ROI mới
                        display_rect = self._get_pixmap_rect()
                        rect = self.roi_rects[self.selected_index][3]  # lấy rect hiện tại

                        x_orig = int(rect.x() * self.original_pixmap.width() / self.display_pixmap.width())
                        y_orig = int(rect.y() * self.original_pixmap.height() / self.display_pixmap.height())
                        w_orig = int(rect.width() * self.original_pixmap.width() / self.display_pixmap.width())
                        h_orig = int(rect.height() * self.original_pixmap.height() / self.display_pixmap.height())

                        cropped = self.original_pixmap.copy(x_orig, y_orig, w_orig, h_orig)

                        template_path = os.path.join("templates", f"{new_class}.png")
                        os.makedirs("templates", exist_ok=True)
                        cropped.save(template_path)
                        print(f"[INFO] Updated template image: {template_path}")

                    self.roi_rects[self.selected_index] = (new_model, new_class, new_type, rect, new_tol)
                    self.update()

                elif result == 2:
                    _, class_name, roi_type, _, _ = self.roi_rects[self.selected_index]
                    
                    # ❗ Nếu là template thì xóa file template tương ứng
                    if roi_type == "template":
                        template_path = os.path.join("templates", f"{class_name}.png")
                        if os.path.exists(template_path):
                            try:
                                os.remove(template_path)
                                print(f"[INFO] Deleted template: {template_path}")
                            except Exception as e:
                                print(f"[ERROR] Could not delete template: {e}")

                    del self.roi_rects[self.selected_index]
                    self.selected_index = None
                    self.update()


    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.drawing:
                self.drawing = False
                self.end_point = event.position().toPoint()
                display_rect = self._get_pixmap_rect()
                rect = QRect(self.start_point, self.end_point).normalized()
                if not display_rect.contains(rect.center()):
                    return
                if rect.width() < 5 or rect.height() < 5:
                    return
                if self.dialog is None:
                    self.dialog = SelectModelClassDialog("MODELS", self.model_loader, show_delete=False)
                if self.dialog.exec():
                    model_path, class_name, roi_type, tolerance = self.dialog.get_selection()

                    # 👉 Di chuyển lên đây
                    x_in_image = rect.x() - display_rect.x()
                    y_in_image = rect.y() - display_rect.y()

                    if roi_type == "template":
                        existing_names = [cls for _, cls, typ, *_ in self.roi_rects if typ == "template"]
                        if class_name in existing_names:
                            from PyQt6.QtWidgets import QMessageBox
                            QMessageBox.warning(self, "Duplicate Template", f"Template '{class_name}' already exists in current image.")
                            return  # không thêm ROI mới

                        template_path = os.path.join("templates", f"{class_name}.png")
                        os.makedirs("templates", exist_ok=True)

                        # chuyển tọa độ từ display sang original
                        x_orig = int(x_in_image * self.original_pixmap.width() / self.display_pixmap.width())
                        y_orig = int(y_in_image * self.original_pixmap.height() / self.display_pixmap.height())
                        w_orig = int(rect.width() * self.original_pixmap.width() / self.display_pixmap.width())
                        h_orig = int(rect.height() * self.original_pixmap.height() / self.display_pixmap.height())

                        cropped = self.original_pixmap.copy(x_orig, y_orig, w_orig, h_orig)
                        cropped.save(template_path)

                    self.roi_rects.append((
                        model_path,
                        class_name,
                        roi_type,
                        QRect(x_in_image, y_in_image, rect.width(), rect.height()),
                        tolerance
                    ))
                    self.roi_created.emit(class_name, x_in_image, y_in_image, rect.width(), rect.height())

            self.dragging = False
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.display_pixmap:
            return

        painter = QPainter(self)
        pen = QPen(Qt.GlobalColor.red, 2, Qt.PenStyle.SolidLine)
        painter.setPen(pen)
        display_rect = self._get_pixmap_rect()

        for i, roi in enumerate(self.roi_rects):
            if len(roi) == 5:
                _, class_name, _, rect, _ = roi
            elif len(roi) == 4:
                _, class_name, _, rect = roi
            elif len(roi) == 3:
                _, class_name, rect = roi
            else:
                continue  # bỏ qua ROI hỏng

            # 🚨 Chỉ hiển thị ROI FAIL nếu đang ở chế độ production
            if self.display_mode == "production" and self.result_list:
                if i < len(self.result_list):
                    status = self.result_list[i][2]
                    if status != "FAIL":
                        continue  # Bỏ qua ROI nếu không bị FAIL

            draw_rect = QRect(
                rect.x() + display_rect.x(),
                rect.y() + display_rect.y(),
                rect.width(),
                rect.height()
            )

            # Đổi màu viền cho ROI đang chọn
            if i == self.selected_index:
                pen.setColor(Qt.GlobalColor.yellow)
            else:
                pen.setColor(Qt.GlobalColor.red)

            painter.setPen(pen)
            painter.drawRect(draw_rect)
            painter.drawText(draw_rect.topLeft() + QPoint(4, 12), class_name)

        # ✅ Vẽ cross hair ở giữa widget (sau khi đã vẽ ROI)
        if self.display_mode == "crosshair":
            center = QPoint(self.width() // 2, self.height() // 2)
            pen = QPen(Qt.GlobalColor.green, 2)
            painter.setPen(pen)
            painter.drawLine(center.x() - 10, center.y(), center.x() + 10, center.y())
            painter.drawLine(center.x(), center.y() - 10, center.x(), center.y() + 10)

        # ✅ Vẽ ROI đang vẽ
        if self.drawing:
            temp_rect = QRect(self.start_point, self.end_point).normalized()
            if display_rect.contains(temp_rect.center()):
                painter.drawRect(temp_rect)


    def _hit_text_area(self, class_name, rect, pos_on_widget):
        """Kiểm tra nếu điểm click nằm trên phần text (class name) của ROI"""
        display_rect = self._get_pixmap_rect()
        text_point = rect.topLeft() + display_rect.topLeft() + QPoint(1, 1)
        font_metrics = QFontMetrics(self.font())
        text_width = font_metrics.horizontalAdvance(class_name)
        text_height = font_metrics.height()
        text_rect = QRect(text_point, QSize(text_width, text_height))
        return text_rect.contains(pos_on_widget)


    def _get_pixmap_rect(self):
        if not self.display_pixmap:
            return QRect()
        w = self.display_pixmap.width()
        h = self.display_pixmap.height()
        x = (self.width() - w) // 2
        y = (self.height() - h) // 2
        return QRect(x, y, w, h)

    def crop_all_rois_and_check(self):
        if not self.original_pixmap or not self.model_loader or not self.qpixmap_to_cvimg:
            return []

        display_rect = self._get_pixmap_rect()
        scale_x = self.original_pixmap.width() / display_rect.width()
        scale_y = self.original_pixmap.height() / display_rect.height()

        results_list = []
        model_cache = {}

        for idx, (model_path, expected_class, roi_type, rect, tolerance) in enumerate(self.roi_rects):
            x_orig = int(rect.x() * scale_x)
            y_orig = int(rect.y() * scale_y)
            w_orig = int(rect.width() * scale_x)
            h_orig = int(rect.height() * scale_y)

            if x_orig >= self.original_pixmap.width() or y_orig >= self.original_pixmap.height():
                print(f"[ERROR] ROI_{idx+1} nằm ngoài ảnh gốc: x={x_orig}, y={y_orig}")
                results_list.append((f"ROI_{idx+1}", expected_class, "FAIL", "Invalid ROI"))
                continue

            w_orig = min(w_orig, self.original_pixmap.width() - x_orig)
            h_orig = min(h_orig, self.original_pixmap.height() - y_orig)

            if w_orig <= 0 or h_orig <= 0:
                print(f"[ERROR] ROI_{idx+1} invalid after crop: x={x_orig}, y={y_orig}, w={w_orig}, h={h_orig}")
                results_list.append((f"ROI_{idx+1}", expected_class, "FAIL", "Invalid ROI"))
                continue

            cropped_pixmap = self.original_pixmap.copy(x_orig, y_orig, w_orig, h_orig)

            try:
                img_np = self.qpixmap_to_cvimg(cropped_pixmap)

                

                img_resized = cv2.resize(img_np, (128, 128))

                predicted = ""
                status = "FAIL"

                try:
                    if roi_type == "classification":
                        if model_path not in model_cache:
                            model_cache[model_path] = self.model_loader(model_path)
                        model = model_cache[model_path]
                        result = model.predict(img_resized, verbose=False)[0]
                        predicted = result.names[int(result.probs.top1)]
                        status = "PASS" if predicted == expected_class else "FAIL"
                       
                        # ✅ Ghi ảnh crop vào TestImg/label/...
                        label_folder = os.path.join("TestImg", predicted)
                        os.makedirs(label_folder, exist_ok=True)
                        timestamp = int(time.time() * 1000)
                        save_path = os.path.join(label_folder, f"roi_{idx+1}_{timestamp}.jpg")
                        cv2.imwrite(save_path, img_np)

                    elif roi_type == "color":
                        avg_color = img_np.mean(axis=(0, 1))
                        expected_bgr = np.array([int(x) for x in expected_class.split(",")])
                        tolerance = tolerance or 30  # fallback nếu None
                        status = "PASS" if np.all(np.abs(avg_color - expected_bgr) < tolerance) else "FAIL"
                        predicted = f"{avg_color.astype(int)}"

                    elif roi_type == "ocr":    
                        import easyocr                    
                        reader = easyocr.Reader(['en']) 
                        results = reader.readtext(img_np)

                        if results:
                            predicted = results[0][1].strip()
                            status = "PASS" if expected_class in predicted else "FAIL"
                        else:
                            predicted = "N/A"
                            status = "FAIL"

                    elif roi_type == "barcode":
                        from pyzbar.pyzbar import decode
                        barcodes = decode(img_np)
                        predicted = barcodes[0].data.decode("utf-8") if barcodes else "N/A"
                        status = "PASS" if expected_class in predicted else "FAIL"
                    
                    elif roi_type == "template":
                        template_path = os.path.join("templates", f"{expected_class}.png")
                        if not os.path.exists(template_path):
                            predicted = "Template not found"
                            status = "FAIL"
                        else:
                            template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
                            roi_gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)

                            # ✅ Tiền xử lý kép: medianBlur + GaussianBlur
                            template = cv2.medianBlur(template, 3)
                            template = cv2.GaussianBlur(template, (3, 3), 0)

                            roi_gray = cv2.medianBlur(roi_gray, 3)
                            roi_gray = cv2.GaussianBlur(roi_gray, (3, 3), 0)

                            try:
                                res = cv2.matchTemplate(roi_gray, template, cv2.TM_CCOEFF_NORMED)
                                _, max_val, _, _ = cv2.minMaxLoc(res)
                                predicted = f"Score: {max_val:.2f}"

                                threshold = 0.40  # 👈 điều chỉnh ngưỡng tại đây nếu cần
                                status = "PASS" if max_val > threshold else "FAIL"
                            except Exception as e:
                                predicted = f"ERROR: {e}"
                                status = "FAIL"

                    else:
                        predicted = "Unsupported type"
                        status = "FAIL"

                except Exception as e:
                    predicted = f"ERROR: {e}"
                    status = "ERROR"

                results_list.append((f"ROI_{idx+1}", expected_class, status, predicted))

            except Exception as e:
                print(f"[ERROR] Exception in ROI_{idx+1}: {e}")
                results_list.append((f"ROI_{idx+1}", expected_class, f"ERROR: {str(e)}", "N/A"))

        self.result_list = results_list
        return results_list
