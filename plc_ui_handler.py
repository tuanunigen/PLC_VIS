# plc_ui_handler.py
import time
import datetime
import os
import numpy as np
import cv2
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6 import QtCore, QtWidgets
import os, cv2, numpy as np, datetime

def stitch_tiles_bigtiff(tiles_dir: str,
                         cols: int, rows: int,
                         tile_pattern: str = "r{r:02d}_c{c:02d}.jpg",
                         output_path: str = "stitched_map.tif",
                         snake: bool = True,           # để tương thích với nơi gọi
                         bigtiff: bool = True,
                         compress: str | None = None):
    # Tìm kích thước tile từ 1 file mẫu
    sample_path = os.path.join(tiles_dir, tile_pattern.format(r=1, c=1))
    if not os.path.exists(sample_path):
        raise FileNotFoundError(f"Không thấy tile mẫu: {sample_path}")
    sample = cv2.imread(sample_path, cv2.IMREAD_COLOR)
    if sample is None:
        raise RuntimeError(f"Không đọc được tile mẫu: {sample_path}")
    th, tw = sample.shape[:2]
    ch = sample.shape[2] if sample.ndim == 3 else 1

    full_h = rows * th
    full_w = cols * tw

    # Dùng memmap để không phải trữ toàn bộ trong RAM
    mmap_path = os.path.join(tiles_dir, "_stitch_mmap.dat")
    big = np.memmap(mmap_path, dtype=np.uint8, mode="w+", shape=(full_h, full_w, ch))

    # Đổ từng tile vào đúng vị trí
    for r in range(1, rows + 1):
        # Vì tên file đã chứa cột thật (c=1..cols), không cần quan tâm snake ở đây
        for c in range(1, cols + 1):
            fp = os.path.join(tiles_dir, tile_pattern.format(r=r, c=c))
            tile = cv2.imread(fp, cv2.IMREAD_COLOR)
            if tile is None:
                raise RuntimeError(f"Không đọc được tile: {fp}")
            if tile.shape[0] != th or tile.shape[1] != tw:
                tile = cv2.resize(tile, (tw, th), interpolation=cv2.INTER_AREA)

            y0 = (r - 1) * th
            x0 = (c - 1) * tw
            big[y0:y0 + th, x0:x0 + tw, :ch] = tile

    # Ghi BigTIFF
    try:
        import tifffile as tiff
    except ImportError:
        # Fallback: ghi JPEG/PNG khổ lớn (có thể fail nếu quá to)
        out_np = np.array(big)
        cv2.imwrite(output_path if output_path.lower().endswith((".jpg", ".png"))
                    else "stitched_fallback.jpg", out_np)
        del big
        try:
            os.remove(mmap_path)
        except Exception:
            pass
        return

    out_np = np.array(big)  # map vào RAM để tiff ghi một lần
    del big
    try:
        tiff.imwrite(
            output_path,
            out_np,
            bigtiff=bigtiff,
            compression=compress,  # ví dụ: 'zlib' hoặc 'lzw'
            photometric='rgb' if ch == 3 else 'minisblack'
        )
    finally:
        try:
            os.remove(mmap_path)
        except Exception:
            pass
def np_to_qpixmap(img_bgr: np.ndarray) -> QPixmap:
    if img_bgr is None:
        return QPixmap()
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    qimg = QImage(img_rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)

def pump_gui():
            QtWidgets.QApplication.processEvents(
                QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50
            )

def sleep_ms(ms: int):
    end = QtCore.QDeadlineTimer(ms)
    while not end.hasExpired():
        pump_gui()
        QtCore.QThread.msleep(5)


# Các hằng số dùng chung
SPEED_JOG_VeryFast = 60000
SPEED_JOG_Fast = 40000
SPEED_JOG_Slow = 20000
SPEED_JOG_VerySlow = 5000

class PLCUIHandler:
    def __init__(self, ui, plc):
        self.ui = ui            # Ui_MainWindow instance
        self.plc = plc          # PLCController instance
        self.x = 0
        self.y = 0
        self.z = 0

        self.jog_speed = SPEED_JOG_Fast

        # self.plc.pole_detect(0, 1011)
        # Thiết lập ban đầu
        self.plc.write_register(4, self.jog_speed)
        #Servo ON --X,Y
        self.plc.servo_on(1, 1011)
        #Servo ON -->Z
        self.plc.servo_on(14, 1012)

        self.setup_ui_events()
        self.start_monitoring_position()

    def setup_ui_events(self):
        self.ui.btnMoveHome.clicked.connect(self.move_home)

        self.ui.btnFastJog.clicked.connect(lambda: self.set_speed(SPEED_JOG_Fast))
        self.ui.btnVerrFastJog.clicked.connect(lambda: self.set_speed(SPEED_JOG_VeryFast))
        self.ui.btnSlowJog.clicked.connect(lambda: self.set_speed(SPEED_JOG_Slow))
        self.ui.btnVerySlowJog.clicked.connect(lambda: self.set_speed(SPEED_JOG_VerySlow))

        # Jog X
        self.ui.btnmoveLefft.pressed.connect(lambda: self.jog(3, 2))
        self.ui.btnmoveLefft.released.connect(lambda: self.stop_jog(3))

        self.ui.bttnMoveRight.pressed.connect(lambda: self.jog(2, 3))
        self.ui.bttnMoveRight.released.connect(lambda: self.stop_jog(2))

        # Jog Y
        self.ui.btnMoveUp.pressed.connect(lambda: self.jog(8, 9))
        self.ui.btnMoveUp.released.connect(lambda: self.stop_jog(8))

        self.ui.btnMoveDown.pressed.connect(lambda: self.jog(9, 8))
        self.ui.btnMoveDown.released.connect(lambda: self.stop_jog(9))

        # Jog Z
        self.ui.btnZPlus.pressed.connect(lambda: self.jog(15, 16))
        self.ui.btnZPlus.released.connect(lambda: self.stop_jog(15))

        self.ui.btnZmins.pressed.connect(lambda: self.jog(16, 15))
        self.ui.btnZmins.released.connect(lambda: self.stop_jog(16))

    def set_speed(self, speed):
        self.jog_speed = speed
        self.plc.write_register(4, speed)
        self.plc.write_register(20, speed)

    def jog(self, direction_bit, opposite_bit):
        self.plc.write_coil(opposite_bit, False)
        self.plc.write_coil(direction_bit, True)

    def stop_jog(self, direction_bit):
        self.plc.write_coil(direction_bit, False)

    def move_home(self):
        self.plc.write_coil(4, True)
        self.plc.write_coil(10, True)
        self.plc.write_coil(17, True)
        time.sleep(1)
        self.plc.write_coil(4, False)
        self.plc.write_coil(10, False)
        self.plc.write_coil(17, False)
        print("🏠 Home hoàn tất")

    def start_monitoring_position(self):
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_position_display)
        self.timer.start(50)
    
    def read_u32(self, addr, word_swap=False):
        hi = self.plc.read_register(addr)      # word cao (thường)
        lo = self.plc.read_register(addr + 1)  # word thấp
        if hi is None or lo is None:
            return None
        if word_swap:
            hi, lo = lo, hi
        return ((hi & 0xFFFF) << 16) | (lo & 0xFFFF)

    def u32_to_s32(self, u):
        return u - 0x100000000 if (u is not None and (u & 0x80000000)) else u


    def update_position_display(self):
        ux = self.read_u32(10, word_swap=True)  # X ở D10–D11
        uy = self.read_u32(12, word_swap=True)  # Y ở D12–D13
        uz = self.read_u32(14, word_swap=True)  # Y ở D14–D15

        self.x = self.u32_to_s32(ux)
        self.y = self.u32_to_s32(uy)
        self.z = self.u32_to_s32(uz)
    
        if self.x is not None:
            self.ui.lblX.setText(str(self.x))
        if self.y is not None:
            self.ui.lblY.setText(str(self.y))
        if self.z is not None:
            self.ui.lblZ.setText(str(self.z))
    
    def move_to_xy(self, x_target, y_target,
               x_speed=60000, y_speed=60000,
               word_swap=True,
               x_pos_reg=0, x_spd_reg=2, x_trig=6, x_done=108,
               y_pos_reg=6, y_spd_reg=8, y_trig=12, y_done=110,
               timeout=30):
        """
        Di chuyển tới (x_target, y_target) theo thứ tự: X trước, xong rồi Y.
        Dùng ghi 32-bit để hỗ trợ > 65535 / số âm (dùng write_s32 nếu cần signed).
        """
        # set tốc độ (32-bit)
        self.plc.write_u32(x_spd_reg, x_speed, word_swap=word_swap)
        self.plc.write_u32(y_spd_reg, y_speed, word_swap=word_swap)

        # đi X
        ok = self.plc.move_to_position(pos_register=x_pos_reg, speed_register=x_spd_reg,
                                    trigger_bit=x_trig, position=x_target, speed=x_speed,
                                    finish_bit=x_done, timeout=timeout, word_swap=word_swap)
        if not ok:
            print(f"❌ Move X tới {x_target} thất bại"); return False

        # đi Y
        ok = self.plc.move_to_position(pos_register=y_pos_reg, speed_register=y_spd_reg,
                                    trigger_bit=y_trig, position=y_target, speed=y_speed,
                                    finish_bit=y_done, timeout=timeout, word_swap=word_swap)
        if not ok:
            print(f"❌ Move Y tới {y_target} thất bại"); return False

        return True


    def test_moveLoop(self, 
                  cols=9, rows=4,
                  x_step=5000, y_step=5000,
                  x_speed=60000, y_speed=60000,
                  start_x=0, start_y=0,
                  snake=False,                  # có thể bật nếu muốn
                  word_swap=True,
                  capture_func=None,
                  settle_ms=200,               # tăng mặc định cho chắc
                  show_in_label=None,
                  out_path=None,
                  save_tiles_dir=None,
                  # ====== X backlash compensation ======
                  approach_same_side=True,     # bù backlash X
                  preload_x=400,               # overshoot theo X (xung)
                  overshoot_each_row=True,     # overshoot tại cột đầu mỗi hàng
                  rotate180_before_save=False, # xoay ảnh nếu camera lắp ngược
                  # ====== Z OPTIONS ======
                  USE_Z=False,                 # bật/tắt dùng Z
                  Z_WORK=None,                 # vị trí Z khi chụp
                  Z_SAFE=None,                 # vị trí Z an toàn khi di chuyển
                  Z_SPEED=30000,
                  Z_POLARITY=+1,               # +1: đi xuống là dương; -1: đảo
                  approach_same_side_z=False,  # bù backlash Z (nếu cần)
                  preload_z=200,
                  lift_z_between_moves=False   # nâng Z_SAFE khi di chuyển giữa các tile
                  ):
        """
        Quét lưới, mỗi điểm chụp một frame từ capture_func().
        - Bù backlash theo X kiểu 'always approach from same side' (overshoot rồi tiến về).
        - Hỗ trợ điều khiển trục Z: Z_SAFE khi di chuyển, Z_WORK khi chụp.
        - Hiển thị ảnh PREVIEW (scale nhỏ) vừa với show_in_label (an toàn RAM).
        - Luôn tạo thư mục để lưu ảnh đơn rXX_cYY.jpg (nếu chưa có).
        Trả về (ok: bool, preview_img_bgr: np.ndarray | None).
        """

        # --- Tạo thư mục mặc định nếu chưa truyền vào ---
        if not save_tiles_dir:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            save_tiles_dir = os.path.join("CapturedTiles", ts)
        try:
            os.makedirs(save_tiles_dir, exist_ok=True)
        except Exception as e:
            print(f"❌ Không tạo được thư mục lưu ảnh: {save_tiles_dir} ({e})")
            return False, None
        print(f"📁 Thư mục lưu ảnh đơn: {save_tiles_dir}")

        if capture_func is None:
            print("❌ capture_func chưa được truyền vào.")
            return False, None

        # 0) Move tới điểm xuất phát XY
        if not self.move_to_xy(start_x, start_y,
                            x_speed=x_speed, y_speed=y_speed,
                            word_swap=word_swap):
            return False, None

        # 0.1) Chuẩn bị Z trước khi quét
        if USE_Z:
            # Nâng/hạ về Z_SAFE trước khi dò XY nếu có yêu cầu
            if Z_SAFE is not None:
                ok = self.plc.move_to_position(pos_register=16, speed_register=18, trigger_bit=19,
                                            position=Z_POLARITY * Z_SAFE, speed=Z_SPEED,
                                            finish_bit=116, timeout=30, word_swap=word_swap)
                if not ok:
                    print("❌ Không đưa được Z về Z_SAFE đầu phiên")
                    return False, None
                sleep_ms(settle_ms)

            # Xuống Z_WORK để chụp cho tile đầu (nếu không bật nâng/hạ giữa tile)
            if Z_WORK is None:
                print("⚠️ USE_Z=True nhưng chưa đặt Z_WORK → bỏ qua Z.")
            elif not lift_z_between_moves:
                if approach_same_side_z and preload_z:
                    self.plc.move_to_position(16, 18, 19,
                                            position=Z_POLARITY * (Z_WORK - preload_z), speed=Z_SPEED,
                                            finish_bit=116, timeout=30, word_swap=word_swap)
                    sleep_ms(settle_ms)
                ok = self.plc.move_to_position(pos_register=16, speed_register=18, trigger_bit=19,
                                            position=Z_POLARITY * Z_WORK, speed=Z_SPEED,
                                            finish_bit=116, timeout=30, word_swap=word_swap)
                if not ok:
                    print("❌ Không đưa được Z về Z_WORK đầu phiên")
                    return False, None
                sleep_ms(settle_ms)

        # 1) Lấy mẫu để biết kích thước frame
        sleep_ms(settle_ms)
        sample = capture_func()
        if sample is None:
            print("❌ Không nhận được frame từ capture_func.")
            return False, None
        frame_h, frame_w = sample.shape[:2]

        # Kích thước full chỉ để tính scale preview
        full_w = cols * frame_w
        full_h = rows * frame_h

        # 2) Tính scale preview dựa trên label hiển thị
        if show_in_label is not None and show_in_label.width() > 0 and show_in_label.height() > 0:
            max_w = max(1, show_in_label.width() - 10)
            max_h = max(1, show_in_label.height() - 10)
            preview_scale = min(max_w / full_w, max_h / full_h, 1.0)
        else:
            max_side = 4000
            preview_scale = min(max_side / max(full_w, full_h), 1.0)

        if preview_scale <= 0:
            preview_scale = 0.1

        pw = max(1, int(frame_w * preview_scale))
        ph = max(1, int(frame_h * preview_scale))
        preview_w = cols * pw
        preview_h = rows * ph

        # 3) Canvas preview
        preview_img = np.zeros((preview_h, preview_w, 3), dtype=np.uint8)

        # 4) Helper: chụp + tiền xử lý (xoay nếu cần)
        def grab_frame():
            f = capture_func()
            if f is None:
                return None
            if rotate180_before_save:
                f = cv2.rotate(f, cv2.ROTATE_180)
            return f

        # 5) Vòng quét
        for r in range(rows):
            # — đưa Y tới hàng r (hàng 0 đã ở start_y)
            if r == 0:
                y_target = start_y
            else:
                y_target = start_y + r * y_step
                ok = self.plc.move_to_position(pos_register=6, speed_register=8, trigger_bit=12,
                                            position=y_target, speed=y_speed,
                                            finish_bit=110, timeout=30, word_swap=word_swap)
                if not ok:
                    print(f"❌ Lỗi khi di chuyển Y tới {y_target}")
                    return False, None
                sleep_ms(settle_ms)

            # — đảm bảo X về cột 1 theo cùng chiều (loại trừ backlash)
            if approach_same_side:
                if overshoot_each_row:
                    ok = self.plc.move_to_position(pos_register=0, speed_register=2, trigger_bit=6,
                                                position=start_x - preload_x, speed=x_speed,
                                                finish_bit=108, timeout=30, word_swap=word_swap)
                    if not ok:
                        print(f"⚠️ Overshoot X thất bại ở hàng {r+1}")
                    sleep_ms(settle_ms)

                ok = self.plc.move_to_position(pos_register=0, speed_register=2, trigger_bit=6,
                                            position=start_x, speed=x_speed,
                                            finish_bit=108, timeout=30, word_swap=word_swap)
                if not ok:
                    print(f"❌ Không đưa được X về start_x ở hàng {r+1}")
                    return False, None
                sleep_ms(settle_ms)
            else:
                ok = self.plc.move_to_position(pos_register=0, speed_register=2, trigger_bit=6,
                                            position=start_x, speed=x_speed,
                                            finish_bit=108, timeout=30, word_swap=word_swap)
                if not ok:
                    print(f"❌ Không đưa được X về start_x ở hàng {r+1}")
                    return False, None
                sleep_ms(settle_ms)

            # — duyệt cột
            for c in range(cols):
                move_col = (cols - 1 - c) if (snake and (r % 2 == 1)) else c
                x_target = start_x + move_col * x_step

                # Nếu cần nâng Z trước khi di chuyển tile tiếp theo
                if USE_Z and lift_z_between_moves and Z_SAFE is not None:
                    ok = self.plc.move_to_position(pos_register=16, speed_register=18, trigger_bit=19,
                                                position=Z_POLARITY * Z_SAFE, speed=Z_SPEED,
                                                finish_bit=112, timeout=30, word_swap=word_swap)
                    if not ok:
                        print("❌ Không đưa được Z về Z_SAFE trước khi di chuyển")
                        return False, None
                    sleep_ms(settle_ms)

                # Move X tới đúng cột (snake đã xử lý trong move_col)
                ok = self.plc.move_to_position(pos_register=0, speed_register=2, trigger_bit=6,
                                            position=x_target, speed=x_speed,
                                            finish_bit=108, timeout=30, word_swap=word_swap)
                if not ok:
                    print(f"❌ Lỗi khi di chuyển X tới {x_target} ở hàng {r+1}")
                    return False, None
                sleep_ms(settle_ms)

                # Hạ Z_WORK để chụp (nếu dùng Z và bật lift)
                if USE_Z and lift_z_between_moves and (Z_WORK is not None):
                    if approach_same_side_z and preload_z:
                        self.plc.move_to_position(16, 18, 19,
                                                position=Z_POLARITY * (Z_WORK - preload_z), speed=Z_SPEED,
                                                finish_bit=116, timeout=30, word_swap=word_swap)
                        sleep_ms(settle_ms)
                    ok = self.plc.move_to_position(pos_register=16, speed_register=18, trigger_bit=19,
                                                position=Z_POLARITY * Z_WORK, speed=Z_SPEED,
                                                finish_bit=116, timeout=30, word_swap=word_swap)
                    if not ok:
                        print("❌ Không đưa được Z về Z_WORK trước khi chụp")
                        return False, None
                    sleep_ms(settle_ms)

                # Chụp frame
                frame = grab_frame()
                if frame is None:
                    print(f"❌ Không nhận được frame tại hàng {r+1}, cột {c+1}")
                    return False, None

                # Lưu tile theo cột vật lý trái->phải (r, c)
                tile_name = f"r{r+1:02d}_c{c+1:02d}.jpg"
                cv2.imwrite(os.path.join(save_tiles_dir, tile_name), frame)

                # Dán preview
                small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
                px = c * pw  # dán theo cột vật lý (không phụ thuộc snake)
                py = r * ph
                preview_img[py:py+ph, px:px+pw] = small

                if show_in_label is not None:
                    show_in_label.setPixmap(np_to_qpixmap(preview_img))
                pump_gui()

            pump_gui()

        # 6) Sau khi quét xong: nâng Z về an toàn nếu có
        if USE_Z and Z_SAFE is not None:
            ok = self.move_to_position(pos_register=16, speed_register=18, trigger_bit=19,
                                        position=Z_POLARITY * Z_SAFE, speed=Z_SPEED,
                                        finish_bit=116, timeout=30, word_swap=word_swap)
            if not ok:
                print("⚠️ Không đưa được Z về Z_SAFE cuối phiên")
            sleep_ms(settle_ms)

        # 7) Ghép BigTIFF
        if save_tiles_dir:
            try:
                bigtiff_path = os.path.join(save_tiles_dir, "stitched_map.tif")
                stitch_tiles_bigtiff(
                    tiles_dir=save_tiles_dir,
                    cols=cols,
                    rows=rows,
                    tile_pattern="r{r:02d}_c{c:02d}.jpg",
                    output_path=bigtiff_path,
                    snake=snake,     # ghép theo tên file nên OK cho cả snake
                    bigtiff=True,
                    compress="zlib"
                )
                print(f"✅ Đã ghép BigTIFF: {bigtiff_path}")
            except Exception as e:
                print(f"⚠️ Lỗi ghép BigTIFF: {e}")

        print("✅ Hoàn tất chạy lưới (preview).")
        self.move_home()

        # 8) Hiển thị preview lần cuối
        if show_in_label is not None:
            show_in_label.setPixmap(np_to_qpixmap(preview_img))

        # Lưu preview nếu cần
        if out_path:
            try:
                cv2.imwrite(out_path, preview_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            except Exception as e:
                print(f"⚠️ Không thể lưu ảnh preview: {e}")

        return True, preview_img



