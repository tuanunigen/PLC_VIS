# plc_controller.py
import time
from pymodbus.client.sync import ModbusTcpClient

class PLCController:
    def __init__(self, ip='192.168.3.10', port=502, unit_id=1):
        self.ip = ip
        self.port = port
        self.unit_id = unit_id
        self.client = ModbusTcpClient(ip, port=port)
        self.connected = self.client.connect()

    def is_connected(self):
        return self.connected and self.client.is_socket_open()

    def write_coil(self, addr, value):
        if self.is_connected():
            self.client.write_coil(addr, value, unit=self.unit_id)
            time.sleep(0.05)

    def write_register(self, addr, value):
        if self.is_connected():
            self.client.write_register(addr, value, unit=self.unit_id)
            time.sleep(0.05)

    def read_coil(self, addr):
        if self.is_connected():
            res = self.client.read_coils(addr, 1, unit=self.unit_id)
            return res.bits[0] if not res.isError() else None
        return None

    def read_input(self, addr):
        if self.is_connected():
            res = self.client.read_discrete_inputs(addr, 1, unit=self.unit_id)
            return res.bits[0] if not res.isError() else None
        return None

    def read_register(self, addr):
        if self.is_connected():
            res = self.client.read_holding_registers(addr, 1, unit=self.unit_id)
            return res.registers[0] if not res.isError() else None
        return None

    def pulse_coil(self, addr, delay=0.1):
        """Gửi xung True → False"""
        self.write_coil(addr, True)
        time.sleep(delay)
        self.write_coil(addr, False)

    def close(self):
        if self.client:
            self.client.close()
            
    def servo_on(self, coil_bit, feedback_bit=None):
        """Bật servo, kiểm tra phản hồi nếu cần"""
        if feedback_bit is not None:
            ready = self.read_coil(feedback_bit)
            if ready is True:
                print("✅ Servo đã sẵn sàng.")
                return
        self.write_coil(coil_bit, True)
        print("🔛 Servo ON")

    def servo_off(self, coil_bit):
        self.write_coil(coil_bit, False)
        print("🔴 Servo OFF")
    
    def pole_detect(self, detect_bit, confirm_input_bit, timeout=10):
        try:
            # Gửi xung phát hiện
            current = self.read_coil(detect_bit)
            if current:
                self.write_coil(detect_bit, False)
                time.sleep(0.1)
                self.write_coil(detect_bit, True)
                time.sleep(0.1)
                self.write_coil(detect_bit, False)
            else:
                self.write_coil(detect_bit, True)
                time.sleep(0.1)
                self.write_coil(detect_bit, False)

            print("✅ Đã gửi xung detect")
            print("⏳ Đang đợi xác nhận ON...")

            # Đợi ON
            start = time.time()
            while time.time() - start < timeout:
                bit_state = self.read_input(confirm_input_bit)
                if bit_state is True:
                    print("✅ Xác nhận ON. Đang đợi OFF...")
                    break
                time.sleep(0.1)
            else:
                print("❌ Timeout: Không thấy ON.")
                return False

            # Đợi OFF
            start = time.time()
            while time.time() - start < timeout:
                bit_state = self.read_input(confirm_input_bit)
                if bit_state is False:
                    print("✅ Đã OFF → Hoàn tất detect.")
                    return True
                time.sleep(0.1)
            else:
                print("❌ Timeout: Không thấy OFF.")
                return False

        except Exception as e:
            print(f"❌ Lỗi pole_detect: {e}")
            return False
    
    def write_u32(self, addr, value, word_swap=True):
        """
        Ghi 32-bit unsigned vào 2 holding registers bắt đầu tại addr.
        FX thường lưu LowWord trước HighWord → word_swap=True.
        """
        value &= 0xFFFFFFFF
        hi = (value >> 16) & 0xFFFF
        lo = value & 0xFFFF
        # nếu PLC lưu Low trước High thì ta phải gửi [lo, hi]
        words = [lo, hi] if word_swap else [hi, lo]
        self.client.write_registers(addr, words, unit=self.unit_id)

    def write_s32(self, addr, value, word_swap=True):
        """Ghi 32-bit có dấu (two's complement)."""
        if value < 0:
            value = (value + (1 << 32)) & 0xFFFFFFFF
        self.write_u32(addr, value, word_swap=word_swap)

    
    def move_to_position(self, pos_register, speed_register, trigger_bit,
                     position, speed,
                     finish_bit=None, timeout=15, word_swap=False):
        # GHI 32-BIT cho tốc độ & vị trí
        self.write_u32(speed_register, speed,  word_swap=word_swap)
        self.write_u32(pos_register,   position, word_swap=word_swap)

        # Kích xung chạy
        self.write_coil(trigger_bit, True)
        time.sleep(0.05)
        self.write_coil(trigger_bit, False)

        if finish_bit is None:
            return True

        t0 = time.time()
        while time.time() - t0 < timeout:
            st = self.read_coil(finish_bit)
            if st:
                return True
            time.sleep(0.05)
        print("⚠️ Timeout move_to_position")
        return False




