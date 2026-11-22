import time
import random
import serial
import serial.tools.list_ports


def list_serial_ports() -> list:
    """Returns a list of available USB/COM ports on the system."""
    return [port.device for port in serial.tools.list_ports.comports()]


class SensorSource:
    def __init__(
        self,
        mode: str = "simulator",
        port: str = None,
        baud: int = 9600,
        sim_cover: int = 50,
        sim_rain: float = 60.0,
        sim_slope: float = 15.0,
    ):
        self.mode = mode
        self.port = port
        self.baud = baud
        self.ser = None
        self.start_time = time.time()

        # Simulation parameters
        self.sim_cover = sim_cover
        self.sim_rain = sim_rain
        self.sim_slope = sim_slope

        if self.mode == "arduino" and self.port:
            self.ser = serial.Serial(self.port, self.baud, timeout=1.5)
            time.sleep(2.0)  # Allow Arduino Uno auto-reset after serial connect
            self.ser.reset_input_buffer()

    def read_packet(self):
        """
        Returns a standardized dict:
        {'time_s': float, 'moisture_adc': int, 'turbidity_adc': int, 'flow_pulses': int}
        """
        if self.mode == "arduino":
            if not self.ser or not self.ser.is_open:
                return None
            try:
                raw_line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw_line:
                    return None
                parts = raw_line.split(",")
                if len(parts) == 4:
                    return {
                        "time_s": round(int(parts[0]) / 1000.0, 1),
                        "moisture_adc": int(parts[1]),
                        "turbidity_adc": int(parts[2]),
                        "flow_pulses": int(parts[3]),
                    }
            except (ValueError, serial.SerialException):
                return None
            return None

        # --- SIMULATOR MODE (Physics-Informed Synthetic Stream) ---
        elapsed = time.time() - self.start_time
        cover_protection = 1.0 - 0.88 * (1.0 - pow(2.71828, -0.04 * self.sim_cover))

        # Soil moisture increases during simulated rainfall and stabilizes higher with mulch
        wetting_rate = (self.sim_rain / 15.0) * (1.0 + self.sim_cover / 180.0)
        moist_adc = int(max(320, 760 - min(380, elapsed * wetting_rate) + random.randint(-6, 6)))

        # Runoff initiation is delayed by leaf interception
        runoff_delay_s = 3.0 + (self.sim_cover * 0.12)
        if elapsed < runoff_delay_s:
            pulses = 0
            turb_adc = int(850 + random.randint(-5, 5))  # Clear sensor before runoff
        else:
            flow_intensity = (self.sim_rain / 10.0) * (0.4 + 0.6 * cover_protection)
            pulses = max(0, int(flow_intensity + random.randint(-1, 2)))
            sediment_load = (self.sim_rain / 80.0) * (self.sim_slope / 15.0) * cover_protection * 480
            # First flush peaks early, then tapers slightly
            flush_decay = max(0.55, 1.0 - (elapsed - runoff_delay_s) * 0.01)
            turb_adc = int(max(180, min(850, 845 - (sediment_load * flush_decay) + random.randint(-12, 12))))

        return {
            "time_s": round(elapsed, 1),
            "moisture_adc": moist_adc,
            "turbidity_adc": turb_adc,
            "flow_pulses": pulses,
        }

    def close(self):
        if self.ser and self.ser.is_open:
            self.ser.close()