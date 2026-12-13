"""Official RoboCupJunior Erebus v26.1 Emitter/Receiver communication protocol."""

from dataclasses import dataclass
import struct
from typing import Iterable, Optional, Sequence, Tuple

from rescue_bot.config import ALL_REPORT_TYPES, POST_EMIT_HOLD_S, STOP_SETTLE_TIME_S
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController


@dataclass(frozen=True)
class GameInfo:
    """Parsed 16-byte game telemetry packet ('c f i i') from MainSupervisor."""

    score: float
    remaining_game_time_s: int
    remaining_real_time_s: int
    received_at_sim_time_s: float


class SupervisorComms:
    """Implements Erebus v26.1 supervisor protocol verified against MainSupervisor.py & Robot.py."""

    def __init__(self, hal: RobotHAL) -> None:
        self.hal = hal
        self.latest_game_info: Optional[GameInfo] = None
        self.lop_count: int = 0
        self._pending_lop_event: bool = False

    def poll_packets(self) -> int:
        """Drain receiver queue and process all supervisor messages. Returns count processed."""
        receiver = self.hal.receiver
        if receiver is None:
            return 0
        processed = 0
        while receiver.getQueueLength() > 0:
            raw = receiver.getBytes()
            processed += 1
            try:
                self._handle_packet(raw)
            except Exception as exc:
                self.hal.logger.warn(f"Failed to parse supervisor packet ({len(raw)}B): {exc}")
            receiver.nextPacket()
        return processed

    def _handle_packet(self, data: bytes) -> None:
        length = len(data)
        if length == 16:
            tag_b, score, game_left, real_left = struct.unpack("c f i i", data)
            if tag_b.decode("utf-8", errors="ignore") == "G":
                self.latest_game_info = GameInfo(
                    score=float(score),
                    remaining_game_time_s=int(game_left),
                    remaining_real_time_s=int(real_left),
                    received_at_sim_time_s=self.hal.get_time(),
                )
        elif length == 1:
            (tag_b,) = struct.unpack("c", data)
            if tag_b.decode("utf-8", errors="ignore") == "L":
                self.lop_count += 1
                self._pending_lop_event = True
                self.hal.logger.warn(f"Lack of Progress notification received (count={self.lop_count}).")

    def consume_lop_event(self) -> bool:
        """Return True once if a new Lack of Progress packet was received since last check."""
        flag = self._pending_lop_event
        self._pending_lop_event = False
        return flag

    def _send_bytes(self, payload: bytes, label: str) -> bool:
        if self.hal.emitter is None:
            self.hal.logger.error(f"Cannot send {label}: emitter device not available.")
            return False
        self.hal.emitter.send(payload)
        return True

    def request_game_info(self) -> bool:
        """Send 'G' packet requesting score and timers."""
        return self._send_bytes(struct.pack("c", b"G"), "game_info_request")

    def wait_for_fresh_game_info(self, timeout_s: float = 0.5) -> Tuple[Optional[GameInfo], bool]:
        """Request 'G' and step simulation until a fresh GameInfo packet arrives; returns (info, fresh)."""
        prev_time = self.latest_game_info.received_at_sim_time_s if self.latest_game_info else -1.0
        if not self.request_game_info():
            return None, False
        start_t = self.hal.get_time()
        while (self.hal.get_time() - start_t) < timeout_s:
            self.hal.refresh_wheel_velocities()
            if not self.hal.step():
                break
            self.poll_packets()
            if self.latest_game_info and self.latest_game_info.received_at_sim_time_s > prev_time:
                return self.latest_game_info, True
        return self.latest_game_info, False

    def wait_for_game_info(self, timeout_s: float = 0.5) -> Optional[GameInfo]:
        """Request 'G' and step simulation until a fresh GameInfo response arrives."""
        info, _fresh = self.wait_for_fresh_game_info(timeout_s=timeout_s)
        return info

    def request_lop(self) -> bool:
        """Send 'L' packet requesting Lack of Progress relocation to last checkpoint."""
        return self._send_bytes(struct.pack("c", b"L"), "lack_of_progress")

    def send_exit(self) -> bool:
        """Send 'E' packet signaling run completion (call on start tile for exit bonus)."""
        return self._send_bytes(struct.pack("c", b"E"), "exit_command")

    @staticmethod
    def pack_victim_or_target(x_m: float, z_m: float, symbol: str) -> bytes:
        """Pack 9-byte identification packet ('i i c') using integer centimeters."""
        sym = symbol.upper().strip()
        if sym not in ALL_REPORT_TYPES:
            raise ValueError(f"Unsupported victim/target symbol '{symbol}'. Expected one of {ALL_REPORT_TYPES}.")
        x_cm = int(round(x_m * 100.0))
        z_cm = int(round(z_m * 100.0))
        return struct.pack("i i c", x_cm, z_cm, sym.encode("utf-8"))

    def send_victim_or_target(
        self,
        x_m: float,
        z_m: float,
        symbol: str,
        motion: Optional[MotionController] = None,
        settle_stop: bool = True,
    ) -> bool:
        """Submit a victim or cognitive target report, enforcing >= 1.0 s stop rule if `motion` is given."""
        payload = self.pack_victim_or_target(x_m, z_m, symbol)
        if settle_stop and motion is not None:
            if not motion.wait(STOP_SETTLE_TIME_S):
                return False
        ok = self._send_bytes(payload, f"identification({symbol})")
        if ok and settle_stop and motion is not None:
            motion.wait(POST_EMIT_HOLD_S)
        return ok

    @staticmethod
    def pack_map_matrix(matrix: Sequence[Sequence[str]]) -> Tuple[bytes, Tuple[int, int]]:
        """Encode 2D map matrix into Erebus header ('2i') + UTF-8 comma-separated payload."""
        rows = len(matrix)
        if rows == 0:
            raise ValueError("Map matrix cannot be empty.")
        cols = len(matrix[0])
        if cols == 0 or any(len(r) != cols for r in matrix):
            raise ValueError("Map matrix must be rectangular and non-empty.")
        flat_tokens = [str(cell) for row in matrix for cell in row]
        header = struct.pack("2i", rows, cols)
        body = ",".join(flat_tokens).encode("utf-8")
        return header + body, (rows, cols)

    def evaluate_map(self) -> bool:
        """Send 'M' packet instructing MainSupervisor to evaluate previously transmitted map_data."""
        return self._send_bytes(struct.pack("c", b"M"), "map_evaluate")

    def submit_map(self, matrix: Sequence[Sequence[str]], evaluate: bool = True) -> bool:
        """Transmit map matrix to supervisor and optionally trigger 'M' evaluation."""
        payload, shape = self.pack_map_matrix(matrix)
        if not self._send_bytes(payload, f"map_data{shape}"):
            return False
        if evaluate:
            return self.evaluate_map()
        return True
