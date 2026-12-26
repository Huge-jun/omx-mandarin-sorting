"""Limit sort commands in raw motor ticks across ACT and IK."""

import math
import time


class MotorRateError(RuntimeError):
    """The command or motor feedback cannot be used by the rate gate."""


class MotorRateGate:
    MAX_INTERVAL_S = 0.1
    FEEDBACK_PERIOD_S = 0.1
    REPORT_PERIOD_S = 1.0

    def __init__(self, bus, log, *, normalized_rate=12.0, clock=time.monotonic, sleep=time.sleep):
        self.bus = bus
        self.log = log
        self.clock = clock
        self.sleep = sleep
        self.ranges = {
            name: (calibration.range_min, calibration.range_max)
            for name, calibration in bus.calibration.items()
        }
        self.scales = {name: 100 if name == "gripper" else 200 for name in self.ranges}
        self.offsets = {name: 0 if name == "gripper" else 100 for name in self.ranges}
        self.rates = {
            name: normalized_rate * (high - low) / self.scales[name]
            for name, (low, high) in self.ranges.items()
        }
        if not self.rates or any(not math.isfinite(rate) or rate <= 0 for rate in self.rates.values()):
            raise MotorRateError("Invalid motor calibration or command rate limit.")
        self.goals = {}

    def _validate_ticks(self, values):
        if not values:
            raise MotorRateError("Missing motor positions.")
        for name, ticks in values.items():
            if name not in self.ranges:
                raise MotorRateError(f"Unknown motor in rate gate: {name}.")
            low, high = self.ranges[name]
            if not math.isfinite(ticks) or not low <= ticks <= high or int(ticks) != ticks:
                raise MotorRateError(f"{name} position {ticks} is outside its calibrated tick range.")

    def _read_positions(self, register, motors=None):
        names = list(self.ranges if motors is None else motors)
        try:
            positions = self.bus.sync_read(register, motors=names, normalize=False)
        except (RuntimeError, ValueError, OSError) as error:
            raise MotorRateError(f"Could not read {register}: {error}") from error
        if positions.keys() != set(names):
            raise MotorRateError(f"Incomplete {register} feedback.")
        self._validate_ticks(positions)
        return positions

    def _write(self, goals):
        try:
            self.bus.sync_write("Goal_Position", goals, normalize=False)
        except (RuntimeError, ValueError, OSError) as error:
            raise MotorRateError(f"Could not send motor goals: {error}") from error

    def arm_at_current_pose(self):
        self.goals = {}
        measured = self._read_positions("Present_Position")
        try:
            torque = self.bus.sync_read("Torque_Enable", motors=list(self.ranges), normalize=False)
            if torque.keys() != measured.keys():
                raise MotorRateError("Incomplete torque feedback.")
            hold = {name: ticks for name, ticks in measured.items() if not torque[name]}
            if hold:
                self._write(hold)
                echoed = self._read_positions("Goal_Position")
                if any(abs(echoed[name] - ticks) > 1 for name, ticks in hold.items()):
                    raise MotorRateError("The motors did not accept the measured holding pose.")
                self.bus.enable_torque(list(hold))
        except MotorRateError:
            raise
        except (RuntimeError, ValueError, OSError) as error:
            raise MotorRateError(f"Could not establish motor holding goals: {error}") from error
        self.goals = self._read_positions("Goal_Position")
        self.feedback = self._read_positions("Present_Position")
        now = self.clock()
        self.sent_at = dict.fromkeys(self.goals, now)
        self.feedback_at = self.report_at = now
        self.limited = set()
        self.peak_command = dict.fromkeys(self.goals, 0.0)
        self.peak_feedback = dict.fromkeys(self.goals, 0.0)
        self.log({"event": "motor_rate_gate_armed", "initial_goal_ticks": self.goals.copy(),
                  "command_limit_ticks_s": self.rates})

    def normalized_target(self, name, value):
        if name not in self.ranges or not math.isfinite(value):
            raise MotorRateError(f"Invalid normalized motor target for {name}: {value}.")
        low, high = self.ranges[name]
        fraction = (value + self.offsets[name]) / self.scales[name]
        if not 0 <= fraction <= 1:
            raise MotorRateError(f"{name} normalized target {value} is out of range.")
        return round(low + fraction * (high - low))

    def step_normalized(self, goals):
        sent = self.step({name: self.normalized_target(name, value) for name, value in goals.items()})
        actual = {}
        for name, ticks in sent.items():
            low, high = self.ranges[name]
            actual[name] = (ticks - low) / (high - low) * self.scales[name] - self.offsets[name]
        return actual

    def step(self, requested):
        if not self.goals:
            raise MotorRateError("The motor rate gate has not read the starting goals.")
        self._validate_ticks(requested)
        now = self.clock()
        output = {}
        for name, target in requested.items():
            previous = self.goals[name]
            elapsed = max(0.0, now - self.sent_at[name])
            limit = math.floor(self.rates[name] * min(elapsed, self.MAX_INTERVAL_S))
            delta = max(-limit, min(limit, int(target) - previous))
            output[name] = previous + delta
            if output[name] != target:
                self.limited.add(name)
            if delta:
                self.peak_command[name] = max(self.peak_command[name], abs(delta) / elapsed)
            elif target == previous:
                self.sent_at[name] = now
        changed = {name: ticks for name, ticks in output.items() if ticks != self.goals[name]}
        if changed:
            self._write(changed)
            sent_at = self.clock()
            echoed = self._read_positions("Goal_Position", changed)
            if echoed != changed:
                raise MotorRateError(f"Motor goal readback mismatch: sent {changed}, read {echoed}.")
            self.goals.update(changed)
            self.sent_at.update(dict.fromkeys(changed, sent_at))
        self.sample_feedback()
        return output

    def sample_feedback(self):
        if self.clock() - self.feedback_at < self.FEEDBACK_PERIOD_S:
            return
        measured = self._read_positions("Present_Position")
        now = self.clock()
        elapsed = now - self.feedback_at
        for name, ticks in measured.items():
            rate = abs(ticks - self.feedback[name]) / elapsed
            self.peak_feedback[name] = max(self.peak_feedback[name], rate)
        self.feedback, self.feedback_at = measured, now
        if now - self.report_at >= self.REPORT_PERIOD_S:
            self.log({"event": "motor_rate", "limited_motors": sorted(self.limited),
                      "peak_command_ticks_s": {name: round(rate, 1) for name, rate in self.peak_command.items()},
                      "peak_measured_ticks_s": {name: round(rate, 1) for name, rate in self.peak_feedback.items()}})
            self.report_at = now
            self.limited.clear()
            self.peak_command = dict.fromkeys(self.goals, 0.0)
            self.peak_feedback = dict.fromkeys(self.goals, 0.0)

    def reach(self, target, *, timeout_s=10.0):
        deadline = self.clock() + timeout_s
        while self.clock() < deadline:
            if self.step(target) == target:
                return
            self.sleep(0.02)
        raise MotorRateError("Timed out sending a rate-limited motor goal.")
