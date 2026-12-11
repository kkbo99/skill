"""Control-host bindings for already initialized read-only interfaces (#37)."""
import math
import threading
import time

from dexdemo.adapters.o6 import O6SDKAdapter


def _result(reason=None, **data):
    return {"ok": reason is None, "reason_code": reason, "data": data}


def _check_request(robot_id, max_age_s):
    if robot_id != "right":
        return "unknown_robot"
    if (type(max_age_s) not in (float, int) or not 0 < max_age_s <= .5):
        return "invalid_request"
    return None


def _only_right(devices):
    (device,) = [item for item in devices if item.id == "right"]
    return device


def _six_bytes(raw):
    values = list(raw)
    if len(values) != 6 or any(type(v) is not int or not 0 <= v <= 255 for v in values):
        raise ValueError("invalid six-channel state")
    return values


class RuntimeReads:
    """Bind RobotClient.state and/or the public O6 SDK getters without opening either."""

    def __init__(self, *, client=None, o6_api=None, clock=time.monotonic):
        self._state = None if client is None else client.state
        self._o6 = None if o6_api is None else O6SDKAdapter(o6_api)
        self._clock = clock
        self._previous = None
        self._lock = threading.Lock()

    def read_robot_state(self, robot_id="right", max_age_s=.25):
        reason = _check_request(robot_id, max_age_s)
        if reason or self._state is None:
            return _result(reason or "communication_lost")
        with self._lock:
            previous, self._previous = self._previous, None
            start = self._clock()
            try:
                state = self._state()
            except Exception:
                # RPC exceptions and vendor exceptions can contain private host details.
                return _result("communication_lost")
            end = self._clock()
            try:
                if state.motion_latched:
                    return _result("safety_latched")
                hand = _only_right(state.hands)
                health = (state.arm_health, hand.health)
                if any(not item.ok or not 0 <= item.age_seconds <= max_age_s
                       or item.sampled_unix_ns <= 0 for item in health):
                    return _result("sensor_stale")
                age = max(item.age_seconds for item in health)
                if not 0 <= end - start <= max_age_s - age:
                    return _result("sensor_stale")
                raw = _six_bytes(hand.positions_raw)
                if any(_six_bytes(hand.fault_codes)):
                    return _result("device_fault")
                q = list(_only_right(state.arms).positions_deg)
                if len(q) != 7 or not all(map(math.isfinite, q)):
                    return _result("invalid_feedback")
                cycle, hand_stamp = state.ethercat_cycle, hand.health.sampled_unix_ns
                if cycle <= 0:
                    return _result("sensor_stale")
            except (ValueError, AttributeError, TypeError, OverflowError):
                return _result("invalid_feedback")
            # Baseline against a preceding valid poll from this same trusted client.
            self._previous = (start - age, cycle, hand_stamp)
            if (previous is None or not 0 <= end - previous[0] <= max_age_s
                    or cycle <= previous[1] or hand_stamp <= previous[2]):
                return _result("sensor_stale")
            return _result(robot_id=robot_id, arm_position_rad=[math.radians(v) for v in q],
                           hand_position_raw=raw, ethercat_cycle=cycle, device_stamp=None,
                           server_poll_unix_ns={"arm": state.arm_health.sampled_unix_ns,
                                                "hand": hand_stamp},
                           poll_age_upper_s=age + end - start,
                           client_received_monotonic_s=end, verification_level="read_only")

    def read_tactile(self, robot_id="right", max_age_s=.25):
        reason = _check_request(robot_id, max_age_s)
        if reason or self._o6 is None:
            return _result(reason or "communication_lost")
        try:
            frame = self._o6.read()
        except (ValueError, TypeError):
            return _result("invalid_feedback")
        except Exception:
            return _result("communication_lost")
        # The getter requests a refresh but returns the driver's cache, including
        # on a missing CAN reply. Changes and read completion are not frame IDs.
        rails = {finger: sum(v == 255 for row in matrix for v in row)
                 for finger, matrix in frame.tactile.items()}
        return _result("sensor_stale", raw_upper_rail_cells=rails, valid_for_contact=False,
                       contact="unknown", device_stamp=None, sdk_read_finished_monotonic_s=frame.received_at,
                       tactile_raw={finger: list(map(list, rows)) for finger, rows in frame.tactile.items()})


def request_control_stop(control, reason):
    """Internal stop via Control. The existing latch attests only to a stop request."""
    try:
        result = control.call("safe_stop", {"reason": reason})
    except Exception:
        return _result("communication_lost")
    latch = result.get("data", {}).get("latched")
    if not result.get("ok") or not latch:
        return _result("stop_unconfirmed")
    return _result(latched=latch, physical_stop_confirmed=None)


_offline = RuntimeReads()
TOOLS = {"read_robot_state": _offline.read_robot_state, "read_tactile": _offline.read_tactile}
