#!/usr/bin/env python3
"""OKTANT UAV task - Part 1.

Takeoff -> climb to ~5 m -> hover -> land, on ArduCopter SITL (Gazebo).
Talks to the vehicle over MAVLink using pymavlink.
"""
import argparse
import csv
import sys
import time

from pymavlink import mavutil


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--connection", default="udpin:127.0.0.1:14550",
                   help="MAVLink connection string")
    p.add_argument("--alt", type=float, default=5.0, help="target altitude (m)")
    p.add_argument("--hover", type=float, default=10.0, help="hover time (s)")
    p.add_argument("--log", default="flight_log.csv", help="CSV log file")
    return p.parse_args()


class Flight:
    def __init__(self, master, log_path):
        self.m = master
        self.t0 = time.time()
        self.max_alt = 0.0
        self.last_print = 0.0
        self.f = open(log_path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["time_s", "phase", "rel_alt_m"])

    def alt(self, phase):
        """Read relative altitude in metres and log it (None if no data)."""
        msg = self.m.recv_match(type="GLOBAL_POSITION_INT",
                                blocking=True, timeout=1)
        if msg is None:
            return None
        a = msg.relative_alt / 1000.0
        t = time.time() - self.t0
        self.max_alt = max(self.max_alt, a)
        self.w.writerow([round(t, 2), phase, round(a, 3)])
        if t - self.last_print >= 1.0:
            print(f"[{t:6.1f}s] {phase:6s} altitude = {a:5.2f} m")
            self.last_print = t
        return a

    def armed(self):
        self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        return bool(self.m.motors_armed())


def main():
    args = parse_args()
    print(f"Connecting to {args.connection} ...")
    master = mavutil.mavlink_connection(args.connection)
    master.wait_heartbeat(timeout=30)
    print(f"Heartbeat from system {master.target_system}")
    master.mav.request_data_stream_send(
        master.target_system, master.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_ALL, 4, 1)
    fl = Flight(master, args.log)

    master.set_mode("GUIDED")
    time.sleep(1)

    print("Arming ...")
    deadline = time.time() + 240
    while not fl.armed():
        if time.time() > deadline:
            sys.exit("ERROR: could not arm within 90 s (check pre-arm messages)")
        master.arducopter_arm()
        time.sleep(2)
    print("Armed.")

    print(f"Taking off to {args.alt} m ...")
    master.mav.command_long_send(
        master.target_system, master.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, args.alt)
    deadline = time.time() + 60
    while True:
        a = fl.alt("climb")
        if a is not None and a >= args.alt * 0.95:
            break
        if time.time() > deadline:
            sys.exit("ERROR: target altitude not reached within 60 s")

    print("Target altitude reached. Hovering ...")
    end = time.time() + args.hover
    while time.time() < end:
        fl.alt("hover")

    print("Landing ...")
    t_land = time.time()
    master.set_mode("LAND")
    for _ in range(20):
        hb = master.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        if hb is not None and master.flightmode == "LAND":
            print(f"LAND mode confirmed after {time.time() - t_land:.1f} s")
            break
    else:
        print("WARNING: LAND mode not confirmed")
    deadline = time.time() + 240
    while time.time() < deadline:
        a = fl.alt("land")
        if a is not None and a < 0.3 and not fl.armed():
            break

    fl.f.close()
    landed = a is not None and a < 0.3 and not fl.armed()
    print(f"Landed and disarmed: {landed}")
    ok = fl.max_alt >= args.alt * 0.9 and landed
    print(f"Max altitude: {fl.max_alt:.2f} m -> {'PASS' if ok else 'FAIL'}")
    print(f"Log saved to {args.log}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
