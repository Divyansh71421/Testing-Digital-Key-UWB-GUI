# uwb_digital_key.py
# Single-file PySide6 GUI for UWB Digital Key range study
# - 6 anchors around a vehicle
# - Simulation mode
# - Trilateration (least squares)
# - Unlock FSM (Approaching / Near door / Inside -> LOCK/UNLOCK)
# - CSV import/export and hooks for serial/websocket
#
# Requirements: PySide6, numpy. Optional: pyserial, websockets

import sys
import math
import csv
import json
import time
import random
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Dict

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

# Optional imports (if you plan to use them)
try:
    import serial  # pyserial
except Exception:
    serial = None

try:
    import websockets
    import asyncio
except Exception:
    websockets = None
    asyncio = None

# ---------------------------
# Data models
# ---------------------------
@dataclass
class Anchor:
    id: str
    x: float
    y: float
    desc: str = ""

@dataclass
class Measurement:
    timestamp: float
    anchorId: str
    anchorX: float
    anchorY: float
    distance: float
    rssi: Optional[float] = None
    tof: Optional[float] = None

# ---------------------------
# Trilateration helper
# ---------------------------
def trilateration_least_squares(samples: List[Measurement]) -> Optional[np.ndarray]:
    """
    Linearized least-squares trilateration.
    samples: list of Measurement with anchorX, anchorY, distance
    Returns: np.array([x, y]) or None
    """
    if len(samples) < 3:
        return None
    pts = samples[:6]  # up to 6
    # Use first as reference
    x0, y0, r0 = pts[0].anchorX, pts[0].anchorY, pts[0].distance
    A = []
    b = []
    for p in pts[1:]:
        xi, yi, ri = p.anchorX, p.anchorY, p.distance
        A.append([2 * (xi - x0), 2 * (yi - y0)])
        b.append(r0 * r0 - ri * ri + xi * xi - x0 * x0 + yi * yi - y0 * y0)
    A = np.array(A)        # (n-1, 2)
    b = np.array(b)        # (n-1,)
    # Solve A x = b in least squares
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        return sol.reshape((2,))
    except Exception:
        return None

# ---------------------------
# Unlock state machine
# ---------------------------
class UnlockFSM:
    # states: LOCKED, UNLOCK_REQUEST, UNLOCKED
    def __init__(self):
        self.state = "LOCKED"
        self.approach = "OUTSIDE"  # OUTSIDE, APPROACHING, NEAR_DOOR, INSIDE
        self._unlock_timer = None

    def update(self, tag_pos, driver_anchor: Anchor):
        # Determine approach by distance to driver anchor
        if tag_pos is None:
            self.approach = "OUTSIDE"
            self._set_locked()
            return

        dx = tag_pos[0] - driver_anchor.x
        dy = tag_pos[1] - driver_anchor.y
        d = math.hypot(dx, dy)

        if d < 0.6:
            self.approach = "INSIDE"
        elif d < 1.2:
            self.approach = "NEAR_DOOR"
        elif d < 3.0:
            self.approach = "APPROACHING"
        else:
            self.approach = "OUTSIDE"

        # Simple FSM:
        if self.approach in ("NEAR_DOOR", "INSIDE"):
            if self.state != "UNLOCKED":
                self.state = "UNLOCK_REQUEST"
                # auto-approve after 900ms
                if self._unlock_timer:
                    self._unlock_timer.cancel()
                self._unlock_timer = threading.Timer(0.9, self._do_unlock)
                self._unlock_timer.start()
        else:
            self._set_locked()

    def _do_unlock(self):
        self.state = "UNLOCKED"

    def _set_locked(self):
        if self._unlock_timer:
            self._unlock_timer.cancel()
            self._unlock_timer = None
        self.state = "LOCKED"

# ---------------------------
# Main GUI
# ---------------------------
class UwbGui(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("UWB Digital Key — PySide6")
        self.resize(1100, 700)

        # Vehicle & anchors (option 4: reasonable defaults)
        car_length = 4.5
        car_width = 1.8
        self.anchors: List[Anchor] = [
            Anchor("A1", -car_length/2 - 0.2,  car_width/2 + 0.4, "Front-Left"),
            Anchor("A2",  car_length/2 + 0.2,  car_width/2 + 0.4, "Front-Right"),
            Anchor("A3",  car_length/2 + 0.2, -car_width/2 - 0.4, "Rear-Right"),
            Anchor("A4", -car_length/2 - 0.2, -car_width/2 - 0.4, "Rear-Left"),
            Anchor("A5", 0.3,  0.25, "Dashboard"),
            Anchor("A6", -0.3, -0.25, "Rear Cabin"),
        ]

        self.measurements: List[Measurement] = []  # newest first
        self.tag_estimate: Optional[np.ndarray] = None
        self.used_anchors: List[str] = []
        self.sim_running = False
        self.sim_timer: Optional[QtCore.QTimer] = None
        self.fsm = UnlockFSM()

        # UI layout
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        # Left controls & anchor dashboard
        left = QtWidgets.QVBoxLayout()
        layout.addLayout(left, 2)

        # Buttons
        btn_row = QtWidgets.QHBoxLayout()
        self.btn_sim = QtWidgets.QPushButton("Start Sim")
        self.btn_sim.clicked.connect(self.toggle_sim)
        btn_row.addWidget(self.btn_sim)
        btn_row.addWidget(QtWidgets.QPushButton("Take Sweep", clicked=self.take_sweep))
        btn_row.addWidget(QtWidgets.QPushButton("Export CSV", clicked=self.export_csv))
        left.addLayout(btn_row)

        # Import
        h = QtWidgets.QHBoxLayout()
        self.btn_import = QtWidgets.QPushButton("Import CSV")
        self.btn_import.clicked.connect(self.import_csv_dialog)
        h.addWidget(self.btn_import)
        left.addLayout(h)

        # WebSocket / Serial placeholders
        left.addWidget(QtWidgets.QLabel("WebSocket / Serial: (placeholders)"))
        self.ws_input = QtWidgets.QLineEdit("ws://localhost:8080")
        attach_ws_btn = QtWidgets.QPushButton("Attach WS", clicked=self.attach_ws_placeholder)
        left.addWidget(self.ws_input)
        left.addWidget(attach_ws_btn)

        # Anchor status list
        left.addWidget(QtWidgets.QLabel("Anchors"))
        self.anchor_list = QtWidgets.QListWidget()
        left.addWidget(self.anchor_list)
        left.setStretchFactor(self.anchor_list, 1)
        self.update_anchor_list()

        # Unlock state display
        left.addWidget(QtWidgets.QLabel("Unlock State"))
        self.lbl_approach = QtWidgets.QLabel("Approach: OUTSIDE")
        self.lbl_unlock = QtWidgets.QLabel("LOCKED")
        font_big = QtGui.QFont(); font_big.setPointSize(14); font_big.setBold(True)
        self.lbl_unlock.setFont(font_big)
        left.addWidget(self.lbl_approach)
        left.addWidget(self.lbl_unlock)

        # Middle: visualization canvas
        canvas_vbox = QtWidgets.QVBoxLayout()
        layout.addLayout(canvas_vbox, 5)
        self.canvas = MapCanvas(self)
        canvas_vbox.addWidget(self.canvas)
        # stats under canvas
        stats_grid = QtWidgets.QHBoxLayout()
        self.lbl_x = QtWidgets.QLabel("X: —")
        self.lbl_y = QtWidgets.QLabel("Y: —")
        self.lbl_used = QtWidgets.QLabel("Used: —")
        stats_grid.addWidget(self.lbl_x)
        stats_grid.addWidget(self.lbl_y)
        stats_grid.addWidget(self.lbl_used)
        canvas_vbox.addLayout(stats_grid)

        # Right: measurements table
        right = QtWidgets.QVBoxLayout()
        layout.addLayout(right, 3)
        right.addWidget(QtWidgets.QLabel("Recent Measurements"))
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Time", "Anchor", "Dist (m)", "RSSI"])
        self.table.horizontalHeader().setStretchLastSection(True)
        right.addWidget(self.table)
        right.setStretchFactor(self.table, 1)

        # bottom controls
        bottom_row = QtWidgets.QHBoxLayout()
        right.addLayout(bottom_row)
        bottom_row.addWidget(QtWidgets.QPushButton("Clear", clicked=lambda: self.clear_measurements()))
        bottom_row.addWidget(QtWidgets.QPushButton("Keep 100", clicked=lambda: self.keep_n(100)))

        # periodic estimator timer
        self.estimate_timer = QtCore.QTimer(self)
        self.estimate_timer.setInterval(300)
        self.estimate_timer.timeout.connect(self.estimate_position)
        self.estimate_timer.start()

        # UI update timer (repaint)
        self.ui_timer = QtCore.QTimer(self)
        self.ui_timer.setInterval(100)
        self.ui_timer.timeout.connect(self.ui_update)
        self.ui_timer.start()

        # internal sim variables
        self._sim_t = 0.0

    # ---------------------------
    # Measurement API
    # ---------------------------
    def add_measurement(self, anchorId: str, distance: float, rssi: Optional[float] = None, tof: Optional[float] = None, ts: Optional[float] = None):
        ts = ts or time.time()
        anchor = next((a for a in self.anchors if a.id == anchorId), None)
        ax = anchor.x if anchor else 0.0
        ay = anchor.y if anchor else 0.0
        m = Measurement(timestamp=ts, anchorId=anchorId, anchorX=ax, anchorY=ay, distance=distance, rssi=rssi, tof=tof)
        # newest first
        self.measurements.insert(0, m)
        if len(self.measurements) > 3000:
            self.measurements = self.measurements[:3000]
        # immediate UI refresh
        self.update_measurement_table()
        self.update_anchor_list()
        # note: position estimation runs periodically via timer

    def update_anchor_list(self):
        self.anchor_list.clear()
        latest = {a.id: next((m for m in self.measurements if m.anchorId == a.id), None) for a in self.anchors}
        for a in self.anchors:
            s = latest.get(a.id)
            if s:
                in_range = s.distance < 5.0
                quality = "N/A" if s.rssi is None else ("Good" if s.rssi > -60 else "Fair" if s.rssi > -75 else "Weak")
                text = f"{a.id} ({a.desc}) — {s.distance:.2f} m | {quality}"
            else:
                text = f"{a.id} ({a.desc}) — No Data"
            self.anchor_list.addItem(text)

    def update_measurement_table(self):
        self.table.setRowCount(len(self.measurements))
        for i, m in enumerate(self.measurements[:500]):  # show recent 500
            t = time.strftime("%H:%M:%S", time.localtime(m.timestamp))
            self.table.setItem(i, 0, QtWidgets.QTableWidgetItem(t))
            self.table.setItem(i, 1, QtWidgets.QTableWidgetItem(m.anchorId))
            self.table.setItem(i, 2, QtWidgets.QTableWidgetItem(f"{m.distance:.2f}"))
            self.table.setItem(i, 3, QtWidgets.QTableWidgetItem("" if m.rssi is None else f"{m.rssi:.1f}"))

    # ---------------------------
    # Estimation and FSM
    # ---------------------------
    def estimate_position(self):
        # latest per anchor: newest measurement for each anchor
        latest = []
        seen = set()
        for m in self.measurements:
            if m.anchorId not in seen:
                latest.append(m)
                seen.add(m.anchorId)
            if len(seen) == len(self.anchors):
                break
        if len(latest) >= 3:
            est = trilateration_least_squares(latest)
            if est is not None:
                self.tag_estimate = est
                self.used_anchors = [m.anchorId for m in latest[:6]]
            else:
                self.tag_estimate = None
                
                self.used_anchors = []
        else:
            self.tag_estimate = None
            self.used_anchors = []

        # update FSM (driver anchor = first anchor A1)
        driver_anchor = self.anchors[0]
        tagpos = tuple(self.tag_estimate) if self.tag_estimate is not None else None
        self.fsm.update(tagpos, driver_anchor)

    # ---------------------------
    # UI update
    # ---------------------------
    def ui_update(self):
        # update labels
        if self.tag_estimate is not None:
            self.lbl_x.setText(f"X: {self.tag_estimate[0]:.2f} m")
            self.lbl_y.setText(f"Y: {self.tag_estimate[1]:.2f} m")
            self.lbl_used.setText("Used: " + ", ".join(self.used_anchors))
        else:
            self.lbl_x.setText("X: —")
            self.lbl_y.setText("Y: —")
            self.lbl_used.setText("Used: —")
        self.lbl_approach.setText(f"Approach: {self.fsm.approach}")
        self.lbl_unlock.setText(self.fsm.state)
        # repaint map
        self.canvas.update()

    # ---------------------------
    # Simulation
    # ---------------------------
    def toggle_sim(self):
        if self.sim_running:
            self.sim_running = False
            self.btn_sim.setText("Start Sim")
            if self.sim_timer:
                self.sim_timer.stop()
                self.sim_timer = None
        else:
            self.sim_running = True
            self.btn_sim.setText("Stop Sim")
            self._sim_t = 0.0
            self.sim_timer = QtCore.QTimer(self)
            self.sim_timer.setInterval(350)
            self.sim_timer.timeout.connect(self._sim_step)
            self.sim_timer.start()

    def _sim_step(self):
        self._sim_t += 0.18
        r = max(1.2, 2.6 + math.sin(self._sim_t) * 1.2)
        theta = self._sim_t
        tagPos = (math.cos(theta) * r, math.sin(theta) * r)
        # take sweep
        for a in self.anchors:
            trueD = math.hypot(tagPos[0] - a.x, tagPos[1] - a.y)
            noisy = max(0.02, trueD + (random.random() - 0.5) * 0.08 * trueD)
            rssi = -20 - 20 * math.log10(noisy + 0.01) + (random.random() - 0.5) * 2
            self.add_measurement(a.id, noisy, rssi)

    def take_sweep(self):
        # test sweep near front right
        tagPos = (1.2, 0.6)
        for a in self.anchors:
            trueD = math.hypot(tagPos[0] - a.x, tagPos[1] - a.y)
            noisy = max(0.02, trueD + (random.random() - 0.5) * 0.04 * trueD)
            rssi = -20 - 20 * math.log10(noisy + 0.01)
            self.add_measurement(a.id, noisy, rssi)

    # ---------------------------
    # CSV import/export
    # ---------------------------
    def export_csv(self):
        if not self.measurements:
            QtWidgets.QMessageBox.information(self, "Export", "No measurements to export")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save CSV", "uwb_measurements.csv", "CSV Files (*.csv)")
        if not path:
            return
        keys = ['timestamp','anchorId','anchorX','anchorY','distance','rssi','tof']
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(keys)
            for m in self.measurements:
                row = [m.timestamp, m.anchorId, m.anchorX, m.anchorY, m.distance, m.rssi if m.rssi is not None else "", m.tof if m.tof is not None else ""]
                w.writerow(row)
        QtWidgets.QMessageBox.information(self, "Export", f"Saved {len(self.measurements)} rows to {path}")

    def import_csv_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open CSV", "", "CSV Files (*.csv)")
        if not path:
            return
        try:
            with open(path, 'r') as f:
                rdr = csv.DictReader(f)
                parsed = []
                for r in rdr:
                    try:
                        ts = float(r.get('timestamp') or time.time())
                        anchorId = r.get('anchorId') or r.get('anchor') or ''
                        ax = float(r.get('anchorX') or 0.0)
                        ay = float(r.get('anchorY') or 0.0)
                        distv = float(r.get('distance') or 0.0)
                        rssi = float(r.get('rssi')) if r.get('rssi') else None
                        parsed.append(Measurement(ts, anchorId, ax, ay, distv, rssi))
                    except Exception:
                        continue
                # prepend parsed (they will be considered newest)
                self.measurements = parsed[::-1] + self.measurements
                self.update_measurement_table()
                self.update_anchor_list()
                QtWidgets.QMessageBox.information(self, "Import CSV", f"Imported {len(parsed)} rows")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Import CSV", f"Failed: {e}")

    # ---------------------------
    # Helpers
    # ---------------------------
    def clear_measurements(self):
        self.measurements = []
        self.update_measurement_table()
        self.update_anchor_list()

    def keep_n(self, n: int):
        self.measurements = self.measurements[:n]
        self.update_measurement_table()
        self.update_anchor_list()

    # ---------------------------
    # WebSocket / Serial placeholders
    # ---------------------------
    def attach_ws_placeholder(self):
        QtWidgets.QMessageBox.information(self, "WebSocket", "This is a placeholder. Implement your WebSocket or serial thread to call add_measurement(anchorId, distance, rssi).")

# ---------------------------
# MapCanvas (paintEvent)
# ---------------------------
class MapCanvas(QtWidgets.QWidget):
    def __init__(self, parent: UwbGui):
        super().__init__()
        self.parent = parent
        self.setMinimumHeight(420)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def paintEvent(self, event):
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = self.rect()
        w, h = rect.width(), rect.height()
        # choose scale to fit vehicle footprint + margin
        margin = 30
        world_w = 4.5 + 2.5*2  # matches earlier defaults (approx)
        world_h = 1.8 + 2.5*2
        scale = min((w-2*margin)/world_w, (h-2*margin)/world_h)
        ox = w/2
        oy = h/2

        def tx(wx):  # world x to screen
            return ox + wx * scale
        def ty(wy):
            return oy - wy * scale

        # background
        qp.fillRect(rect, QtGui.QColor("#fafafa"))

        # draw grid
        qp.setPen(QtGui.QPen(QtGui.QColor("#eee"), 1))
        step = 0.5
        xmin = -world_w/2
        xmax = world_w/2
        ymin = -world_h/2
        ymax = world_h/2
        x = xmin
        while x <= xmax+1e-9:
            qp.drawLine(int(tx(x)), int(ty(ymin)), int(tx(x)), int(ty(ymax)))
            x += step
        y = ymin
        while y <= ymax+1e-9:
            qp.drawLine(int(tx(xmin)), int(ty(y)), int(tx(xmax)), int(ty(y)))
            y += step

        # draw vehicle rectangle
        car_len = 4.5
        car_w = 1.8
        qp.setBrush(QtGui.QColor(17,24,39, int(255*0.06)))
        qp.setPen(QtGui.QPen(QtGui.QColor(0,0,0,30), 1))
        rect_x = tx(-car_len/2)
        rect_y = ty(car_w/2)
        rect_w = car_len * scale
        rect_h = car_w * scale
        qp.drawRoundedRect(rect_x, rect_y, rect_w, rect_h, 6, 6)
        qp.setPen(QtGui.QPen(QtGui.QColor("#999"), 1))
        qp.drawText(int(tx(0)), int(ty(car_w/2) - 12), "Vehicle")

        # draw anchors
        for a in self.parent.anchors:
            sx = tx(a.x)
            sy = ty(a.y)
            qp.setBrush(QtGui.QColor("#2563eb"))
            qp.setPen(QtGui.QPen(QtGui.QColor("#2563eb"), 1))
            qp.drawEllipse(int(sx-6), int(sy-6), 12, 12)
            qp.setPen(QtGui.QPen(QtGui.QColor("#222"), 1))
            qp.drawText(int(sx+8), int(sy+4), f"{a.id}")

        # draw measured circles (most recent per anchor)
        drawn = 0
        seen = set()
        for m in self.parent.measurements:
            if m.anchorId in seen: 
                continue
            seen.add(m.anchorId)
            ax = tx(m.anchorX)
            ay = ty(m.anchorY)
            r_px = m.distance * scale
            color = QtGui.QColor(37,99,235, int(255*0.08))
            qp.setBrush(color)
            qp.setPen(QtGui.QPen(QtGui.QColor(37,99,235), 1, QtCore.Qt.DashLine))
            qp.drawEllipse(int(ax - r_px), int(ay - r_px), int(2*r_px), int(2*r_px))
            drawn += 1
            if drawn >= 6:
                break

        # draw tag estimate
        if self.parent.tag_estimate is not None:
            tx_x = tx(self.parent.tag_estimate[0])
            ty_y = ty(self.parent.tag_estimate[1])
            qp.setBrush(QtGui.QColor("#ef4444"))
            qp.setPen(QtGui.QPen(QtGui.QColor("#ef4444"), 1))
            qp.drawEllipse(int(tx_x-6), int(ty_y-6), 12, 12)
            qp.drawText(int(tx_x+8), int(ty_y+4), "Phone")
            # draw lines to used anchors
            qp.setPen(QtGui.QPen(QtGui.QColor("#888"), 1, QtCore.Qt.DashLine))
            for aid in self.parent.used_anchors:
                a = next((aa for aa in self.parent.anchors if aa.id == aid), None)
                if not a: continue
                ax = tx(a.x); ay = ty(a.y)
                qp.drawLine(int(ax), int(ay), int(tx_x), int(ty_y))

# ---------------------------
# Entry point
# ---------------------------
def main():
    app = QtWidgets.QApplication(sys.argv)
    gui = UwbGui()
    gui.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
