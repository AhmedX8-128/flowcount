"""Local desktop counter. Only the selected source is read."""

import os
import tkinter as tk
import webbrowser
from queue import Empty, Queue
from threading import Event, Thread
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from counting import Line
from engine import capture, kind, process, source_key
from journal import export, last_count
from tracking import ROOT
from weights import verified

BG, PANEL, TEXT, GREEN = "#101820", "#1c2934", "#f2f6fa", "#76ecc3"


class Dashboard:
    def __init__(self, root):
        self.root = root
        root.title("FlowCount  /  People In & Out")
        root.configure(bg=BG)
        root.geometry("1140x760")
        root.minsize(940, 620)
        self.points = []
        self.image = self.source = None
        self.running = False
        self.stop = Event()
        self.queue = Queue(maxsize=2)
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=18, pady=14)
        tk.Label(
            bar, text="FlowCount", fg=TEXT, bg=BG, font=("Segoe UI", 18, "bold")
        ).pack(side="left")
        self.controls = []
        self.last_report = None

        def button(label, command):
            b = ttk.Button(bar, text=label, command=command)
            b.pack(side="left", padx=(12, 0))
            self.controls.append(b)

        button("Open video", self.choose)
        button("Camera 0", lambda: self.open(0))
        button("Reset line", self.reset)
        self.method = ttk.Combobox(
            bar, values=("bytetrack", "botsort"), state="readonly", width=11
        )
        self.method.current(0)
        self.method.pack(side="left", padx=12)
        self.start_button = ttk.Button(bar, text="Start", command=self.start)
        self.start_button.pack(side="left")
        tools = tk.Frame(root, bg=BG)
        tools.pack(fill="x", padx=18, pady=(0, 12))
        self.weights = ttk.Combobox(
            tools, values=("yolo11n", "yolo11s"), state="readonly", width=12
        )
        self.weights.current(0)
        self.weights.pack(side="left")
        for title, action in [
            ("RTSP", self.network),
            ("Restore last count", self.restore),
            ("Export Excel", self.report),
            ("Session report", self.show_report),
        ]:
            btn = ttk.Button(tools, text=title, command=action)
            btn.pack(side="left", padx=8)
            self.controls.append(btn)
        stats = tk.Frame(root, bg=PANEL)
        stats.pack(fill="x", padx=18)
        self.values = {}
        for key in ("IN", "OUT", "NET", "INSIDE"):
            label = tk.Label(
                stats,
                text=key + "   —",
                bg=PANEL,
                fg={"IN": GREEN, "OUT": "#ffaf85", "INSIDE": "#8ed7ff"}.get(key, TEXT),
                font=("Segoe UI", 14, "bold"),
                pady=14,
            )
            label.pack(side="left", expand=True)
            self.values[key] = label
        tk.Label(stats, text="Initial count", bg=PANEL, fg=TEXT).pack(side="left")
        self.initial = ttk.Entry(stats, width=7)
        self.initial.pack(side="left", padx=12)
        self.status = tk.StringVar(
            value="Open a video or select a camera. Leave the initial count blank if unknown."
        )
        tk.Label(root, textvariable=self.status, bg=BG, fg=TEXT, pady=12).pack(
            side="bottom"
        )
        self.view = tk.Canvas(
            root, bg="#091017", highlightthickness=0, cursor="crosshair"
        )
        self.view.pack(fill="both", expand=True, padx=18, pady=(14, 0))
        self.view.bind("<Button-1>", self.click)
        self.view.bind("<Configure>", lambda e: self.draw())
        self.closing = False
        root.protocol("WM_DELETE_WINDOW", self.close)

    def network(self):
        address = os.getenv("INOUT_RTSP", "").strip()
        if kind(address) != "rtsp":
            return self.status.set("Set INOUT_RTSP to the camera URL before launching.")
        self.open(address)

    def restore(self):
        if self.source is None or kind(self.source) == "file":
            return self.status.set("Select a camera or RTSP first.")
        value = last_count(source_key(self.source))
        if value is None:
            return self.status.set("No saved starting balance for this source.")
        if messagebox.askyesno(
            "Verify occupancy",
            f"Use {value} from the last {kind(self.source)} run? Check for missed crossings or a changed camera.",
        ):
            self.initial.delete(0, "end")
            self.initial.insert(0, str(value))

    def show_report(self):
        if self.last_report and self.last_report.is_file():
            webbrowser.open(self.last_report.resolve().as_uri())
        else:
            self.status.set("Finish a session to view its local report.")

    def report(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")]
        )
        if path:
            try:
                export(path)
                self.status.set("Excel report saved.")
            except Exception as error:
                messagebox.showerror("Export failed", str(error))

    def choose(self):
        path = filedialog.askopenfilename(initialdir=ROOT / "data/videos")
        if path:
            self.open(path)

    def open(self, source):
        video = capture(source)
        ok, image = video.read()
        fps = video.get(cv2.CAP_PROP_FPS)
        video.release()
        if not ok or (kind(source) == "file" and not fps > 0):
            return messagebox.showerror(
                "Source unavailable", "Check the file or camera permissions."
            )
        self.initial.delete(0, "end")
        self.source, self.image = source, image
        self.fps = 1000 if kind(source) != "file" else fps
        self.reset()

    def reset(self):
        self.last_report = None
        self.points.clear()
        for name, label in self.values.items():
            label.config(text=name + "   —")
        self.status.set("Click two line endpoints, then click on the IN side.")
        self.draw()

    def draw(self):
        if self.image is None:
            return
        w, h = self.view.winfo_width(), self.view.winfo_height()
        height, width = self.image.shape[:2]
        self.scale = min(w / width, h / height)
        size = max(1, round(width * self.scale)), max(1, round(height * self.scale))
        self.x0, self.y0 = (w - size[0]) // 2, (h - size[1]) // 2
        rgb = cv2.cvtColor(cv2.resize(self.image, size), cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.view.delete("all")
        self.view.create_image(self.x0, self.y0, anchor="nw", image=self.photo)
        pts = [
            (self.x0 + x * self.scale, self.y0 + y * self.scale) for x, y in self.points
        ]
        if len(pts) >= 2:
            self.view.create_line(*pts[0], *pts[1], fill="#ffce57", width=3)
        for x, y in pts:
            self.view.create_oval(x - 5, y - 5, x + 5, y + 5, fill="#ffce57")
        if len(pts) == 3:
            self.view.create_text(
                x, y - 16, text="IN", fill=GREEN, font=("Segoe UI", 14, "bold")
            )

    def click(self, event):
        if self.running or self.image is None or len(self.points) == 3:
            return
        x, y = (
            round((event.x - self.x0) / self.scale),
            round((event.y - self.y0) / self.scale),
        )
        h, w = self.image.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            self.points.append((x, y))
            self.status.set(
                [
                    "",
                    "Select the second endpoint.",
                    "Click on the IN side.",
                    "Ready. Press Start.",
                ][len(self.points)]
            )
            self.draw()

    def start(self):
        if self.running:
            self.stop.set()
            self.status.set("Stopping and saving events…")
            return
        if len(self.points) != 3:
            return self.status.set(
                "Select a source, two endpoints and the IN side first."
            )
        h, w = self.image.shape[:2]
        try:
            gate = Line(*self.points, w, h, self.fps)
            verified(self.weights.get())
            raw = self.initial.get().strip()
            self.base = int(raw) if raw else None
            if self.base is not None and self.base < 0:
                raise ValueError("Initial count cannot be negative.")
        except FileNotFoundError as error:
            return self.status.set(str(error))
        except ValueError as error:
            return self.status.set(str(error) + "  Check the count or reset the line.")
        self.stop.clear()
        self.running = True
        for widget in [*self.controls, self.method, self.weights, self.initial]:
            widget.config(state="disabled")
        self.start_button.config(text="Stop")
        self.status.set("Loading YOLO…")
        Thread(
            target=self.worker,
            args=(gate, self.method.get(), self.weights.get()),
            daemon=True,
        ).start()
        self.root.after(30, self.poll)

    def worker(self, gate, method, weights):
        try:
            path = process(
                self.source,
                gate,
                method,
                lambda *args: self.queue.put(args),
                self.stop,
                self.base,
                weights,
            )
            self.last_report = path / "report.html"
            self.queue.put((f"Saved   outputs/runs/{path.name}/events.csv",))
        except Exception as error:
            self.queue.put(
                (
                    str(error)
                    if kind(self.source) != "rtsp"
                    else "Stream failed. Check connection, model and source settings.",
                )
            )

    def poll(self):
        try:
            item = self.queue.get_nowait()
            if len(item) == 1:
                self.running = False
                if self.closing:
                    return self.root.destroy()
                self.status.set(item[0])
                for widget in [*self.controls, self.initial]:
                    widget.config(state="normal")
                self.weights.config(state="readonly")
                self.method.config(state="readonly")
                self.start_button.config(text="Start")
                return
            self.image, counts, seconds, fps, gaps = item
            net = counts["IN"] - counts["OUT"]
            inside = "—" if self.base is None else self.base + net
            for key, value in zip(
                self.values, (counts["IN"], counts["OUT"], net, inside)
            ):
                self.values[key].config(text=f"{key}   {value}")
            warning = (
                "Check occupancy" if gaps or (inside != "—" and inside < 0) else ""
            )
            self.status.set(
                f"{seconds:.2f} s    •    {fps:.1f} FPS    •    Gaps {gaps}    {warning}"
            )
            self.draw()
        except Empty:
            pass
        self.root.after(15, self.poll)

    def close(self):
        if self.running:
            self.closing = True
            self.stop.set()
        else:
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()
