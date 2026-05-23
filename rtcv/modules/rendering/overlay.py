import threading
import time
from rtcv.utils.logger import Logger, LogLevel

try:
    import tkinter as tk
except ImportError:
    tk = None

class FOVOverlay:
    def __init__(self, fov_radius: float):
        self.fov_radius = fov_radius
        self.cx = None
        self.cy = None
        self.root = None
        self.canvas = None
        self.thread = None
        self.running = False

    def start(self):
        if tk is None:
            Logger.instance().log(LogLevel.Warning, "Tkinter not available. Screen overlay disabled.")
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.root = tk.Tk()
            # Remove window decorations (borderless)
            self.root.overrideredirect(True)
            # Always on top
            self.root.wm_attributes("-topmost", True)
            
            # Get screen dimensions
            screen_w = self.root.winfo_screenwidth()
            screen_h = self.root.winfo_screenheight()
            
            # Geometry matching the screen size
            self.root.geometry(f"{screen_w}x{screen_h}+0+0")
            
            # Use black as the transparent/chroma key color
            # This makes all black parts of the canvas completely transparent AND click-through on Windows.
            self.root.wm_attributes("-transparentcolor", "black")
            
            # Black background canvas
            self.canvas = tk.Canvas(self.root, width=screen_w, height=screen_h, bg="black", highlightthickness=0)
            self.canvas.pack(fill="both", expand=True)
            
            # Draw initial FOV circle
            self.update_fov(self.fov_radius)
            
            # Run Tkinter loop
            self.root.mainloop()
        except Exception as e:
            Logger.instance().log(LogLevel.Error, f"Failed running FOV overlay window: {e}")

    def update_fov(self, new_radius: float, cx: int = None, cy: int = None):
        self.fov_radius = new_radius
        if cx is not None:
            self.cx = cx
        if cy is not None:
            self.cy = cy
        if not self.running or not self.root or not self.canvas:
            return
        
        try:
            self.root.after(0, self._draw_circle)
        except Exception:
            pass

    def _draw_circle(self):
        if not self.canvas or not self.root:
            return
        
        try:
            self.canvas.delete("all")
            
            screen_w = self.root.winfo_screenwidth()
            screen_h = self.root.winfo_screenheight()
            cx = self.cx if self.cx is not None else screen_w // 2
            cy = self.cy if self.cy is not None else screen_h // 2
            r = int(self.fov_radius)
            
            if r > 0:
                # Draw the circle outline in bright yellow-green (#00FF00) so it's visible on the screen
                self.canvas.create_oval(
                    cx - r, cy - r, cx + r, cy + r,
                    outline="#00FF00", width=1.5
                )
                
                # Draw a tiny dot at the exact center (crosshair reference)
                self.canvas.create_oval(
                    cx - 2, cy - 2, cx + 2, cy + 2,
                    fill="#00FF00", outline="#00FF00"
                )
        except Exception:
            pass

    def stop(self):
        self.running = False
        if self.root:
            try:
                self.root.after(0, self.root.destroy)
            except Exception:
                pass
