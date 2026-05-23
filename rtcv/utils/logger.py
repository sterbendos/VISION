import threading
from datetime import datetime
from enum import IntEnum

class LogLevel(IntEnum):
    Debug = 0
    Info = 1
    Warning = 2
    Error = 3

class Logger:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._level = LogLevel.Info
                cls._instance._mutex = threading.Lock()
            return cls._instance

    @classmethod
    def instance(cls):
        return cls()

    def set_level(self, level: LogLevel):
        self._level = level

    def log(self, level: LogLevel, message: str):
        if int(level) < int(self._level):
            return
        
        level_names = {
            LogLevel.Debug: "DEBUG",
            LogLevel.Info: "INFO",
            LogLevel.Warning: "WARN",
            LogLevel.Error: "ERROR"
        }
        name = level_names.get(level, "INFO")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        with self._mutex:
            print(f"{now_str} [{name}] {message}")
