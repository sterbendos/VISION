import os
import json
import threading
from typing import Any, Dict

class ConfigManager:
    def __init__(self, config_path: str):
        self.path = config_path
        self._config: Dict[str, Any] = {}
        self._last_write_time = 0.0
        self._mutex = threading.RLock()

    def load(self) -> None:
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Failed to open config file: {self.path}")
        with open(self.path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        with self._mutex:
            self._config = loaded
            self._last_write_time = os.path.getmtime(self.path)

    def reload_if_changed(self) -> bool:
        if not os.path.exists(self.path):
            return False
        current_mtime = os.path.getmtime(self.path)
        with self._mutex:
            if current_mtime == self._last_write_time:
                return False
        self.load()
        return True

    def snapshot(self) -> Dict[str, Any]:
        with self._mutex:
            return json.loads(json.dumps(self._config))

    def value_or(self, dotted_key: str, fallback: Any) -> Any:
        with self._mutex:
            node = self._config
            tokens = dotted_key.split(".")
            for token in tokens:
                if isinstance(node, dict) and token in node:
                    node = node[token]
                else:
                    return fallback
            if node is None:
                return fallback
            # Cast to the type of fallback if possible to maintain type safety
            if fallback is not None:
                try:
                    fallback_type = type(fallback)
                    # Handle boolean conversion correctly from strings if any
                    if fallback_type is bool and isinstance(node, str):
                        return node.lower() in ("true", "1", "yes")
                    return fallback_type(node)
                except (ValueError, TypeError):
                    return fallback
            return node
