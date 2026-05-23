from abc import ABC, abstractmethod
from typing import List, Tuple
from rtcv.core.types import FramePacket, Detection, TrackState, Prediction, PipelineOutput, TelemetrySnapshot

class IFrameSource(ABC):
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def open(self) -> bool:
        pass

    @abstractmethod
    def read(self, frame: FramePacket) -> bool:
        pass

    @abstractmethod
    def close(self) -> None:
        pass

class IDetector(ABC):
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def detect(self, frame: FramePacket) -> List[Detection]:
        pass

class ITracker(ABC):
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def update(self, frame: FramePacket, detections: List[Detection]) -> List[TrackState]:
        pass

class IPredictor(ABC):
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def predict(self, frame: FramePacket, tracks: List[TrackState]) -> List[Prediction]:
        pass

class IRenderer(ABC):
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def render(self, output: PipelineOutput) -> None:
        pass

    @abstractmethod
    def shutdown(self) -> None:
        pass

class IBenchmarkSink(ABC):
    @abstractmethod
    def on_sample(self, telemetry: TelemetrySnapshot) -> None:
        pass

    @abstractmethod
    def flush(self) -> None:
        pass

class IMouseActuator(ABC):
    @abstractmethod
    def act(self, output: PipelineOutput) -> None:
        pass

class IDatasetRecorder(ABC):
    @abstractmethod
    def record(self, output: PipelineOutput) -> None:
        pass

    @abstractmethod
    def flush(self) -> None:
        pass
