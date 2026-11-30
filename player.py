"""Play audio on this PC's output devices the moment it is generated.

Each device gets its own thread and queue, so several can play in sync (for example your
speakers plus "CABLE Input", which Discord or a game can then use as a microphone)."""
import queue
import threading

import numpy as np
import sounddevice as sd

SR = 24000
SLICE = SR // 50  # write in 20 ms slices so stop() takes effect quickly


def _host_api() -> int:
    """WASAPI when available: lowest latency and untruncated device names."""
    for i, api in enumerate(sd.query_hostapis()):
        if api["name"] == "Windows WASAPI":
            return i
    return sd.default.hostapi


def output_devices() -> list[str]:
    api = _host_api()
    return [d["name"] for d in sd.query_devices() if d["max_output_channels"] > 0 and d["hostapi"] == api]


def default_output() -> str | None:
    index = sd.query_hostapis(_host_api())["default_output_device"]
    return sd.query_devices(index)["name"] if index >= 0 else None


class DevicePlayer:
    def __init__(self, name: str):
        api = _host_api()
        index, info = next((i, d) for i, d in enumerate(sd.query_devices())
                           if d["name"] == name and d["hostapi"] == api and d["max_output_channels"] > 0)
        self.name = name
        self.channels = min(2, info["max_output_channels"])
        wasapi = sd.query_hostapis(api)["name"] == "Windows WASAPI"
        self.stream = sd.OutputStream(samplerate=SR, device=index, channels=self.channels, dtype="float32",
                                      latency="low", extra_settings=sd.WasapiSettings(auto_convert=True) if wasapi else None)
        self.stream.start()
        self.queue: queue.Queue = queue.Queue()
        self.epoch = 0  # bumped by clear(); slices queued before that are dropped
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            epoch, chunk = self.queue.get()
            try:
                if chunk is None:
                    break
                frames = np.repeat(chunk[:, None], self.channels, axis=1)
                for i in range(0, len(frames), SLICE):
                    if epoch != self.epoch:
                        break
                    self.stream.write(frames[i:i + SLICE])
            finally:
                self.queue.task_done()
        self.stream.close()

    def put(self, chunk: np.ndarray):
        self.queue.put((self.epoch, chunk.astype(np.float32)))

    def clear(self):
        self.epoch += 1

    def close(self):
        self.clear()
        self.queue.put((self.epoch, None))


class Player:
    def __init__(self):
        self.devices: dict[str, DevicePlayer] = {}

    def use(self, names: list[str]):
        for name in list(self.devices):
            if name not in names:
                self.devices.pop(name).close()
        for name in names:
            if name not in self.devices:
                self.devices[name] = DevicePlayer(name)

    def put(self, chunk: np.ndarray):
        for device in self.devices.values():
            device.put(chunk)

    def stop(self):
        for device in self.devices.values():
            device.clear()

    def wait(self):
        """Block until everything queued so far has been played."""
        for device in self.devices.values():
            device.queue.join()
