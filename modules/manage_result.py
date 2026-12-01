import csv, json, time, os, threading

import psutil


class PeakMemoryMonitor:
    """Samples memory of this process and all its children while a run is in progress.

    peak_total_mb: highest summed memory over the whole process tree (main + workers).
    peak_main_mb:  highest memory of the main process alone.

    Memory is PSS where the OS reports it (Linux), which splits shared pages between the
    processes sharing them instead of counting them once per process; otherwise RSS.
    Sampling is periodic, so a worker that lives for less than `interval` seconds can be missed.
    """

    def __init__(self, interval=0.5):
        self.interval = interval
        self.peak_total_mb = 0.0
        self.peak_main_mb = 0.0
        self._main = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _mb(proc):
        try:
            try:
                nbytes = proc.memory_full_info().pss
            except (AttributeError, NotImplementedError):
                nbytes = proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return 0.0
        return nbytes / 1024 / 1024

    def _sample(self):
        main_mb = self._mb(self._main)
        try:
            children = self._main.children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        total_mb = main_mb + sum(self._mb(c) for c in children)
        self.peak_main_mb = max(self.peak_main_mb, main_mb)
        self.peak_total_mb = max(self.peak_total_mb, total_mb)

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join()
        self._sample()
        return self


def save_results_csv(csv_path, results):
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        with_rank = any("hotspot_rank" in cam for hotspot in results for cam in hotspot)
        writer.writerow(["cam_latitude", "cam_longitude", "polygon", "unique_crimes", "area", "pai", "crime_count", "total_distance_m"]
                        + (["hotspot_rank"] if with_rank else []))
        for hotspot in results:
            for cam in hotspot:
                pt = cam["grid_point"]
                writer.writerow([
                    pt.y,
                    pt.x,
                    cam["polygon"].wkt if cam.get("polygon") is not None else "",
                    json.dumps(cam.get("unique_crimes", [])),
                    round(cam.get("coverage_area", 0), 1),
                    round(cam.get("pai", 0), 4),
                    cam.get("connectedCrimes", 0),
                    round(cam.get("totalDistance", 0), 1),
                ] + ([cam.get("hotspot_rank", "")] if with_rank else []))


def save_run_metadata(path, elapsed, analysis_name, args, memory=None, extra=None):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        writer.writerow(["analysis_name", analysis_name])
        writer.writerow(["timestamp",     time.strftime("%Y-%m-%d %H:%M:%S")])
        writer.writerow(["elapsed_sec",   round(elapsed, 2)])
        if memory is not None:
            writer.writerow(["peak_memory_mb", round(memory.peak_total_mb, 2)])
            writer.writerow(["peak_main_mb",   round(memory.peak_main_mb, 2)])
        writer.writerow(["distance",      args.distance])
        writer.writerow(["grid_size",     args.grid_size])
        writer.writerow(["year",          args.year])
        writer.writerow(["workers",       args.workers])
        for key, value in (extra or {}).items():
            writer.writerow([key, value])
