"""Forward a Bench's telemetry and events to other systems.

Sinks are plain callables for :meth:`labframe.bench.Bench.subscribe`; each also
has ``attach(bench)``, which subscribes it and returns the unsubscribe function::

    from labframe.sinks import MqttSink, WebIngestSink

    detach_mqtt = MqttSink(host="localhost").attach(bench)
    detach_web = WebIngestSink("https://app.example.com/api/internal/ingest", secret="...").attach(bench)

* :class:`MqttSink` publishes readings to ``<prefix>/device/<device>/telemetry``
  with payload ``{"device", "ts", **values}`` (what the prototype's
  ``hub/saver.py`` and ``hub/analyzer.py`` consume) and events to
  ``<prefix>/events/<type>``. Needs paho-mqtt unless a client is passed in.
* :class:`WebIngestSink` mirrors run lifecycle events into the web app's
  ``/api/internal/ingest`` endpoint (same payload as ``hub/product_bridge.py``),
  from a background thread so a slow or unreachable server never stalls the bench.

The Bench swallows exceptions raised by subscribers, so a failing sink cannot
stop an experiment.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)


def _json(obj: Any) -> str:
    return json.dumps(obj, default=str)


class MqttSink:
    """Publish Bench telemetry and events over MQTT.

    ``client`` may be any object with ``publish(topic, payload=..., qos=...)``
    (e.g. an already-connected paho client, or a fake in tests); the sink then
    leaves connecting and disconnecting to the caller. Otherwise a paho client is
    created and connected to ``host:port`` on :meth:`attach`.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 1883,
        prefix: str = "lab",
        *,
        client: Any = None,
        qos: int = 0,
        telemetry: bool = True,
        events: bool = True,
        keepalive: int = 60,
    ):
        self.host = host
        self.port = port
        self.prefix = prefix.rstrip("/")
        self.qos = qos
        self.telemetry = telemetry
        self.events = events
        self.keepalive = keepalive
        self._owns_client = client is None
        self._client = client
        self._connected = client is not None

    # --- connection -----------------------------------------------------------------
    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                import paho.mqtt.client as mqtt
            except ImportError as exc:
                raise ImportError(
                    'MqttSink needs paho-mqtt: pip install "labframe[mqtt]" (or pip install paho-mqtt)'
                ) from exc
            api = getattr(mqtt, "CallbackAPIVersion", None)
            self._client = mqtt.Client(api.VERSION2) if api is not None else mqtt.Client()
        return self._client

    def connect(self) -> None:
        if self._connected:
            return
        client = self.client
        client.connect(self.host, self.port, self.keepalive)
        client.loop_start()
        self._connected = True

    def close(self) -> None:
        if self._owns_client and self._client is not None and self._connected:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            finally:
                self._connected = False

    # --- topics and payloads ------------------------------------------------------
    def telemetry_topic(self, device: str) -> str:
        return f"{self.prefix}/device/{device}/telemetry"

    def event_topic(self, type: str) -> str:
        return f"{self.prefix}/events/{type}"

    def __call__(self, record: dict[str, Any]) -> None:
        kind = record.get("kind")
        if kind == "telemetry" and self.telemetry:
            payload: dict[str, Any] = {"device": record["device"], "ts": record["ts"], **record.get("values", {})}
            if record.get("run_id"):
                payload.setdefault("run_id", record["run_id"])
            self.client.publish(self.telemetry_topic(record["device"]), payload=_json(payload), qos=self.qos)
        elif kind == "event" and self.events:
            payload = {k: record.get(k) for k in ("type", "actor", "ts", "data")}
            self.client.publish(self.event_topic(str(record.get("type"))), payload=_json(payload), qos=self.qos)

    def attach(self, bench: Any) -> Callable[[], None]:
        """Connect (if this sink owns its client) and subscribe; returns a detach function."""
        self.connect()
        return bench.subscribe(self)


_LIFECYCLE = {"run.started": "run.created", "run.ended": "run.updated"}


class WebIngestSink:
    """Mirror run lifecycle events into the web app's internal ingest endpoint.

    ``run.started`` is posted as ``{"type": "run.created", ...}`` and
    ``run.ended`` as ``"run.updated"``, with body
    ``{"type", "workspaceId", "payload": <run>}``, authorised with
    ``Authorization: Bearer <secret>`` when a secret is set. ``secret`` and
    ``workspace_id`` fall back to ``LABFRAME_INTERNAL_SERVICE_SECRET`` and
    ``LABFRAME_DEFAULT_WORKSPACE_ID``, as in ``hub/product_bridge.py``.

    Posts happen on a daemon thread fed by a bounded queue: if the queue is full
    the event is dropped (counted in ``dropped``) rather than blocking the bench.
    Failed posts are logged and counted in ``failed``; they are not retried.
    """

    def __init__(
        self,
        url: str,
        secret: str | None = None,
        workspace_id: str | None = None,
        *,
        timeout_s: float = 10.0,
        max_queue: int = 1000,
    ):
        self.url = url
        self.secret = secret if secret is not None else os.getenv("LABFRAME_INTERNAL_SERVICE_SECRET")
        self.workspace_id = workspace_id if workspace_id is not None else os.getenv("LABFRAME_DEFAULT_WORKSPACE_ID")
        self.timeout_s = timeout_s
        self.sent = 0
        self.failed = 0
        self.dropped = 0
        self._bench: Any = None
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max_queue)
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()

    # --- payloads ---------------------------------------------------------------------
    def _run_payload(self, record: dict[str, Any]) -> dict[str, Any]:
        data = record.get("data") or {}
        run = getattr(self._bench, "active_run", None) if self._bench is not None else None
        if run is not None:
            # The Bench emits run.started/run.ended while the run is still active,
            # so the full run record (with its id) is available here.
            r = run.to_dict()
            return {
                "run_id": r["run_id"],
                "experiment_type": r["experiment"],
                "status": r["status"],
                "params": r.get("params") or {},
                "tags": r.get("tags") or [],
                "results": r.get("results") or {},
                "notes": "\n".join(r.get("notes") or []),
                "parent_run_id": r.get("parent_run_id"),
                "rerun_of": r.get("rerun_of"),
                "project_id": r.get("project"),
                "alerts": r.get("alerts", 0),
                "created_at": r.get("created_at"),
                "ended_at": r.get("ended_at"),
                "source": "labframe",
            }
        # Not attached to a bench: build what we can from the event itself.
        payload: dict[str, Any] = {
            "experiment_type": data.get("experiment"),
            "status": data.get("status", "running" if record.get("type") == "run.started" else None),
            "params": data.get("params") or {},
            "results": data.get("results") or {},
            "project_id": data.get("project"),
            "source": "labframe",
        }
        run_id = record.get("run_id") or data.get("run_id")
        if run_id:
            payload["run_id"] = run_id
        return {k: v for k, v in payload.items() if v is not None}

    def body_for(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """The ingest request body for a Bench record, or None if it isn't forwarded."""
        if record.get("kind") != "event" or record.get("type") not in _LIFECYCLE:
            return None
        return {
            "type": _LIFECYCLE[record["type"]],
            "workspaceId": self.workspace_id,
            "payload": self._run_payload(record),
        }

    # --- delivery ---------------------------------------------------------------------
    def __call__(self, record: dict[str, Any]) -> None:
        body = self.body_for(record)
        if body is None:
            return
        self._ensure_worker()
        try:
            self._queue.put_nowait(body)
        except queue.Full:
            self.dropped += 1
            log.warning("WebIngestSink queue full; dropped %s", body["type"])

    def _ensure_worker(self) -> None:
        with self._start_lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._worker, name="labframe-web-ingest", daemon=True)
                self._thread.start()

    def _worker(self) -> None:
        while True:
            body = self._queue.get()
            try:
                if body is None:
                    return
                self._post(body)
            finally:
                self._queue.task_done()

    def _post(self, body: dict[str, Any]) -> None:
        headers = {"Content-Type": "application/json"}
        if self.secret:
            headers["Authorization"] = f"Bearer {self.secret}"
        req = urllib.request.Request(self.url, data=_json(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                resp.read()
            self.sent += 1
        except (urllib.error.URLError, OSError, ValueError) as exc:
            self.failed += 1
            log.warning("WebIngestSink: posting %s to %s failed: %s", body["type"], self.url, exc)

    def flush(self, timeout_s: float | None = None) -> bool:
        """Wait until every queued event has been posted (or failed). Returns False on timeout."""
        if self._thread is None:
            return True
        done = threading.Event()

        def waiter() -> None:
            self._queue.join()
            done.set()

        threading.Thread(target=waiter, daemon=True).start()
        return done.wait(timeout_s)

    def close(self, timeout_s: float | None = 5.0) -> None:
        """Post what is queued, then stop the worker thread."""
        if self._thread is not None and self._thread.is_alive():
            try:
                self._queue.put(None, timeout=timeout_s)
            except queue.Full:
                log.warning("WebIngestSink: queue still full on close; abandoning %d events", self._queue.qsize())
            self._thread.join(timeout_s)
        self._thread = None

    def attach(self, bench: Any) -> Callable[[], None]:
        """Subscribe to ``bench``; returns a detach function."""
        self._bench = bench
        unsubscribe = bench.subscribe(self)

        def detach() -> None:
            unsubscribe()
            if self._bench is bench:
                self._bench = None

        return detach
