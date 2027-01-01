"""Command line: run, analyze, demo, check, test-alert, fetch-models."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

from nannycam.config import ConfigError, PipelineConfig, load_config

EXIT_CONFIG = 2  # start.sh does not restart on this: trying again cannot help

logger = logging.getLogger("nannycam")


class SetupError(Exception):
    """Something the person running this has to fix. Shown without a traceback."""


def resolve_model(config: PipelineConfig) -> Path:
    """The detector weights to use, checked, with no silent substitute.

    ``PersonBabyDetector`` falls back to a generic person model that guesses by
    height when its file is missing. That is useful in development and wrong for
    monitoring, so a missing file stops here.
    """
    from nannycam.detect import registry

    if config.yolo_model_path:
        path = Path(config.yolo_model_path)
    else:
        choice = registry.default()
        if choice is None:
            raise SetupError("No trained model found in models/. Run: git lfs pull")
        path = choice.path
    if not path.is_file():
        raise SetupError(f"Model file not found: {path}")
    if path.stat().st_size < 10_000 and path.read_bytes().startswith(b"version https://git-lfs"):
        raise SetupError(
            f"{path.name} is a Git LFS placeholder, not the model. "
            "Install Git LFS, then run: git lfs install && git lfs pull"
        )
    return path


def make_detector(config: PipelineConfig):
    from nannycam.detect import PersonBabyDetector

    detector = PersonBabyDetector(
        resolve_model(config), confidence_threshold=config.detector_confidence,
        device=config.inference_device,
    )
    detector.load()
    return detector


def make_dispatcher(config: PipelineConfig, store=None):
    from nannycam.alerts import AlertDispatcher

    return AlertDispatcher(
        config.telegram_bot_token, config.telegram_chat_id,
        config.webhook_url, config.webhook_secret, config.dashboard_base_url,
        telegram_api_base=config.telegram_api_base,
        webhook_include_snapshot=config.webhook_include_snapshot,
        store=store,
    )


def make_listener(config: PipelineConfig):
    if config.audio_source == "off":
        return None
    from nannycam.audio import CryClassifier, CryListener, CryModelError
    from nannycam.audio.listener import windows_for

    if config.audio_source == "camera" and config.video_source.isdigit():
        raise SetupError("A webcam has no sound of its own. Set AUDIO_SOURCE=mic")
    if config.audio_source != "camera" and not config.audio_source.startswith("mic"):
        raise SetupError("AUDIO_SOURCE must be off, camera, mic or mic:<number>")
    try:
        return CryListener(
            CryClassifier(confidence_threshold=config.cry_confidence),
            lambda: windows_for(config.audio_source, config.video_source),
        ).start()
    except CryModelError as exc:
        raise SetupError(str(exc)) from exc


# -- commands --------------------------------------------------------------


def cmd_run(config: PipelineConfig, args) -> int:
    from nannycam.capture import LiveSource, is_file_source, redact

    if not config.video_source:
        raise SetupError(
            "No camera is set. Put VIDEO_SOURCE in .env, or pass --source.\n"
            "  A webcam:   --source 0\n"
            "  IP camera:  --source rtsp://user:password@192.168.1.20:554/stream\n"
            "To look around without a camera, run: nannycam demo"
        )
    if is_file_source(config.video_source):
        raise SetupError(
            f"{config.video_source} is a recording. Use: nannycam analyze {config.video_source}"
        )
    logger.info("Loading the model")
    detector, verifier = make_detector(config), make_detector(config)
    listener = make_listener(config)
    source = LiveSource(config.video_source).start()
    print(f"Watching {redact(config.video_source)} as “{config.camera_name}”")
    return serve(config, source, detector, verifier, listener)


def cmd_demo(config: PipelineConfig, args) -> int:
    from nannycam.demo import DemoDetector, DemoSource, demo_config

    extra = dict(dashboard_host=config.dashboard_host, dashboard_port=config.dashboard_port)
    if config.dashboard_password:
        extra["dashboard_password"] = config.dashboard_password
    if args.send:
        extra |= dict(
            telegram_bot_token=config.telegram_bot_token,
            telegram_chat_id=config.telegram_chat_id, webhook_url=config.webhook_url,
            webhook_secret=config.webhook_secret, telegram_api_base=config.telegram_api_base,
        )
    config = demo_config(str(Path(config.data_dir) / "demo"), **extra)
    source = DemoSource().start()
    detector = DemoDetector(source)
    print("Demo: a drawn room with scripted detections. No camera is used.")
    return serve(config, source, detector, detector, None, demo=True)


def serve(config, source, detector, verifier, listener, demo=False) -> int:
    from nannycam.alerts import TelegramFeedback
    from nannycam.dashboard import MonitoringDashboard, load_secrets
    from nannycam.monitor import Monitor
    from nannycam.store import AlertStore

    data = Path(config.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    store = AlertStore(data / "alerts.db")
    dispatcher = make_dispatcher(config, store)
    if not dispatcher.configured:
        print("WARNING: no Telegram or webhook is set up, so alerts appear on the "
              "dashboard only. Nobody's phone will ring.")
    feedback = None
    if (telegram := dispatcher.channel("telegram")) is not None:
        feedback = TelegramFeedback(telegram, store).start()

    monitor = Monitor(config, source, detector, dispatcher, store,
                      verifier_detector=verifier, listener=listener, demo=demo)
    password, key, generated = load_secrets(data, config.dashboard_password)
    dashboard = MonitoringDashboard(store, password, key, monitor)
    threading.Thread(
        target=_serve_dashboard, args=(dashboard, config), name="dashboard", daemon=True
    ).start()
    print(f"Dashboard: http://localhost:{config.dashboard_port}")
    if generated:
        print(f"Password:  {password}")
    print("Press Ctrl+C to stop.", flush=True)

    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    try:
        monitor.run(stop)
    finally:
        source.close()
        if listener:
            listener.stop()
        if feedback:
            feedback.stop()
        dispatcher.close(timeout=5)
    return 0


def _serve_dashboard(dashboard, config) -> None:
    try:
        dashboard.run(config.dashboard_host, config.dashboard_port)
    except OSError as exc:
        logger.error("Dashboard could not start on port %s (%s). Monitoring and alerts "
                     "continue without it.", config.dashboard_port, exc.strerror)


def cmd_analyze(config: PipelineConfig, args) -> int:
    from nannycam.capture import FileSource
    from nannycam.monitor import analyze

    try:
        source = FileSource(args.file, config.detect_fps)
    except FileNotFoundError as exc:
        raise SetupError(str(exc)) from exc
    detector = make_detector(config)
    print(f"Analysing {args.file} ({source.duration:.0f} s). An alert needs "
          f"{config.ladder_confirmed_seconds:.0f} s of a child alone.")
    result = analyze(config, source, detector, Path(args.file).stem)
    for item in sorted(result["alerts"] + result["camera"], key=lambda a: a["time"]):
        minutes, seconds = divmod(int(item["time"]), 60)
        print(f"  {minutes:02d}:{seconds:02d}  {item['message']}")
        if "jpeg" in item and args.snapshots:
            folder = Path(args.snapshots)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{Path(args.file).stem}-{minutes:02d}{seconds:02d}.jpg"
            path.write_bytes(item["jpeg"])
            print(f"         picture: {path}")
    print(f"{len(result['alerts'])} alert(s). Longest time alone: "
          f"{result['longest_alone']:.0f} s. Checked {result['frames']} pictures "
          f"from {result['seconds']:.0f} s.")
    return 0


def cmd_check(config: PipelineConfig, args) -> int:
    """Try each part for real and say which work."""
    from nannycam.capture import LiveSource, is_file_source
    from nannycam.types import Frame

    failed = False

    def report(name: str, ok: bool | None, detail: str) -> None:
        nonlocal failed
        failed |= ok is False
        print(f"  {'ok  ' if ok else 'skip' if ok is None else 'FAIL'}  {name}: {detail}")

    frame = None
    if not config.video_source:
        report("camera", False, "VIDEO_SOURCE is not set")
    elif is_file_source(config.video_source):
        report("camera", False, "VIDEO_SOURCE is a file, not a camera")
    else:
        with LiveSource(config.video_source) as source:
            deadline = time.monotonic() + 20
            while frame is None and time.monotonic() < deadline:
                frame = source.read(1.0)
            size = f"{frame.bgr.shape[1]}x{frame.bgr.shape[0]}" if frame else source.last_error
        report("camera", frame is not None, size or "no picture arrived in 20 s")
    try:
        import numpy as np

        detector = make_detector(config)
        bgr = frame.bgr if frame else np.zeros((480, 640, 3), np.uint8)
        detector.detect(Frame(0, 0.0, bgr))
        began = time.monotonic()
        for i in range(5):
            detector.detect(Frame(i, 0.0, bgr))
        fps = 5 / (time.monotonic() - began)
        report("detector", fps >= 1.5, f"{resolve_model(config).name}, "
               f"{fps:.1f} pictures a second (wants {config.detect_fps:.0f}, needs 1.5)")
    except SetupError as exc:
        report("detector", False, str(exc))
    if config.audio_source == "off":
        report("crying", None, "AUDIO_SOURCE is off")
    else:
        try:
            listener = make_listener(config)
            deadline = time.monotonic() + 15
            heard: list = []
            while not heard and time.monotonic() < deadline:
                time.sleep(0.5)
                heard = listener.drain()
            listener.stop()
            report("crying", bool(heard), "sound is arriving" if heard else listener.last_error)
        except SetupError as exc:
            report("crying", False, str(exc))
    dispatcher = make_dispatcher(config)
    if not dispatcher.configured:
        report("alerts", False, "neither Telegram nor a webhook is set up")
    else:
        report("alerts", None, f"set up: {', '.join(dispatcher.status)}. "
               "Send one with: nannycam test-alert")
    dispatcher.close(0)
    return 1 if failed else 0


def cmd_test_alert(config: PipelineConfig, args) -> int:
    from nannycam.types import PipelineEvent, SeverityTier

    dispatcher = make_dispatcher(config)
    if not dispatcher.configured:
        raise SetupError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID, or WEBHOOK_URL, in .env")
    dispatcher.dispatch(PipelineEvent(
        f"test-{int(time.time())}", time.time(), SeverityTier.TIER_1, "system",
        f"{config.camera_name}: this is a test. Alerts reach you.",
    ))
    sent = dispatcher.flush(20)
    for name, status in dispatcher.status.items():
        print(f"  {name}: {'sent' if status.last_ok_at else 'FAILED ' + status.last_error}")
    return 0 if sent else 1


def cmd_fetch_models(config: PipelineConfig, args) -> int:
    from nannycam.audio import fetch_model

    print(f"Audio model: {fetch_model()}")
    return 0


# -- entry point -----------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nannycam", description="Tells you when a child seems to be alone in a room."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="watch a camera and serve the dashboard")
    run.add_argument("--source", help="camera number or stream URL (default: VIDEO_SOURCE)")
    run.set_defaults(handler=cmd_run)
    demo = commands.add_parser("demo", help="try it with a drawn room, no camera")
    demo.add_argument("--send", action="store_true", help="also send the demo's alerts out")
    demo.set_defaults(handler=cmd_demo)
    file = commands.add_parser("analyze", help="check a recording")
    file.add_argument("file")
    file.add_argument("--alone-minutes", type=float, help="alert after this long")
    file.add_argument("--snapshots", help="folder for a picture of each alert")
    file.set_defaults(handler=cmd_analyze)
    for name, handler, text in (
        ("check", cmd_check, "test the camera, model, sound and alert setup"),
        ("test-alert", cmd_test_alert, "send a test message"),
        ("fetch-models", cmd_fetch_models, "download the crying model"),
    ):
        commands.add_parser(name, help=text).set_defaults(handler=handler)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("waitress").setLevel(logging.ERROR)
    if getattr(args, "source", None):
        os.environ["VIDEO_SOURCE"] = args.source
    if getattr(args, "alone_minutes", None):
        os.environ["ISOLATION_TIER1_MINUTES"] = str(args.alone_minutes)
        os.environ["ISOLATION_TIER2_MINUTES"] = str(args.alone_minutes * 3)
    try:
        return args.handler(load_config(), args)
    except (SetupError, ConfigError) as exc:
        print(exc, file=sys.stderr)
        return EXIT_CONFIG


if __name__ == "__main__":
    raise SystemExit(main())
