# Nannycam

Nannycam watches a room through a camera you already own. If a child seems to have been alone for longer than you allow, it sends you a message with a picture.

It runs on your own computer. Video is analysed there and is not uploaded.

![The dashboard while an adult leaves a drawn room, the alone timer fills, and two alerts arrive](docs/media/demo.gif)

*The demo mode: a drawn room with scripted detections, running through the real alert logic and dashboard, with shorter times than normal. No footage of real people is used.*

> **Nannycam helps you supervise. It does not replace you.** It misses things and it raises false alarms. Never rely on it to keep a child safe. It does not detect abuse.

## Try it

You need Python 3.10 to 3.13 and [Git LFS](https://git-lfs.com), which holds the trained models.

```bash
git clone https://github.com/aypen-git/nannycam.git && cd nannycam && ./start.sh demo
```

On a Linux server without a desktop, first run `sudo apt install libgl1 libglib2.0-0 libportaudio2`.

The first run installs everything. Then open http://localhost:8080 with the password it prints.

## Watch a camera

1. Run `./start.sh check` once. It creates `.env` and tests each part.
2. In `.env`, set `VIDEO_SOURCE` to a webcam number (`0`) or a stream (`rtsp://user:password@192.168.1.20:554/stream`).
   Put the camera close to the child, in a well-lit room. [Distance and darkness matter a lot](#where-it-fails-most).
3. Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, or `WEBHOOK_URL`. The file says how to get them.
4. Run `./start.sh test-alert`, and check that your phone gets it.
5. Run `./start.sh`.

Monitoring is its own process. You can close the browser. If it crashes, `start.sh` starts it again. To have it start with the computer, use Docker.

### Docker

```bash
docker compose up --build
```

The image contains the trained models and needs no internet to analyse video. Set `TZ` in `.env` so alerts show local time. On a Mac or Windows, Docker cannot reach a webcam, so use a network camera or `./start.sh`.

### Check a recording

```bash
./start.sh analyze clip.mp4 --alone-minutes 2 --snapshots alerts/
```

## What it tells you

| Message | When |
|---|---|
| Child appears to be alone | After 5 minutes, and again after 15. Change both in `.env`. |
| Crying, no adult in view | After 30 seconds of crying. Off until you set `AUDIO_SOURCE`. |
| Camera offline, and back | No picture, or a frozen one, for 60 seconds. |
| Picture unreadable | Too dark, blurred or covered for 5 minutes. |
| Something is wrong | Picture analysis fails, the computer is too slow, or sound stops. |
| Monitoring started, stopped | Every time. |

Alone and crying alerts carry a picture and a **False alarm** button, in Telegram and on the dashboard. Your answers are saved so the settings can be tuned. They do not silence later alerts.

If a message cannot be sent, it is retried for 12 hours and survives a restart. The dashboard shows what is waiting.

**What it cannot tell you:** that its own computer lost power or internet. For that, point `HEARTBEAT_URL` at a dead-man's-switch service.

## How well it works

We checked the shipped model (`v7f11`) on public photos from Open Images. These are ordinary snapshots, not nursery cameras, so treat the figures as a rough guide.

| Test | Result |
|---|---|
| 347 photos of children with no adult labelled | Read correctly in 77% |
| 400 photos with a child and an adult | Wrongly read as "child alone" in 20% |
| 40 recordings of a crying baby (ESC-10) | 34 recognised |
| 360 recordings of nine other sounds, such as dogs and rain | 0 mistaken for crying |

Those are single pictures. The alert logic adds up evidence over minutes, which removes brief mistakes. It cannot remove a mistake the model makes about a scene every time. **Test it in your own room**, with and without an adult, before you trust it with anything.

### Where it fails most

A second check of the same model, on a different set of public photos, found two serious weak spots:

- **Small or distant children.** When a child filled less than a fifth of the picture height, the model found only 34% of them. From a fifth to about a third, it found 77%. This test shrank photos onto pictures of empty rooms.
- **Night.** In simulated night pictures (grey, darkened, with added noise), it correctly found only 4% of children under about four. This was not real infrared footage, which is untested. **Do not rely on Nannycam in the dark or with a night-vision picture.**

When the model does not find the child, no "alone" alert is sent, and nothing warns you that the child was missed.

**Place the camera close to the child**, so that the child fills at least a third of the picture height, and keep the room well lit. Avoid a wide view from a high corner. Make sure an adult in the room would be in view too. Then check on the dashboard that the child is marked "in view" everywhere they play or sleep.

Not tested: real infrared night vision, several cameras, long unattended runs of days, and crying against speech or television.

**Hit and shake detection is an unvalidated experiment.** The code is in `nannycam/impact` for research. Monitoring does not use it, and no setting turns it on.

## Privacy

- Video is analysed on your computer. Pictures leave it only in Telegram alerts, or in webhook calls if you turn on `WEBHOOK_INCLUDE_SNAPSHOT`.
- Sound is scored in memory, about one second at a time, and dropped. It is never saved or sent.
- Alerts and their pictures are deleted after 30 days.
- The dashboard always needs a password and answers this computer only. `DASHBOARD_HOST=0.0.0.0` opens it to your network. It has no encryption, so do not expose it to the internet.
- Recording people can need their consent. Tell anyone who works or stays in the room, and check your local law.

## How it decides

```mermaid
flowchart LR
  camera[Camera] --> detector[Child or adult?]
  detector --> evidence[Evidence over seconds]
  evidence --> timer[Alone timer]
  timer --> second[Second look at the footage]
  second --> alert[Telegram, webhook, dashboard]
  sound[Sound] --> cry[Crying?] --> alert
```

- An adult counts as present or gone only after several seconds of evidence, so one wrong frame changes nothing.
- When an adult is present, the timer runs down six times faster than it ran up. Walking past is not supervision.
- If the picture is unreadable, the timer pauses. "Cannot see" never counts as "alone".
- Halfway to an alert, the footage is checked again, forwards and backwards. If that finds an adult, the timer is wound back.

`streamlit run inspector.py` opens a workbench that shows every step on a recording. Install it with `pip install -e '.[workbench]'`.

## Development

```bash
pip install -e '.[dev]' && pytest -n auto
```

| Path | What is there |
|---|---|
| `nannycam/monitor.py` | The monitoring process |
| `nannycam/isolation/` | Evidence, timer, second look, camera health |
| `nannycam/capture/`, `audio/`, `alerts/`, `dashboard/` | Inputs and outputs |
| `model_training/` | How the detector was trained |
| `scripts/eval_cry.py` | Repeats the crying measurement |

## Licences

This repository does not have a licence yet, so nobody has permission to reuse the code. It depends on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0 unless you buy a commercial licence. The crying model is Google's YAMNet, under Apache-2.0.
