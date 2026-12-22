# Gameborn Live Multistream (X Live / YouTube Live / Twitch)

Streams the live HUD-less Unitree G1 Minecraft feed simultaneously to **YouTube Live**, **Twitch**, and **X Live** (plus optional custom RTMP) with **zero GPU usage**.

## How It Works
`cube` (`127.0.0.1`) has no outbound internet, so streaming uses a clean 2-hop relay over Tailscale:

1. **`cube` (`mc-broadcast-feed.service`, port `8097`):** On-demand encoder (`scripts/mc_broadcast_feed.py`) serving `http://127.0.0.1:8097/live.ts` — `1280×720 @ 30 fps`, H.264 Main `yuv420p`, **3500 kbps CBR**, exact **2.0 s keyframe interval** (`-g 60`), plus silent **AAC 44.1 kHz stereo 128 kbps** (required by all three platforms). Uses `~0%` CPU when no client is connected and never touches `8096` or the fragmented MP4 recording.
2. **Windows (`stream_relay.py`):** Pulls `/live.ts` **once** over Tailscale and fans out with `-c copy -bsf:a aac_adtstoasc` (no re-encode, `~0.5%` CPU) to independent auto-reconnecting `ffmpeg` RTMP/RTMPS pushers per platform. If one platform drops, the others keep streaming unaffected. Stream keys are scrubbed from all logs and HTTP status output.

## Quickstart (3 Steps)

1. **Create `.env` (gitignored):**
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
   Paste keys for whichever platforms you want (leave others blank to disable):
   - **YouTube Live:** YouTube Studio → *Go Live* → *Stream* → copy **Stream key** (`YOUTUBE_RTMP_URL` defaults to `rtmps://a.rtmps.youtube.com/live2`).
   - **Twitch:** Creator Dashboard → *Settings* → *Stream* → copy **Primary Stream key** (`TWITCH_RTMP_URL` defaults to `rtmps://ingest.global-contribute.live-video.net/app`).
   - **X Live:** X Media Studio (studio.x.com) → *Producer* → *Sources* → *Create source* → *RTMP* → copy **both** the regional **RTMP/RTMPS URL** (`X_RTMP_URL`) and **Stream key** (`X_STREAM_KEY`).

2. **Dry-run (verifies config + `cube:8097` without going live):**
   ```powershell
   .\start_stream.ps1 -DryRun
   ```
   *(Optional: `.\start_stream.ps1 -Targets twitch -TwitchTest` tests your real Twitch ingest in https://inspector.twitch.tv without going live.)*

3. **Go live:**
   ```powershell
   .\start_stream.ps1
   ```
   Press `Ctrl+C` to stop cleanly. `cube`'s encoder automatically shuts down 3 s after you disconnect.

## Useful Options
- **Stream to a subset:** `.\start_stream.ps1 -Targets youtube,x`
- **Add minimal live status bar** (dimension, Y, gear, cobble, upright, `neq=0 0.0N` — re-encodes on CPU): `.\start_stream.ps1 -Overlay`
- **Add looping background music** (re-encodes on CPU): `.\start_stream.ps1 -Audio C:\path\to\lofi.mp3`
- **Check live relay health (redacted JSON):** `http://127.0.0.1:8098/status`
- **Run local RTMP end-to-end check (no stream keys needed):** `python test_local_rtmp.py`

## Bonus: OBS Studio (for webcam / demo PiP)
Add a **Media Source** in OBS → uncheck **Local File** → Input: `http://127.0.0.1:8097/live.ts` (720p30 H.264+AAC).

## Tip for Seamless World Restarts
When restarting `w6-live-nether-stack.service` (~24 s), enable:
- **Twitch:** *Settings → Stream → Disconnect Protection* (holds the broadcast live up to 90 s while the relay reconnects).
- **YouTube Live:** Turn **Auto-stop** OFF (keeps the same live URL alive across brief reconnects).
