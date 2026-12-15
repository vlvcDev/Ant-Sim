# Twice-daily Ore Siege through Buffer

The job scouts and renders one Ore Siege match per slot, uploads the MP4
directly to Buffer once, then attaches it to a YouTube Short and an Instagram
Reel. It runs on an Ubuntu/Linux host with a systemd user session. Choose a
computer that is awake and online at 10:45 a.m. and 5:45 p.m. Mountain.
Buffer publishes on its own at noon and 7 p.m. Mountain once it has the
scheduled posts. The jobs skip missed slots rather than posting late.
TikTok is not part of this workflow.

## Try it without a key

From the Ant-Sim checkout, use the same Python environment as the reel
renderer (Pygame, NumPy, FFmpeg/ffprobe):

```sh
python buffer_publish.py daily --slot noon --plan-only
python buffer_publish.py upload /path/to/a-rendered-match.mp4
python buffer_publish.py daily --slot noon --seed 382
```

All three commands default to dry runs and make **no network requests**.
The last one renders a real test clip into
`~/.local/state/ant-sim-buffer/renders/` (or under `XDG_STATE_HOME`).

Ore Siege scouting and rendering select the same engine automatically.
On Linux x86-64 with CPython 3.12 and NumPy 2, [build the native bridge
once](../README.md#ore-siege-acceleration) in the checkout the timer uses
to enable the full fast path. No extra environment flags are required.
Raspberry Pi and other unverified platforms keep the portable default.


## Add credentials later

1. In [Buffer API settings](https://publish.buffer.com/settings/api), create
   a personal key that can read the account/channels, read/write posts,
   and write media assets (asset read access is also used if media
   processing is still pending).
2. Save the key only on the host in `~/.config/ant-sim/buffer.key`, mode
   `0600`. Don't paste it into chat, a command line, or the repo. Make
   sure Instagram is connected in Buffer as a Creator or Business account.
3. Copy the non-secret config and discover your organization/channel IDs:

```sh
mkdir -p ~/.config/ant-sim ~/.config/systemd/user
install -m600 deploy/systemd/buffer.conf.example ~/.config/ant-sim/buffer.conf
# Save the key in ~/.config/ant-sim/buffer.key with your editor, then:
chmod 600 ~/.config/ant-sim/buffer.key
BUFFER_API_KEY="$(cat ~/.config/ant-sim/buffer.key)" python buffer_publish.py channels
```

Edit `~/.config/ant-sim/buffer.conf` with the repo and Python paths and the
two exact channel IDs from that list. Set the YouTube audience flag to match
your channel and content. Both channels must be in the same Buffer
organization. The job will refuse disconnected, locked, or paused channels
rather than silently publishing to another account.

## Test drafts, then opt in

```sh
set -a
. ~/.config/ant-sim/buffer.conf
set +a
BUFFER_API_KEY="$(cat ~/.config/ant-sim/buffer.key)" \
  python buffer_publish.py upload /path/to/a-rendered-match.mp4 --mode draft
```

Check both drafts in Buffer, including video, the YouTube title, caption,
and Instagram feed setting. Drafts don't publish. When you are ready to go
live, change `BUFFER_ENABLE_QUEUE=0` to `1` in the non-secret config, then
install and enable the user timer:

```sh
install -m644 deploy/systemd/ant-sim-buffer.service deploy/systemd/ant-sim-buffer.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ant-sim-buffer.timer
systemctl --user list-timers ant-sim-buffer.timer
journalctl --user -u ant-sim-buffer.service
```

To stop future uploads, run
`systemctl --user disable --now ant-sim-buffer.timer`. This does not remove
anything already scheduled in Buffer.

## What happens when something goes wrong

- **No suitable run:** scouts up to five unique seeds for a decisive
  35–88 second match with a recognizable event. If none qualifies, it
  skips the slot instead of sending a dull or incomplete video.
- **Already queued:** the script checks both channels for posts within
  ten minutes of the target time and doesn't add a competing post. Buffer
  plan caps still apply.
- **Partial failure:** local receipts keep asset and post IDs. A retry
  won't recreate a recorded post and can finish the missing channel if it
  still has enough lead time. If a write's result was unknown, check the
  posts in Buffer before clearing that pending receipt. Don't reset the
  receipt directory to retry.
- **Host asleep/offline:** it won't generate a clip for a missed slot.
  Run on an always-on Ubuntu host if you want unattended daily coverage.
- Generated files and receipts are kept in the local state folder for
  review. You can remove old MP4s later without deleting the receipts.

The client uses Buffer's
[media upload API](https://developers.buffer.com/guides/hosting-media.html)
and
[scheduled post API](https://developers.buffer.com/guides/posts-and-scheduling.html).
No public hosting account or Google/Meta API keys are needed.
