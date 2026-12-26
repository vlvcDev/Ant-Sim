"""Render and queue Ore Siege videos on YouTube Shorts and Instagram Reels."""
import argparse
from contextlib import contextmanager
from datetime import datetime, time, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from buffer_api import MAX_UPLOAD, Buffer, BufferError, Rejected, iso_utc

ROOT = Path(__file__).resolve().parent
MT = ZoneInfo("America/Denver")
SLOTS = {"noon": (time(10,45), time(12)), "evening": (time(17,45), time(19))}
ROUTES = {"youtube": "BUFFER_YOUTUBE_CHANNEL_ID", "instagram": "BUFFER_INSTAGRAM_CHANNEL_ID"}
MIN_NOTICE = timedelta(minutes=20)
THEMES = ("copper", "moss", "amethyst", "glacier", "ember")


class PublishError(RuntimeError):
    pass


def now_mt():
    return datetime.now(MT)


def choose_slot(now, slot, *, live):
    local = now.astimezone(MT)
    def times(name):
        start, due = SLOTS[name]
        return datetime.combine(local.date(), start, MT), datetime.combine(local.date(), due, MT)
    if slot == "auto":
        slot = next((name for name in SLOTS if times(name)[0] <= local <= times(name)[1]-MIN_NOTICE), None)
        if slot is None:
            return None
    start, due = times(slot)
    if live and not start <= local <= due-MIN_NOTICE:
        return None
    return slot, due


def target_channels(api, org_id, ids, *, live):
    available = {c["id"]: c for c in api.channels(org_id)}
    result = {}
    for service, channel_id in ids.items():
        c = available.get(channel_id)
        if c is None or c["service"] != service:
            raise PublishError(f"{ROUTES[service]} is not a connected {service} channel in the selected organization.")
        if c["isDisconnected"] or c["isLocked"]:
            raise PublishError(f"The selected {service} channel is disconnected or locked.")
        if (live and c["isQueuePaused"]) or (service == "instagram" and c["type"] == "profile"):
            raise PublishError(f"{service} cannot auto-publish: check queue pause and Instagram account type.")
        result[service] = c
    return result


def payload(service, channel, asset, title, caption, mode, due, *, made_for_kids=False):
    meta = {"type": "reel", "shouldShareToFeed": True}
    if service == "youtube":
        meta = {"type": "short", "title": title, "categoryId": "20",
                "privacy": "public", "madeForKids": made_for_kids}
    output = {"channelId": channel, "assets": [{"video": {"id": asset}}],
              "text": caption, "metadata": {service: meta}, "needsApproval": False,
              "schedulingType": "automatic",
              "mode": "customScheduled" if mode == "queue" else "addToQueue"}
    if mode == "draft":
        output["saveToDraft"] = True
    else:
        if due is None:
            raise PublishError("Queue mode requires a future slot.")
        output["dueAt"] = iso_utc(due)
    return output


def fingerprint(path):
    d = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            d.update(chunk)
    return d.hexdigest()


def validate_video(path):
    if not path.is_file() or path.suffix.lower() != ".mp4" or not 0 < path.stat().st_size <= MAX_UPLOAD:
        raise PublishError("Provide a nonempty MP4 no larger than 100 MiB.")
    try:
        report = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            stderr=subprocess.DEVNULL, text=True, timeout=30))
        video = next(s for s in report["streams"] if s["codec_type"] == "video")
        audio = next(s for s in report["streams"] if s["codec_type"] == "audio")
        seconds = float(report["format"]["duration"])
        w,h = int(video["width"]),int(video["height"])
        if video["codec_name"] != "h264" or audio["codec_name"] != "aac" or 16*w != 9*h or not 3 <= seconds <= 90:
            raise PublishError("Use a 9:16 H.264/AAC MP4, 3 to 90 seconds long.")
        return seconds
    except (ValueError, KeyError, OSError, StopIteration, subprocess.SubprocessError):
        raise PublishError("Cannot verify the MP4. Install ffprobe (FFmpeg) and check the file.") from None


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


@contextmanager
def state_lock(state):
    import fcntl
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = os.open(state/".lock", os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(lock, "w") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PublishError("Another Ore Siege publishing job is running.") from None
        yield


def publish(api, org, channels, path, *, mode, due, title, caption, state, made_for_kids=False):
    """Write receipts per platform; a timed-out create is never retried blindly."""
    if mode not in ("draft","queue") or (mode == "queue" and due is None):
        raise PublishError("Choose draft or a future queue slot before publishing.")
    seconds = validate_video(path)
    digest = fingerprint(path)
    key = iso_utc(due) if mode == "queue" else digest
    identity = sha256(f"{org}/{mode}/{key}".encode()).hexdigest()[:28]
    journal = state/f"receipt-{identity}.json"
    record = json.loads(journal.read_text()) if journal.exists() else {"digest": digest, "posts": {}}
    if record["digest"] != digest:
        raise PublishError("This slot was already attempted with a different video. Check Buffer before changing it.")
    if mode == "queue":
        now = now_mt().astimezone(timezone.utc)
        if due is None or due.astimezone(timezone.utc)-now < MIN_NOTICE:
            raise PublishError("Too close to publishing time; the slot was not queued.")
        occupied = api.occupied_slots(org, [c["id"] for c in channels.values()], due)
    else:
        occupied = {}
    pending = []
    for service,c in channels.items():
        channel = c["id"]
        entry = record["posts"].get(channel)
        if channel in occupied:
            print(f"{service}: existing post {occupied[channel]} in this time window; skipped.")
            continue
        if entry and entry["status"] == "pending":
            raise PublishError(f"{service}: previous create was not confirmed. Check Buffer before retrying; receipt: {journal}")
        if entry:
            print(f"{service}: already recorded as {entry['status']} ({entry['id']}); skipped.")
            continue
        pending.append((service,channel))
    if not pending:
        return
    asset = record.get("asset")
    if asset is None:
        asset = api.upload(path, org)
        record["asset"] = {k: asset.get(k) for k in ("id","status","type")}
        atomic_json(journal, record)
    asset_id = api.wait_for_video(org, asset)
    record["asset"] = {"id": asset_id, "status": "ready", "type": "video"}
    expected = "draft" if mode == "draft" else "scheduled"
    print(f"Verified {seconds:.1f}s video; using one Buffer asset for both platforms.")
    for service,channel in pending:
        record["posts"][channel] = {"status":"pending"}
        atomic_json(journal, record)
        try:
            post = api.create_post(payload(service,channel,asset_id,title,caption,mode,due,
                                           made_for_kids=made_for_kids))
        except Rejected:
            del record["posts"][channel]
            atomic_json(journal, record)
            raise
        record["posts"][channel] = {k: post.get(k) for k in ("id", "status", "dueAt")}
        atomic_json(journal, record)
        if post.get("status") != expected or post.get("channelId") != channel:
            raise PublishError(f"{service}: Buffer returned {post.get('status')!r}, not {expected}; inspect the post in Buffer.")
        if mode == "queue":
            try:
                actual = datetime.fromisoformat(post["dueAt"].replace("Z","+00:00"))
            except (TypeError, ValueError, AttributeError):
                raise PublishError(f"{service}: Buffer did not confirm the requested publish time.") from None
            if actual != due:
                raise PublishError(f"{service}: Buffer returned a different publish time. Inspect the post before retrying.")
        print(f"{service}: {expected} ({post['id']})" + (f" for {due:%Y-%m-%d %H:%M %Z}" if due else ""))


def render_candidates(day, slot):
    ordinal = day.toordinal()
    base = ordinal*100+(0 if slot == "noon" else 50)
    return tuple((base+i, THEMES[(ordinal+(0 if slot == "noon" else 2)+i)%len(THEMES)])
                 for i in range(5))


def choose_seed(candidates):
    from reel_cave_layouts import select_cave_layout
    from reel_cutscene import CutawayEvents, SECONDS as CUTAWAY_SECONDS, first_playback_frames
    from reel_flash_flood import flood_roll
    from render_reel import (INTRO, REVEAL, FPS, ORE_SIEGE_CAPTURE_COOLDOWN,
                             ORE_SIEGE_CAPTURE_GARRISON, war_match_length)
    best = None
    for seed,theme in candidates:
        frames, cues, shots, tunnel, truce = [], [], [], [], []
        cutaways = CutawayEvents()
        ore_follow_shots = []
        flood = flood_roll(seed)
        try:
            war_match_length(seed, hybrid=True, hero_event=True, cave_in_event=True,
                             capture_ore_cooldown=ORE_SIEGE_CAPTURE_COOLDOWN,
                             capture_garrison=ORE_SIEGE_CAPTURE_GARRISON,
                             cave_layout=select_cave_layout(seed),
                             flash_flood=flood, pool_sites=[] if flood else None,
                             playback=frames, event_ticks=cues, closeups=shots,
                             tunnel_ticks=tunnel, truce_cues=truce, ore_follow_shots=ore_follow_shots,
                             exact_finish=True, **cutaways.preplay())
        except ValueError:
            continue
        length = INTRO+len(frames)/FPS+REVEAL
        if cutaways.select(shots,first_playback_frames(frames),seed=seed):
            length += CUTAWAY_SECONDS
        if not 35 <= length <= 88:
            continue
        kinds = {kind for _,kind in cues+tunnel}
        highlight = len(kinds & {"collapse", "hero-rises", "last-stand", "truce-start", "save", "flash-flood", "trapped-nest", "fire-trio-fire", "acid-volley-splash"})
        if not highlight:
            continue
        score = (highlight, len(shots), -abs(length-60))
        if best is None or score > best[0]:
            best = (score, seed, theme, length)
        if highlight >= 3 and 40 <= length <= 78:
            break
    if best is None:
        raise PublishError("No suitable complete match in today's candidates. This slot was skipped.")
    return best[1:]


def render(path, seed, theme):
    # The renderer and FFmpeg don't need to inherit Buffer credentials.
    env = {k:v for k,v in os.environ.items()
           if not k.startswith("BUFFER_") and k != "CREDENTIALS_DIRECTORY"}
    subprocess.run([sys.executable,str(ROOT/"render_reel.py"), "--mode","ore-siege",
                    "--seed",str(seed),"--theme",theme,
                    "--output",str(path)], cwd=ROOT, env=env, check=True, timeout=390)


def api_key(environ):
    value = environ.get("BUFFER_API_KEY")
    if value:
        return value.strip()
    if environ.get("CREDENTIALS_DIRECTORY"):
        return (Path(environ["CREDENTIALS_DIRECTORY"])/"buffer_key").read_text().strip()
    return None


def config(environ):
    org = environ.get("BUFFER_ORGANIZATION_ID", "")
    ids = {name: environ.get(key,"") for name,key in ROUTES.items()}
    if not org or not all(ids.values()) or len(set(ids.values())) != 2:
        raise PublishError("Set the Buffer organization and two distinct channel IDs. Use the channels command to find them.")
    return org, ids


def main(argv=None, env=None):
    env = os.environ if env is None else env
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=Path(env.get("XDG_STATE_HOME", Path.home()/".local/state"))/"ant-sim-buffer")
    commands = p.add_subparsers(dest="command",required=True)
    commands.add_parser("channels", help="list account organization and channel IDs without writing")
    for command in ("daily", "upload"):
        parser = commands.add_parser(command)
        parser.add_argument("--mode", choices=("dry-run", "draft", "queue"), default="dry-run")
        parser.add_argument("--title", default="Pick a Color. Last Ant Colony Standing Wins.")
        parser.add_argument("--caption", default="Pick a color before the ants move. Which colony wins? #AntSimulation #PixelArt")
        parser.add_argument("--slot", choices=("auto",*SLOTS), default="auto" if command=="daily" else "noon")
        if command == "daily":
            parser.add_argument("--plan-only", action="store_true", help="offline: show slot and candidates without rendering")
            parser.add_argument("--seed", type=int, help="fixed seed for a dry run or unscheduled draft")
        else:
            parser.add_argument("file", type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == "channels":
            api = Buffer(api_key(env))
            for org in api.organizations():
                print(f"{org['name']}  organization={org['id']}")
                for c in api.channels(org["id"]):
                    if c["service"] in ROUTES:
                        print(f"  {c['service']}: {c['name']}  channel={c['id']}  type={c['type']}")
            return 0
        live = args.mode == "queue"
        if live and env.get("BUFFER_ENABLE_QUEUE") != "1":
            raise PublishError("Live scheduling is disabled. Set BUFFER_ENABLE_QUEUE=1 after checking a draft.")
        if getattr(args,"plan_only",False) and args.mode != "dry-run":
            raise PublishError("--plan-only is offline; use dry-run mode.")
        if live and getattr(args,"seed",None) is not None:
            raise PublishError("Use --seed only for a dry run or draft.")
        now = now_mt()
        slot = choose_slot(now, args.slot if live or args.slot != "auto" else "noon", live=live)
        if slot is None:
            print("Outside today's preparation windows. No post will be scheduled.")
            return 0
        name, due = slot
        api = None
        if args.mode != "dry-run":
            api = Buffer(api_key(env))
            org, ids = config(env)
            channels = target_channels(api, org, ids, live=live)
        state = args.state.resolve()
        with state_lock(state):
            title = args.title
            if args.command == "daily":
                candidates = render_candidates(due.date(), name)
                print(f"{name}: {due:%Y-%m-%d %H:%M %Z} on Instagram and YouTube.")
                if args.plan_only:
                    print(f"Offline candidates: {candidates}; no network or video rendering.")
                    return 0
                run = state/"renders"
                run.mkdir(exist_ok=True)
                label = f"{due.date()}-{name}" if args.seed is None else f"preview-{args.seed}"
                proof, path = run/f"{label}.json", run/f"{label}.mp4"
                if proof.exists():
                    chosen = json.loads(proof.read_text())
                    seed,theme = chosen["seed"],chosen["theme"]
                else:
                    seed,theme,_ = choose_seed(candidates) if args.seed is None else (args.seed,"copper",None)
                    atomic_json(proof,{"seed":seed,"theme":theme})
                if not path.exists():
                    render(path,seed,theme)
                title = f"{title.rstrip('.')} | Ore Siege #{seed}"
                print(f"Rendered seed {seed}: {path}")
            else:
                path = args.file.resolve()
            if api is None:
                seconds = validate_video(path)
                print(f"Dry run: {seconds:.1f}s MP4 verified. No requests made and nothing posted.")
                return 0
            publish(api,org,channels,path,mode=args.mode,due=due,title=title,caption=args.caption,state=state,
                    made_for_kids=env.get("BUFFER_YOUTUBE_MADE_FOR_KIDS","0")=="1")
        return 0
    except (BufferError, PublishError, OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        print(f"Buffer publisher: {e}",file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
