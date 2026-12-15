"""Podcast Scout: every morning, find the best finance podcast moments to clip and send them to Telegram.

Steps: list each channel's recent uploads (yt-dlp) -> download English auto-captions with word timings ->
shortlist money-heavy windows -> Groq LLM picks complete <60s moments with a 3-second hook ->
timestamps are re-aligned to the caption word timings and quotes are taken verbatim from the captions -> Telegram.
"""
import datetime as dt
import html
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import traceback

import requests
import yaml

ROOT = pathlib.Path(__file__).resolve().parent
WORK = ROOT / "work"
WAT = dt.timezone(dt.timedelta(hours=1))
DRY = os.environ.get("DRY_RUN") == "1"
MODELS = [m for m in os.environ.get("GROQ_MODELS", "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b").split(",") if m]
BANNED = re.compile(r"onchain\s*capital", re.I)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ---------------------------------------------------------------- Telegram
def tg_send(text):
    if DRY:
        print("----- TELEGRAM -----\n" + text)
        return True
    tok, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", timeout=60, json={
        "chat_id": chat, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True})
    ok = r.ok and r.json().get("ok")
    if not ok:  # HTML problem: resend as plain text so the report never gets lost
        log("sendMessage HTML failed:", r.text[:300])
        plain = re.sub(r"<[^>]+>", "", text)
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", timeout=60, json={
            "chat_id": chat, "text": html.unescape(plain), "disable_web_page_preview": True})
        ok = r.ok and r.json().get("ok")
    log("sendMessage ok:", bool(ok))
    return bool(ok)


def tg_send_blocks(blocks):
    msgs, cur = [], ""
    for b in blocks:
        if len(b) > 4000:
            b = b[:3990] + "..."
        if cur and len(cur) + 2 + len(b) > 4096:
            msgs.append(cur)
            cur = b
        else:
            cur = (cur + "\n\n" + b) if cur else b
    if cur:
        msgs.append(cur)
    results = [tg_send(m) for m in msgs]
    return all(results)


# ---------------------------------------------------------------- yt-dlp
def ytdlp_base():
    cmd = ["yt-dlp", "--no-warnings", "--ignore-config"]
    if os.environ.get("YTDLP_JS_RUNTIME", "node"):
        cmd += ["--js-runtimes", os.environ.get("YTDLP_JS_RUNTIME", "node")]
    clients = os.environ.get("YT_PLAYER_CLIENTS", "").strip()
    if clients:
        cmd += ["--extractor-args", f"youtube:player_client={clients}"]
    return cmd


BLOCK_HINTS = ("Sign in to confirm", "not a bot", "HTTP Error 403", "This content isn")


def run_ytdlp(args, timeout=180, tries=3):
    out = None
    for i in range(tries):
        try:
            out = subprocess.run(ytdlp_base() + args, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            log("  yt-dlp timeout")
            continue
        err = out.stderr or ""
        if out.returncode == 0 or not ("429" in err or "Too Many Requests" in err):
            return out
        log(f"  429 from YouTube, waiting 20s (try {i + 1}/{tries})")
        time.sleep(20)
    return out


def why_failed(out):
    if out is None:
        return "timed out"
    err = (out.stderr or "").strip().splitlines()
    err = [l for l in err if "ERROR" in l] or err
    msg = (err[-1] if err else f"exit {out.returncode}")
    if any(h in msg for h in ("Sign in to confirm", "not a bot")):
        return "YouTube bot check (sign-in wall)"
    if "429" in msg:
        return "YouTube rate limit (429)"
    return msg[:160]


def list_recent(ch, cutoff):
    url = f"https://www.youtube.com/@{ch['handle']}/videos"
    n = int(ch.get("max_videos", 1))
    out = run_ytdlp(["--flat-playlist", "--extractor-args", "youtubetab:approximate_date", "-I", f"1:{n + 6}",
                     "--print", "%(id)s\t%(upload_date)s\t%(timestamp)s\t%(duration)s\t%(title)s", url], timeout=120)
    if out is None or out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(why_failed(out))
    vids = []
    for line in out.stdout.strip().splitlines():
        p = line.split("\t")
        if len(p) < 5:
            continue
        vid, ud, tsv, dur, title = p[0], p[1], p[2], p[3], "\t".join(p[4:])
        try:
            d = float(dur)
        except ValueError:
            d = 0
        if d and d < 60 * float(ch.get("min_minutes", 0)):
            continue
        if BANNED.search(title):
            continue
        when = None
        if tsv not in ("NA", "None", ""):
            when = dt.datetime.fromtimestamp(float(tsv), dt.timezone.utc)
        elif re.fullmatch(r"\d{8}", ud):
            when = dt.datetime.strptime(ud, "%Y%m%d").replace(tzinfo=dt.timezone.utc)
        if when is None or when < cutoff - dt.timedelta(hours=24):  # approximate dates: leave slack, exact check later
            continue
        vids.append({"id": vid, "title": title, "duration": d, "approx": when, "channel": ch["name"]})
        if len(vids) >= n:
            break
    return vids


def ts(s):
    h, m, r = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(r)


def clean_text(t):
    t = html.unescape(re.sub(r"<[^>]+>", "", t)).replace("\xa0", " ")
    return re.sub(r"\[\s*__\s*\]", "[bleep]", t)


def vtt_words(path):
    """Word-level timings from YouTube auto-caption VTT (<c> tags). Falls back to cue level."""
    txt = path.read_text(encoding="utf8")
    out, seen = [], set()
    blocks = txt.split("\n\n")
    for b in blocks:
        m = re.search(r"(\d+:\d+:\d+\.\d+) --> (\d+:\d+:\d+\.\d+)", b)
        if not m:
            continue
        st = ts(m.group(1))
        for line in b.split("\n")[1:]:
            if "<c>" not in line:
                continue
            cur = st
            for part in re.split(r"(<\d+:\d+:\d+\.\d+>)", line):
                t = re.match(r"<(\d+:\d+:\d+\.\d+)>", part)
                if t:
                    cur = ts(t.group(1))
                    continue
                for w in clean_text(part).split():
                    k = (round(cur, 2), w)
                    if k not in seen:
                        seen.add(k)
                        out.append((cur, w))
    if out:
        return sorted(out, key=lambda x: x[0]), True
    # cue-level fallback: spread each new line's words across the cue
    prev = ""
    for b in blocks:
        m = re.search(r"(\d+:\d+:\d+\.\d+) --> (\d+:\d+:\d+\.\d+)", b)
        if not m:
            continue
        st, en = ts(m.group(1)), ts(m.group(2))
        for line in b.split("\n")[1:]:
            line = clean_text(line).strip()
            if not line or line == prev or line in prev:
                continue
            prev = line
            ws = line.split()
            for i, w in enumerate(ws):
                out.append((st + (en - st) * i / max(1, len(ws)), w))
    return out, False


def fetch_captions(v):
    """Returns (words, exact_word_timing, upload_datetime_or_None, source)."""
    vid = v["id"]
    base = WORK / vid
    last = None
    for lang in ("en-orig", "en"):
        out = run_ytdlp(["--skip-download", "--write-auto-subs", "--sub-format", "vtt", "--sub-langs", lang,
                         "-o", str(base), "--print-to-file", "%(upload_date)s|%(timestamp)s|%(channel)s",
                         str(WORK / f"{vid}.meta"), f"https://www.youtube.com/watch?v={vid}"], timeout=240)
        last = out
        files = sorted(WORK.glob(f"{vid}*.vtt"))
        if files:
            words, exact = vtt_words(files[0])
            when = None
            meta = WORK / f"{vid}.meta"
            if meta.exists():
                ud, tsv, _ = (meta.read_text().strip().splitlines() or ["||"])[-1].split("|", 2)
                if tsv not in ("NA", ""):
                    when = dt.datetime.fromtimestamp(float(tsv), dt.timezone.utc)
                elif re.fullmatch(r"\d{8}", ud):
                    when = dt.datetime.strptime(ud, "%Y%m%d").replace(tzinfo=dt.timezone.utc)
            if words:
                return words, exact, when, "yt-dlp " + lang
        if out is not None and out.returncode != 0:
            break  # a hard error (bot check etc.) won't be fixed by asking for another language
        time.sleep(3)
    reason = why_failed(last) if (last is not None and last.returncode != 0) else "no English auto-captions"
    # fallback: youtube-transcript-api (segment timings only)
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        tr = YouTubeTranscriptApi().fetch(vid, languages=["en", "en-US", "en-GB"])
        words = []
        for s in tr:
            ws = s.text.replace("\n", " ").split()
            for i, w in enumerate(ws):
                words.append((s.start + s.duration * i / max(1, len(ws)), w))
        if words:
            return words, False, None, "youtube-transcript-api"
    except Exception as e:  # noqa: BLE001
        reason += f"; transcript-api: {type(e).__name__}: {str(e).splitlines()[0][:120] if str(e) else ''}"
    raise RuntimeError(reason)


# ---------------------------------------------------------------- shortlist + LLM
MONEY = re.compile(r"(\$|dollar|million|billion|thousand|\d+k\b|money|rich|broke|debt|lost|losing|invest|profit|revenue|"
                   r"salary|bankrupt|net worth|crash|sold|bought|paid|cost|price|wealth|stock|bitcoin|crypto|business|"
                   r"company|mistake|secret|truth|honestly|fired|quit|cash|income|tax|rent|house|market|fund|deal|"
                   r"percent|%|valuation|raise|equity|loan|retire)", re.I)


def norm(w):
    return re.sub(r"[^a-z0-9$%']", "", w.lower())


def fmt(t):
    t = max(0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return (f"{int(h)}:{int(m):02d}:{s:04.1f}" if h else f"{int(m)}:{s:04.1f}")


def windows(words, n=6, span=75.0):
    cands = []
    i = 0
    while i < len(words):
        t0 = words[i][0]
        j = i
        while j < len(words) and words[j][0] - t0 < span:
            j += 1
        seg = words[i:j]
        if len(seg) > 40:
            score = sum(1 for _, w in seg if MONEY.search(w)) / len(seg)
            cands.append((score, i, j))
        i += 25
    cands.sort(reverse=True)
    picked = []
    for sc, i, j in cands:
        if all(j <= a or i >= b for _, a, b in picked):
            picked.append((sc, i, j))
        if len(picked) >= n:
            break
    out = []
    for _, i, j in sorted(picked, key=lambda x: x[1]):
        a = max(0, i - 25)
        b = min(len(words), j + 25)
        out.append((a, b))
    return out


def window_text(words, a, b):
    parts = []
    for k in range(a, b):
        if (k - a) % 8 == 0:
            parts.append(f"[{fmt(words[k][0])}]")
        parts.append(words[k][1])
    return " ".join(parts)


PROMPT = """You are an elite short-form podcast clipper for a finance/business/wealth audience (US/UK viewers on TikTok, YouTube Shorts and X).
Below are caption excerpts (auto-captions, no punctuation, no speaker labels) from one podcast episode. [m:ss] markers are timestamps.

Episode: {title}
Channel: {channel}

{body}

Find at most 2 moments that would make an exceptional standalone clip. A moment qualifies ONLY if ALL are true:
- Between 20 and 55 seconds long (people speak about 2.5 words per second, so roughly 50-140 words). Use the [m:ss] markers to check the length.
- Its first 3 seconds alone are a hook: a bold claim, a number, a confession or a question that makes a finance viewer stop scrolling, and it makes sense without earlier context (it must not open with "and", "so", "but", or a "he/she/that/this/it" that points back to something earlier).
- It is a complete thought with a payoff at the end (not cut mid-idea).
- It has money stakes (amounts, losses, wins, deals, prices) or is a candid finance/business revelation or confession.
If nothing qualifies, return an empty list. Be strict; quality over quantity.

Return JSON only:
{{"moments": [{{
  "start_phrase": "the first 6-10 words of the moment, copied EXACTLY from the excerpt text",
  "end_phrase": "the last 6-10 words of the moment, copied EXACTLY from the excerpt text",
  "headline": "a punchy on-screen headline for the first 3 seconds, max 8 words, no emoji",
  "why": "one line on why it will hold finance viewers",
  "platform": "TikTok, YouTube Shorts or X",
  "speaker": "the speaker's name ONLY if the excerpt or title explicitly says who is talking, else null",
  "score": 1-10
}}]}}"""


def groq(prompt):
    key = os.environ["GROQ_API_KEY"]
    last = ""
    for model in MODELS:
        for attempt in range(4):
            body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3,
                    "max_completion_tokens": 3000, "response_format": {"type": "json_object"}}
            if model.startswith("openai/gpt-oss"):
                body["reasoning_effort"] = "medium"
            try:
                r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=120,
                                  headers={"Authorization": f"Bearer {key}"}, json=body)
            except requests.RequestException as e:
                last = str(e)[:150]
                time.sleep(5)
                continue
            if r.status_code == 429:
                wait = min(60, float(r.headers.get("retry-after", "20") or 20) + 1)
                log(f"  Groq 429 on {model}, waiting {wait:.0f}s")
                time.sleep(wait)
                continue
            if not r.ok:
                last = f"{model}: HTTP {r.status_code} {r.text[:150]}"
                break
            try:
                return json.loads(r.json()["choices"][0]["message"]["content"]), model
            except (KeyError, ValueError) as e:
                last = f"{model}: bad JSON ({e})"
                break
    raise RuntimeError("Groq failed: " + last)


def find_phrase(words, phrase, lo, hi, from_end=False):
    toks = [norm(t) for t in phrase.split() if norm(t)]
    if len(toks) < 3:
        return None
    best, best_i = 0, None
    nw = [norm(w) for _, w in words]
    for p in range(lo, max(lo, hi - len(toks) + 1)):
        hits = sum(1 for k, t in enumerate(toks) if p + k < len(nw) and nw[p + k] == t)
        if hits > best or (hits == best and from_end and best_i is not None):
            best, best_i = hits, p
    if best_i is None or best < 0.7 * len(toks):
        return None
    return best_i + len(toks) - 1 if from_end else best_i


def analyse(v, words, exact):
    wins = windows(words)
    if not wins:
        return []
    body = "\n\n".join(f"EXCERPT {n + 1}:\n{window_text(words, a, b)}" for n, (a, b) in enumerate(wins))
    data, model = groq(PROMPT.format(title=v["title"], channel=v["channel"], body=body))
    log("  LLM:", json.dumps(data)[:600])
    moments = []
    for m in (data.get("moments") or [])[:3]:
        try:
            sp, ep = str(m.get("start_phrase", "")), str(m.get("end_phrase", ""))
            s = e = None
            for a, b in wins:
                s = find_phrase(words, sp, a, b)
                if s is not None:
                    e = find_phrase(words, ep, s, min(len(words), s + 400), from_end=True)
                    break
            if s is None or e is None or e <= s:
                log("  dropped (quote not found verbatim in captions):", sp[:60])
                continue
            t0 = words[s][0]
            t1 = words[e + 1][0] if e + 1 < len(words) and words[e + 1][0] - words[e][0] < 1.5 else words[e][0] + 0.6
            dur = t1 - t0
            if dur >= 60 or dur < 15:
                log(f"  dropped (length {dur:.1f}s):", sp[:60])
                continue
            hook = " ".join(w for t, w in words[s:e + 1] if t < t0 + 3.0)
            quote = " ".join(w for _, w in words[s:e + 1])
            flags = []
            spk = m.get("speaker")
            if spk and isinstance(spk, str) and spk.lower() != "null":
                last = spk.split()[-1].lower()
                text_blob = (v["title"] + " " + " ".join(w for _, w in words[max(0, s - 300):e + 1])).lower()
                if last in text_blob:
                    flags.append(f"Speaker probably {spk} (named in the title/captions, not confirmed on camera)")
                else:
                    flags.append("Speaker not verified, check on video")
            else:
                flags.append("Speaker not named in captions, check on video")
            if not exact:
                flags.append("Timestamps approximate (no word-level captions), check the cut")
            moments.append({**v, "t0": t0, "t1": t1, "dur": dur, "hook": hook, "quote": quote,
                            "end_words": " ".join(w for _, w in words[max(s, e - 7):e + 1]),
                            "headline": str(m.get("headline", ""))[:80], "why": str(m.get("why", ""))[:220],
                            "platform": str(m.get("platform", ""))[:30], "score": float(m.get("score") or 0),
                            "flags": flags, "model": model})
        except Exception as ex:  # noqa: BLE001
            log("  moment error:", ex)
    return moments


# ---------------------------------------------------------------- report
def esc(s):
    return html.escape(str(s), quote=False)


def pick_block(n, p):
    link = f"https://www.youtube.com/watch?v={p['id']}&t={int(p['t0'])}s"
    when = p.get("published")
    date_s = when.astimezone(WAT).strftime("%a %d %b %Y") if when else "unknown"
    if p.get("date_flag"):
        p["flags"].append(p["date_flag"])
    lines = [
        f"<b>{n}. {esc(p['headline'] or 'Pick')}</b>",
        f"🎙 {esc(p['channel'])}",
        f"📺 {esc(p['title'])}",
        f"📅 Published {date_s}",
        f"⏱ {fmt(p['t0'])} - {fmt(p['t1'])} ({p['dur']:.0f}s)  <a href=\"{link}\">open at {fmt(p['t0']).split('.')[0]}</a>",
        f"🪝 Hook (first 3s, verbatim): \"{esc(p['hook'])}\"",
        f"🔚 Ends on: \"...{esc(p['end_words'])}\"",
        f"🧠 3s headline: {esc(p['headline'])}",
        f"💡 Why: {esc(p['why'])}",
        f"📱 Best on: {esc(p['platform'])}",
        f"⚠️ {esc('; '.join(p['flags']))}",
    ]
    return "\n".join(lines)


def main():
    cfg = yaml.safe_load((ROOT / "channels.yml").read_text())
    WORK.mkdir(exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    hours = float(os.environ.get("LOOKBACK_HOURS") or cfg.get("lookback_hours", 72))
    cutoff = now - dt.timedelta(hours=hours)
    chans = [c for c in cfg["channels"] if not BANNED.search(c["name"] + c["handle"])]
    failed, vids = [], []
    for ch in chans:
        try:
            got = list_recent(ch, cutoff)
            log(f"{ch['name']}: {len(got)} recent")
            vids += got
        except Exception as e:  # noqa: BLE001
            log(f"{ch['name']}: LIST FAILED {e}")
            failed.append(f"{ch['name']} (list: {e})")
        time.sleep(1)
    vids.sort(key=lambda v: v["approx"], reverse=True)
    vids = vids[: int(cfg.get("max_videos_total", 14))]
    picks, scanned, blocked = [], 0, 0
    for v in vids:
        log(f"> {v['channel']} | {v['title'][:70]}")
        try:
            words, exact, when, src = fetch_captions(v)
        except Exception as e:  # noqa: BLE001
            log("  captions failed:", e)
            failed.append(f"{v['channel']} ({e})")
            if "bot check" in str(e):
                blocked += 1
            time.sleep(int(os.environ.get("CAPTION_PAUSE", "8")))
            continue
        if when is not None and when < cutoff:
            log("  older than lookback after exact date check, skipped")
            continue
        v["published"] = when or v["approx"]
        if when is None:
            v["date_flag"] = "Publish date approximate"
        scanned += 1
        log(f"  {len(words)} words via {src}")
        try:
            got = analyse(v, words, exact)
            log(f"  {len(got)} moment(s)")
            picks += got
        except Exception as e:  # noqa: BLE001
            log("  analysis failed:", e)
            failed.append(f"{v['channel']} (analysis: {e})")
        time.sleep(int(os.environ.get("CAPTION_PAUSE", "8")))  # pace YouTube requests to avoid bot checks
    # rank: best per episode first, then fill
    picks.sort(key=lambda p: p["score"], reverse=True)
    top, used = [], set()
    for p in picks:
        if p["id"] not in used:
            top.append(p)
            used.add(p["id"])
    for p in picks:
        if p not in top:
            top.append(p)
    top = top[: int(cfg.get("picks", 5))]

    today = now.astimezone(WAT).strftime("%a %d %b %Y")
    head = (f"<b>🎙 Podcast Scout · {today}</b>\n"
            f"Finance podcast moments to clip (episodes from the last {hours:.0f}h). "
            f"Scanned {scanned} episode(s) from {len(chans)} channels.")
    blocks = [head]
    if top:
        blocks += [pick_block(i + 1, p) for i, p in enumerate(top)]
        blocks.append("Quotes and hooks are copied from YouTube's auto-captions, so give each one a quick listen before posting. "
                      "Timestamps come from the caption word timings.")
    else:
        reason = ("YouTube blocked the GitHub server from reading captions (bot check)" if blocked and not scanned
                  else "no captions could be read" if not scanned
                  else "nothing passed the bar today (under 60s, standalone 3s hook, complete thought, money stakes)")
        blocks.append(f"No picks today: {esc(reason)}.")
    if failed:
        blocks.append("<i>Couldn't check: " + esc("; ".join(failed))[:1500] + "</i>")
    ok = tg_send_blocks(blocks)
    (WORK / "picks.json").write_text(json.dumps([{k: (str(v) if isinstance(v, dt.datetime) else v) for k, v in p.items()} for p in top], indent=1))
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        try:
            tg_send("🎙 Podcast Scout hit an error and couldn't finish today's report: " + esc(f"{type(e).__name__}: {e}")[:600]
                    + "\nCheck the Actions tab in the podcast-scout repo.")
        finally:
            sys.exit(1)
