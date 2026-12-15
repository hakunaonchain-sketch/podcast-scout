"""Podcast Scout: every morning, find the best finance podcast moments to clip and send them to Telegram.

Route: podcast RSS audio (not bot-blocked) -> ffmpeg cut of ~15 min -> Groq Whisper word timestamps -> LLM picks.

Steps: read each show's RSS feed -> stream ~15 min of each new episode's audio -> Groq Whisper word timings ->
shortlist money-heavy windows -> Groq LLM picks complete <60s moments with a 3-second hook ->
timestamps re-aligned to the word timings, quotes copied verbatim from the transcript -> match the YouTube video -> Telegram.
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


# ---------------------------------------------------------------- podcast RSS + Groq Whisper
UA = {"User-Agent": "Mozilla/5.0 (PodcastScout; +https://github.com/hakunaonchain-sketch/podcast-scout)"}
NS = {"itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}


def parse_duration(s):
    s = (s or "").strip()
    if not s:
        return 0
    if s.isdigit():
        return int(s)
    p = [float(x) for x in s.split(":") if x.replace(".", "").isdigit()]
    tot = 0
    for x in p:
        tot = tot * 60 + x
    return tot


def list_recent(show, cutoff):
    import email.utils
    import xml.etree.ElementTree as ET
    r = requests.get(show["rss"], headers=UA, timeout=60)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    eps = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        enc = it.find("enclosure")
        if enc is None or not enc.get("url") or BANNED.search(title):
            continue
        try:
            when = email.utils.parsedate_to_datetime(it.findtext("pubDate") or "")
            if when.tzinfo is None:
                when = when.replace(tzinfo=dt.timezone.utc)
        except (TypeError, ValueError):
            continue
        if when < cutoff:
            continue
        dur = parse_duration(it.findtext("itunes:duration", default="", namespaces=NS))
        if dur and dur < 60 * float(show.get("min_minutes", 15)):
            continue
        eps.append({"id": re.sub(r"\W+", "", (it.findtext("guid") or title))[-40:] or str(len(eps)), "title": title,
                    "duration": dur, "published": when, "channel": show["name"], "audio": enc.get("url"),
                    "link": (it.findtext("link") or "").strip(), "show": show})
    eps.sort(key=lambda e: e["published"], reverse=True)
    return eps[: int(show.get("max_episodes", 1))]


def cut_audio(ep, start, length, path):
    """Stream only the needed part of the episode and squash it to 32 kbps mono (small upload, same words)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-user_agent", UA["User-Agent"],
           "-ss", str(start), "-t", str(length), "-i", ep["audio"], "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if out.returncode != 0 or not path.exists() or path.stat().st_size < 20000:
        raise RuntimeError("audio download failed: " + (out.stderr.strip().splitlines() or ["empty file"])[-1][:150])


WHISPER_STATE = {"remaining": None, "limit": 1800.0, "at": 0.0}


def parse_reset(s):
    """Groq reset headers look like '2m0s', '1h2m3.5s', '450ms' or '12s'."""
    s = (s or "").strip()
    if not s:
        return 0.0
    tot = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", s):
        tot += float(num) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return tot


def whisper(path, seconds):
    """Transcribe and return (words, segments). Stays under Groq's hourly audio limit, which ClipCut shares."""
    key = os.environ["GROQ_API_KEY"]
    st = WHISPER_STATE
    for attempt in range(6):
        if st["remaining"] is not None:
            est = st["remaining"] + (time.time() - st["at"]) * st["limit"] / 3600.0
            need = seconds + float(os.environ.get("WHISPER_RESERVE_SECONDS", "120"))
            if est < need:
                wait_needed = (need - est) * 3600.0 / st["limit"] + 5
                if st.get("waited", 0) + wait_needed > float(os.environ.get("WHISPER_WAIT_BUDGET_MIN", "75")) * 60:
                    raise RuntimeError("skipped to stay within Groq's hourly Whisper limit (shared with ClipCut); will be covered another day")
                st["waited"] = st.get("waited", 0) + wait_needed
                wait = min(1800, (need - est) * 3600.0 / st["limit"] + 5)
                log(f"  Whisper budget ~{est:.0f}s left this hour, waiting {wait:.0f}s so ClipCut keeps headroom")
                time.sleep(wait)
                st["remaining"] = None
        with open(path, "rb") as f:
            r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions", timeout=300,
                              headers={"Authorization": f"Bearer {key}"},
                              files={"file": (path.name, f, "audio/mpeg")},
                              data=[("model", os.environ.get("WHISPER_MODEL", "whisper-large-v3-turbo")), ("language", "en"),
                                    ("response_format", "verbose_json"), ("timestamp_granularities[]", "word"),
                                    ("timestamp_granularities[]", "segment"), ("temperature", "0")])
        try:
            st["limit"] = float(r.headers.get("x-ratelimit-limit-audio-seconds", st["limit"]))
            st["remaining"] = float(r.headers["x-ratelimit-remaining-audio-seconds"])
            st["at"] = time.time()
        except (KeyError, ValueError):
            st["remaining"] = None
        if r.status_code == 429:
            wait = parse_reset(r.headers.get("retry-after")) or parse_reset(r.headers.get("x-ratelimit-reset-audio-seconds")) or 60
            wait = min(1900, wait + 5)
            log(f"  Whisper 429, waiting {wait:.0f}s")
            if st.get("waited", 0) + wait > float(os.environ.get("WHISPER_WAIT_BUDGET_MIN", "75")) * 60:
                raise RuntimeError("Whisper rate limit (429) and the wait budget for this run is used up")
            st["waited"] = st.get("waited", 0) + wait
            time.sleep(wait)
            st["remaining"] = None
            continue
        if not r.ok:
            raise RuntimeError(f"Whisper HTTP {r.status_code}: {r.text[:150]}")
        j = r.json()
        return j.get("words") or [], j.get("segments") or []
    raise RuntimeError("Whisper rate limit (429) kept repeating")


def transcribe(ep):
    """Returns (words, starts, ends): word list [(seconds_into_episode_audio, word)] plus sentence-start/end word indexes."""
    show = ep["show"]
    skip = float(show.get("skip_minutes", 4)) * 60
    length = float(show.get("scan_minutes", 0) or CFG.get("scan_minutes", 28)) * 60
    if ep["duration"] and skip + length > ep["duration"]:
        skip = max(0, ep["duration"] - length)
        length = min(length, ep["duration"]) if ep["duration"] else length
    path = WORK / f"{ep['id']}.mp3"
    cut_audio(ep, skip, length, path)
    ws, segs = whisper(path, length)
    ep["scanned"] = (skip, skip + length)
    words, wends = [], []
    for w in ws:
        t = str(w.get("word", "")).strip()
        if t:
            words.append((skip + float(w["start"]), t))
            wends.append(skip + float(w.get("end", w["start"])))
    starts, ends = set(), set()
    ABBR = re.compile(r"\b(Mr|Mrs|Ms|Dr|St|vs|etc|Jr|Sr|U\.S|Inc|No)\.$", re.I)

    def punct_end(i):
        return bool(re.search(r"[.!?][\"')\]]*$", words[i][1])) and not ABBR.search(words[i][1])

    # Segment starts that continue the previous sentence (previous word has no end punctuation and no real pause)
    # are mid-sentence splits, so they don't count as sentence starts.
    seg_starts, seg_ends = set(), set()
    wt = [t for t, _ in words]
    for sg in segs:
        a_, b_ = skip + float(sg["start"]), skip + float(sg["end"])
        k = next((i for i, t in enumerate(wt) if t >= a_ - 0.05), None)
        if k is not None:
            seg_starts.add(k)
        k2 = max((i for i, t in enumerate(wt) if wt[i] < b_ + 0.05), default=None)
        if k2 is not None:
            seg_ends.add(k2)

    def boundary_before(i):
        """True if word i begins a new sentence."""
        if i == 0:
            return True
        if punct_end(i - 1):
            return True
        gap = words[i][0] - wends[i - 1]
        return gap >= 1.0 and (i in seg_starts or words[i][1][:1].isupper())

    for i in range(len(words)):
        if boundary_before(i):
            starts.add(i)
            if i > 0:
                ends.add(i - 1)
        if punct_end(i):
            ends.add(i)
    for i in seg_ends:  # a segment end is a sentence end only if the next word starts a sentence
        if i + 1 >= len(words) or (i + 1) in starts:
            ends.add(i)
    if words:
        starts.add(0)
        ends.add(len(words) - 1)
    ep["wends"] = wends
    return words, sorted(starts), sorted(ends)


def snap_to_sentences(words, starts, ends, s, e):
    """Move start back to the sentence start and end forward to the sentence end. Returns (s, e) or None."""
    if s not in starts:
        prev = [k for k in starts if k <= s]
        if prev:
            s = prev[-1]
    if e not in ends:
        nxt = [k for k in ends if k >= e]
        if nxt:
            e = nxt[0]
    def dur(a, b):
        return words[b][0] - words[a][0] + 0.6
    # too long after snapping: pull the end back to an earlier sentence end, keeping the LLM's core idea if possible
    while dur(s, e) >= 59:
        prev = [k for k in ends if s < k < e]
        if not prev:
            return None
        e = prev[-1]
    if dur(s, e) < 15:
        return None  # too short to be a clip; don't pad it with unrelated sentences
    if not (15 <= dur(s, e) < 60):
        return None
    return s, e


# ---------------------------------------------------------------- YouTube match (listing works on GitHub; captions don't)
YT_CACHE = {}


def yt_uploads(handle):
    if handle in YT_CACHE:
        return YT_CACHE[handle]
    try:
        out = subprocess.run(["yt-dlp", "--ignore-config", "--no-warnings", "--flat-playlist", "-I", "1:25",
                              "--print", "%(id)s\t%(title)s", f"https://www.youtube.com/@{handle}/videos"],
                             capture_output=True, text=True, timeout=120)
        res = [l.split("\t", 1) for l in out.stdout.strip().splitlines() if "\t" in l]
    except Exception:  # noqa: BLE001
        res = []
    YT_CACHE[handle] = res
    return res


def title_tokens(t):
    stop = {"the", "a", "an", "and", "of", "to", "in", "on", "with", "for", "is", "how", "why", "what", "you", "your", "i", "my", "it", "ep", "episode", "podcast", "part"}
    return {w for w in re.findall(r"[a-z0-9$]+", t.lower()) if w not in stop and len(w) > 1}


def ep_numbers(t):
    return set(re.findall(r"(?:\bep\.?|\bepisode|#)\s*(\d{1,4})\b", t.lower()))


def guest_names(t):
    """Capitalised name pairs in the title, e.g. 'Todd Combs', plus the name after '|' or 'with'."""
    names = set()
    for m in re.finditer(r"\b([A-Z][a-z]+)\s+([A-Z][a-z]+)\b", t):
        names.add((m.group(1) + " " + m.group(2)).lower())
    return names


def match_youtube(ep):
    import difflib
    handle = ep["show"].get("youtube")
    if not handle:
        return None
    a_title = ep["title"]
    a, a_nums, a_names = title_tokens(a_title), ep_numbers(a_title), guest_names(a_title)
    best, best_id, best_title = 0.0, None, ""
    for vid, title in yt_uploads(handle):
        b = title_tokens(title)
        if not a or not b:
            continue
        overlap = len(a & b) / min(len(a), len(b))
        fuzzy = difflib.SequenceMatcher(None, a_title.lower(), title.lower()).ratio()
        score = 0.6 * overlap + 0.4 * fuzzy
        if a_nums and a_nums & ep_numbers(title):
            score += 0.3
        if a_names and a_names & guest_names(title):
            score += 0.25
        if score > best:
            best, best_id, best_title = score, vid, title
    if best >= 0.62:
        log(f"  YouTube title match ({best:.2f}): {best_title[:70]}")
        return best_id
    return None


# ---------------------------------------------------------------- shortlist + LLM
MONEY = re.compile(r"(\$|dollar|million|billion|thousand|\d+k\b|money|rich|broke|debt|lost|losing|invest|profit|revenue|"
                   r"salary|bankrupt|net worth|crash|sold|bought|paid|cost|price|wealth|stock|bitcoin|crypto|business|"
                   r"company|mistake|secret|truth|honestly|fired|quit|cash|income|tax|rent|house|market|fund|deal|"
                   r"percent|%|valuation|raise|equity|loan|retire)", re.I)


AD = re.compile(r"(slash\s+\w+|promo code|use code|sponsor|brought to you by|\.com/|dot com slash|% off|percent off|free trial|link in the description)", re.I)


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
Below are transcript excerpts (automatic transcript, no speaker labels) from one podcast episode. [m:ss] markers are timestamps.

Episode: {title}
Channel: {channel}

{body}

Find at most 2 moments that would make an exceptional standalone clip. A moment qualifies ONLY if ALL are true:
- Between 20 and 55 seconds long (people speak about 2.5 words per second, so roughly 50-140 words). Use the [m:ss] markers to check the length.
- Its first 3 seconds alone are a hook: a bold claim, a number, a confession or a question that makes a finance viewer stop scrolling, and it makes sense without earlier context (it must not open with "and", "so", "but", or a "he/she/that/this/it" that points back to something earlier).
- It is a complete thought with a payoff at the end (not cut mid-idea).
- It has money stakes (amounts, losses, wins, deals, prices) or is a candid finance/business revelation or confession.
- It is ENTERTAINING for a general finance viewer: real stakes (money won, lost or at risk), a surprise or counterintuitive claim, a bold prediction, or a candid personal confession or story. It must end on a clear payoff (the result, the lesson or the punchline).
- start_phrase must be the FIRST words of a sentence, and end_phrase must be the LAST words of a sentence.
REJECT (do not return) moments that are dry or jargon-only: portfolio allocations, fund mechanics, technical explanations, market commentary without stakes, definitions, sponsor reads, or anything a viewer would find boring without the rest of the episode.
Never pick an ad, sponsor read, promo code or self-promotion. If nothing qualifies, return an empty list. Be strict; quality over quantity.

Return JSON only:
{{"moments": [{{
  "start_phrase": "the first 6-10 words of the moment, copied EXACTLY from the excerpt text",
  "end_phrase": "the last 6-10 words of the moment, copied EXACTLY from the excerpt text",
  "headline": "a punchy on-screen headline for the first 3 seconds, max 8 words, no emoji",
  "why": "one line on why it will hold finance viewers",
  "platform": "TikTok, YouTube Shorts or X",
  "speaker": "the speaker's name ONLY if the excerpt or title explicitly says who is talking, else null",
  "score": 1-10,
  "kind": "stakes, surprise, confession or prediction"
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
        # the LLM sometimes quotes only part of a phrase; fall back to fuzzy alignment
        import difflib
        span = len(toks)
        fb, fp = 0.0, None
        for p in range(lo, max(lo, hi - 2)):
            r = difflib.SequenceMatcher(None, toks, nw[p:p + span], autojunk=False).ratio()
            if r > fb or (r == fb and from_end and fp is not None):
                fb, fp = r, p
        if fp is None or fb < 0.75:
            return None
        best_i = fp
    if from_end:
        # last phrase word: walk the phrase against the transcript to find where it really ends
        j, last = 0, best_i
        for k in range(best_i, min(len(nw), best_i + len(toks) + 3)):
            if j < len(toks) and nw[k] == toks[j]:
                j += 1
                last = k
                if j == len(toks):
                    break
        return last if j >= 0.6 * len(toks) else best_i + len(toks) - 1
    return best_i


def analyse(v, words, exact, starts=None, ends=None):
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
                log("  dropped (quote not found verbatim in transcript):", sp[:60])
                continue
            if starts is not None:
                snapped = snap_to_sentences(words, starts, ends, s, e)
                if snapped is None:
                    log("  dropped (can't fit 15-59s on sentence boundaries):", sp[:60])
                    continue
                if snapped != (s, e):
                    log(f"  snapped to sentences: {fmt(words[s][0])} -> {fmt(words[snapped[0]][0])}, end {fmt(words[e][0])} -> {fmt(words[snapped[1]][0])}")
                s, e = snapped
            t0 = words[s][0]
            wends = v.get("wends") or []
            t1 = wends[e] + 0.25 if e < len(wends) else words[e][0] + 0.6
            if e + 1 < len(words):
                t1 = min(t1, words[e + 1][0]) if words[e + 1][0] > t0 else t1
            dur = t1 - t0
            if dur >= 60 or dur < 15:
                log(f"  dropped (length {dur:.1f}s):", sp[:60])
                continue
            if AD.search(" ".join(w for _, w in words[s:e + 1])):
                log("  dropped (sponsor/ad read):", sp[:60])
                continue
            hook = " ".join(w for t, w in words[s:e + 1] if t < t0 + 3.0)
            quote = " ".join(w for _, w in words[s:e + 1])
            flags = []
            spk = m.get("speaker")
            if spk and isinstance(spk, str) and spk.lower() != "null":
                last = spk.split()[-1].lower()
                text_blob = (v["title"] + " " + " ".join(w for _, w in words[max(0, s - 300):e + 1])).lower()
                if last in text_blob:
                    flags.append(f"Speaker probably {spk} (named in the title/transcript, not confirmed on camera)")
                else:
                    flags.append("Speaker not verified, check on video")
            else:
                flags.append("Speaker not named in the transcript, check on video")
            if not exact:
                flags.append("Timestamps approximate (no word-level captions), check the cut")
            first = norm(words[s][1])
            if first in ("and", "but", "so", "because", "this", "that", "these", "those", "he", "she", "they", "it"):
                flags.append(f"Opens with '{words[s][1]}', which may point back to earlier context; check the opening")
            moments.append({**{k: x for k, x in v.items() if k != "wends"}, "t0": t0, "t1": t1, "dur": dur, "hook": hook, "quote": quote,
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
    when = p["published"].astimezone(WAT).strftime("%a %d %b %Y")
    t = int(p["t0"])
    if p.get("yt"):
        link = f"<a href=\"https://www.youtube.com/watch?v={p['yt']}&t={t}s\">YouTube at {fmt(p['t0']).split('.')[0]}</a> (audio time; the video can be offset by ads/intro, so check a few seconds either side)"
    else:
        link = "No matching YouTube upload found" + (f", <a href=\"{esc(p['link'])}\">episode page</a>" if p.get("link", "").startswith("http") else "")
        p["flags"].append("Find it on YouTube by episode title")
    lines = [
        f"<b>{n}. {esc(p['headline'] or 'Pick')}</b>",
        f"🎙 {esc(p['channel'])}",
        f"📺 {esc(p['title'])}",
        f"📅 Published {when}",
        f"⏱ {fmt(p['t0'])} - {fmt(p['t1'])} in the podcast audio ({p['dur']:.0f}s)",
        f"🔗 {link}",
        f"🪝 Hook (first 3s, verbatim): \"{esc(p['hook'])}\"",
        f"🔚 Ends on: \"...{esc(p['end_words'])}\"",
        f"🧠 3s headline: {esc(p['headline'])}",
        f"💡 Why: {esc(p['why'])}",
        f"📱 Best on: {esc(p['platform'])}",
        f"⚠️ {esc('; '.join(p['flags']))}",
    ]
    return "\n".join(lines)


CFG = {}


def main():
    CFG.update(yaml.safe_load((ROOT / "channels.yml").read_text()))
    WORK.mkdir(exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    hours = float(os.environ.get("LOOKBACK_HOURS") or CFG.get("lookback_hours", 72))
    cutoff = now - dt.timedelta(hours=hours)
    shows = [s for s in CFG["shows"] if not BANNED.search(s["name"] + s.get("rss", "") + str(s.get("youtube", "")))]
    failed, eps = [], []
    for s in shows:
        try:
            got = list_recent(s, cutoff)
            log(f"{s['name']}: {len(got)} new episode(s)")
            eps += got
        except Exception as e:  # noqa: BLE001
            log(f"{s['name']}: FEED FAILED {e}")
            failed.append(f"{s['name']} (feed: {str(e)[:80]})")
    # money-heavy titles first, then newest
    eps.sort(key=lambda e: (len(MONEY.findall(e["title"])), e["published"]), reverse=True)
    cap = int(CFG.get("max_episodes_total", 6))
    over_cap = eps[cap:]
    skipped = over_cap
    eps = eps[:cap]
    picks, scanned = [], 0
    budget_skipped, dry_streak, waited = [], 0, 0.0
    wait_budget = float(os.environ.get("WHISPER_WAIT_BUDGET_MIN", "75")) * 60
    for ep in eps:
        log(f"> {ep['channel']} | {ep['title'][:80]}")
        try:
            words, starts, ends = transcribe(ep)
        except Exception as e:  # noqa: BLE001
            log("  transcription failed:", e)
            failed.append(f"{ep['channel']} ({str(e)[:100]})")
            continue
        scanned += 1
        try:
            got_picks = analyse(ep, words, True, starts, ends)
        except Exception as e:  # noqa: BLE001
            log("  analysis failed:", e)
            failed.append(f"{ep['channel']} (analysis: {str(e)[:100]})")
            continue
        dry_streak = 0 if got_picks else dry_streak + 1
        # If the first two scanned episodes gave nothing usable, swap in the next-ranked episode(s) while budget allows
        if dry_streak >= 2 and over_cap and scanned + len(budget_skipped) < cap + 2:
            extra = over_cap.pop(0)
            log(f"  no picks from recent episodes, adding {extra['channel']} | {extra['title'][:60]}")
            eps.append(extra)
        a, b = ep["scanned"]
        log(f"  {len(words)} words ({fmt(a)}-{fmt(b)})")
        try:
            got = got_picks
            log(f"  {len(got)} moment(s)")
            if got:
                yt = match_youtube(ep)
                log("  YouTube match:", yt)
                for g in got:
                    g["yt"] = yt
            picks += got
        except Exception as e:  # noqa: BLE001
            log("  analysis failed:", e)
            failed.append(f"{ep['channel']} (analysis: {str(e)[:100]})")
        time.sleep(3)
    picks.sort(key=lambda p: p["score"], reverse=True)
    top, used = [], set()
    for p in picks:
        if p["id"] not in used:
            top.append(p)
            used.add(p["id"])
    for p in picks:
        if p not in top:
            top.append(p)
    top = top[: int(CFG.get("picks", 5))]

    today = now.astimezone(WAT).strftime("%a %d %b %Y")
    mins = float(CFG.get("scan_minutes", 15))
    head = (f"<b>🎙 Podcast Scout · {today}</b>\n"
            f"Finance podcast moments to clip, from episodes out in the last {hours:.0f}h. "
            f"Scanned about {mins:.0f} min of each of {scanned} new episode(s) from {len(shows)} shows.")
    blocks = [head]
    if top:
        blocks += [pick_block(i + 1, p) for i, p in enumerate(top)]
        blocks.append("Hooks and quotes are copied word for word from a Whisper transcript of the podcast audio. "
                      "Give each a quick listen before you post, and line up the cut on the video.")
    else:
        reason = ("no new episodes in the feeds" if not eps
                  else "the audio couldn't be transcribed" if not scanned
                  else "nothing passed the bar today (under 60s, standalone 3s hook, complete thought, money stakes)")
        blocks.append(f"No picks today: {esc(reason)}.")
    if skipped:
        blocks.append("<i>Not scanned (daily cap): " + esc("; ".join(f"{e['channel']}: {e['title'][:60]}" for e in skipped))[:1200] + "</i>")
    if failed:
        blocks.append("<i>Couldn't check: " + esc("; ".join(failed))[:1200] + "</i>")
    ok = tg_send_blocks(blocks)
    (WORK / "picks.json").write_text(json.dumps([{k: v for k, v in p.items() if k not in ("show", "published")} for p in top], indent=1, default=str))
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
