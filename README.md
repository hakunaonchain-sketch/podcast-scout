# Podcast Scout

A daily Telegram report of the best finance podcast moments to clip. It runs free on GitHub Actions every day at **7:00 AM WAT** (06:00 UTC) and sends the report through @Cliponly_bot.

## How it works
1. Reads each show's public podcast RSS feed in `channels.yml` and finds episodes from the last 72 hours. Money-heavy titles go first, up to 3 episodes a day (Groq free Whisper allows 30 minutes of audio per hour, shared with ClipCut, so the bot waits between episodes).
2. Streams about 28 minutes of each episode's audio (after the intro) and shrinks it to 32 kbps mono with ffmpeg.
3. Transcribes it with Groq Whisper (whisper-large-v3-turbo), which gives word timestamps.
4. Shortlists the money-heavy parts, then asks Groq (gpt-oss-120b) for moments that are under 60s, open on a standalone 3-second hook, form a complete thought with a payoff, and carry money stakes. Ads and sponsor reads are rejected.
5. Re-aligns every pick to the word timestamps. A pick is dropped if its words aren't found verbatim in the transcript or if it isn't 15–59s long.
6. Finds the matching YouTube upload by title from the channel's video list, then sends the top 5 to Telegram.

If nothing qualifies or something breaks, it still sends a short message saying why.

**Why audio and not YouTube captions?** YouTube blocks caption downloads from GitHub's servers ("Sign in to confirm you're not a bot"). Podcast audio feeds aren't blocked.

**Timestamps** are positions in the podcast audio. The YouTube video can be a few seconds or more off because of ads or a different intro, so check around the time.

## Edit the show list
Open `channels.yml` and add, remove or change shows. Each show needs its RSS feed and, optionally, its YouTube @handle. Onchain Capital is never scanned. `max_episodes_total` and `scan_minutes` control how much Groq gets used.

## Run it now
Open the **Actions** tab, then **daily-report**, then **Run workflow**. `dry_run` prints the report in the log without sending it.

## Secrets
`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `GROQ_API_KEY`.
