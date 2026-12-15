# Podcast Scout

A daily Telegram report of the best finance podcast moments to clip. It runs free on GitHub Actions every day at **7:00 AM WAT** (06:00 UTC).

## What it does
1. Lists the newest uploads of every channel in `channels.yml` (episodes from the last 72 hours).
2. Downloads YouTube's English auto-captions, which include word timings, one video at a time and slowly so YouTube doesn't block it.
3. Shortlists the money-heavy parts of each episode, then asks Groq (gpt-oss-120b) to pick moments that are under 60s, open on a standalone 3-second hook, form a complete thought with a payoff, and carry money stakes.
4. Re-aligns every pick to the caption word timings. A pick is dropped if its words can't be found verbatim in the captions or if it isn't 15–59s long.
5. Sends the top 5 to Telegram. Each pick has the show, episode, publish date, a timestamped link, start–end and length, the verbatim hook, a 3s headline, why it works, the best platform and flags.

If nothing qualifies or something breaks, it still sends a short message saying why.

## Edit the channel list
Open `channels.yml` and add, remove or change entries (YouTube @handle without the @). Onchain Capital is never scanned.

## Run it now
Open the **Actions** tab, then **daily-report**, then **Run workflow**. Options:
- `player_clients`: try e.g. `web_safari,mweb,tv` if YouTube starts blocking the runner. You can also set a repo variable `YT_PLAYER_CLIENTS` to make it permanent.
- `lookback_hours`: look further back.
- `dry_run`: print the report in the log without sending it.

## Secrets
`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `GROQ_API_KEY`.
