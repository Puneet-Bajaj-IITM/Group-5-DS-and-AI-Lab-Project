# Phone chat timing

Connect an unlocked Android phone over adb, leave it idle, and run these commands from the repository root.
Run `python app/tool/chat/phone_chat_timing.py --navigate-only` to open a new chat, type `hello`, and verify that the field clears.
With a build that logs `SG_CHAT_TIMING`, run `python app/tool/chat/phone_chat_timing.py --label streaming` to send the eight sample questions.
Use `--serial SERIAL` to select a phone, `--questions PATH` for a printable ASCII question per line, and `--timeout SECONDS` to change the 300-second limit.
The label records your chosen app mode. Each question starts a fresh chat and clears logcat before sending.
Results go to `app/tool/chat/results/chat_timing_<UTC timestamp>.csv`. Reuse `--out PATH` to append runs and compare labels in one summary.
App timings are milliseconds. Wall time is seconds from the Send tap to the log line or timeout. After a timeout, the batch stops if it cannot verify that the previous turn finished.
