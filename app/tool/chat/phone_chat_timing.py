"""Measure SerpentGuard's offline chat on a connected Android phone."""

import argparse
import csv
import json
import math
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ADB = Path("C:/Users/ASUS/AppData/Local/Android/Sdk/platform-tools/adb.exe")
PACKAGE = "in.serpentguard.serpentguard"
MARKER = "SG_CHAT_TIMING "
METRICS = "checked route fallback llm chars understand retrieve generate first_text total".split()
COLUMNS = ["question", "label", "timeout", "wall_seconds", "battery_level",
           "battery_temp_c", *METRICS, "timing_json"]


def adb_run(command, timeout=30):
    result = subprocess.run(command, capture_output=True, encoding="utf-8",
                            errors="replace", timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "adb failed")
    return result.stdout


def select_device(serial):
    adb = str(ADB) if ADB.is_file() else shutil.which("adb")
    if not adb:
        raise RuntimeError("adb was not found in the Android SDK or on PATH")
    devices = [parts[0] for line in adb_run([adb, "devices"]).splitlines()
               if len(parts := line.split()) == 2 and parts[1] == "device"]
    if serial and serial not in devices:
        raise RuntimeError(f"{serial} is not connected in state 'device'")
    if not devices:
        raise RuntimeError("No connected adb device in state 'device'")
    return [adb, "-s", serial or devices[0]]


def named(nodes, label):
    return next((n for n in nodes if any(label in n.get(key, "").splitlines()
                 for key in ("content-desc", "text"))), None)


def editor(nodes):
    fields = [n for n in nodes if n["class"] == "android.widget.EditText"]
    return fields[0] if len(fields) == 1 and named(nodes, "New chat") else None


def fresh_editor(nodes):
    field = editor(nodes)
    if field and not field["text"] and "follow-up" not in field.get("hint", "").lower():
        return field


class Phone:
    def __init__(self, command, trace):
        self.command = command
        self.trace = trace

    def run(self, *args, timeout=30):
        return adb_run([*self.command, *args], timeout)

    def wait_ui(self, description, select):
        deadline = time.monotonic() + 35
        while True:
            dump = self.run("exec-out", "uiautomator", "dump", "/dev/tty")
            # UIAutomator can append a status line after the closing XML tag.
            start = dump.find("<hierarchy")
            end = dump.find("</hierarchy>", start)
            if start >= 0 and end >= 0:
                root = ET.fromstring(dump[start:end + len("</hierarchy>")])
                nodes = [n.attrib for n in root.iter("node") if n.get("package") == PACKAGE]
                found = select(nodes)
                if found:
                    return found
                labels = [n["content-desc"] or n["text"] for n in nodes]
                detail = ", ".join(ascii(s[:60]) for s in labels if s)[:320]
                detail = detail or "no SerpentGuard controls visible"
            else:
                detail = dump.strip()[:160] or "empty UI dump"
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Could not find {description}. Last UI: {detail}")
            time.sleep(0.25)

    def show(self, action, node):
        if self.trace:
            print(f"{action} {node['class']} text={ascii(node['text'])} "
                  f"content-desc={ascii(node['content-desc'])} bounds={node['bounds']}",
                  flush=True)

    def require_foreground(self):
        # An overlay can take focus between a UI dump and an input command.
        focus = self.run("shell", "dumpsys window displays | grep mCurrentFocus")
        windows = [line for line in focus.splitlines() if "mCurrentFocus=null" not in line]
        if not windows or any(f" {PACKAGE}/" not in line for line in windows):
            raise RuntimeError("SerpentGuard lost foreground focus. Leave it visible and retry.")

    def tap(self, node):
        bounds = re.fullmatch(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", node["bounds"])
        if not bounds or node.get("enabled") != "true":
            raise RuntimeError(f"Cannot tap control at {node['bounds']}")
        left, top, right, bottom = map(int, bounds.groups())
        if left >= right or top >= bottom:
            raise RuntimeError(f"Empty tap target at {node['bounds']}")
        x, y = (left + right) // 2, (top + bottom) // 2
        self.require_foreground()
        self.show(f"Tap ({x}, {y})", node)
        start = time.monotonic()
        self.run("shell", "input", "tap", str(x), str(y))
        return start

    def open_chat(self):
        self.run("shell", "monkey", "-p", PACKAGE, "-c", "android.intent.category.LAUNCHER", "1")

        def entry(nodes):
            target = named(nodes, "New chat") or named(nodes, "Chat") or named(nodes, "Identify")
            if not target and named(nodes, "Capture view (0/3)"):
                return named(nodes, "Back")
            return target

        node = self.wait_ui("Identify, Chat, New chat, or the empty camera's Back button", entry)
        if named([node], "Back"):
            self.tap(node)
            node = self.wait_ui("the home screen", lambda ns: named(ns, "Chat") or named(ns, "Identify"))
        if named([node], "Identify"):
            self.tap(node)
            node = self.wait_ui("Chat on the Identify tab", lambda ns: named(ns, "Chat"))
        if named([node], "Chat"):
            self.tap(node)
        title = self.wait_ui("the chat screen", lambda ns: named(ns, "Ask SerpentGuard")
                             if editor(ns) else None)
        self.show("Found", title)

    def new_chat(self):
        self.tap(self.wait_ui("New chat", lambda ns: named(ns, "New chat") if editor(ns) else None))

    def type_draft(self, question):
        self.tap(self.wait_ui("the empty new-chat input", fresh_editor))

        def focused_empty(nodes):
            field = fresh_editor(nodes)
            return field if field and field["focused"] == "true" else None

        self.wait_ui("the focused empty input", focused_empty)
        # adb joins shell arguments on Android. Quote for the device shell. Separate
        # a literal "%s" across calls so Android does not turn it into a space.
        for chunk in re.split(r"(?<=%)(?=s)", question):
            self.require_foreground()
            self.run("shell", "input", "text", shlex.quote(chunk.replace(" ", "%s")))

        def ready(nodes):
            field = editor(nodes)
            if not field or field["focused"] != "true" or field["text"] != question:
                return None
            buttons = (n for n in nodes if n["class"] == "android.widget.Button")
            send = named(buttons, "Send question")
            if send and send["enabled"] == "true":
                return field, send

        field, send = self.wait_ui("the typed draft and enabled Send question", ready)
        self.show("Typed", field)
        self.show("Found", send)
        return send

    def dry_run(self):
        self.new_chat()
        self.type_draft("hello")
        # The field still has focus and the cursor is at the end of our five letters.
        self.require_foreground()
        self.run("shell", "input", "keyevent", *(["KEYCODE_DEL"] * 5))

        field = self.wait_ui("the cleared input", fresh_editor)
        self.show("Cleared", field)
        print("Navigation verified. No question sent.")

    def measure(self, send, timeout, pid):
        start = self.tap(send)
        # logcat replays the buffer cleared for this question, then follows it.
        # -m 1 exits after the first matching Flutter message in this app process.
        remaining = timeout - (time.monotonic() - start)
        try:
            if remaining > 0:
                log = self.run("logcat", "-v", "epoch", "--pid=" + pid, "-m", "1",
                               "-e", "SG_CHAT_TIMING", "-s", "flutter:I", timeout=remaining)
                wall = time.monotonic() - start
                for line in log.splitlines():
                    if MARKER in line:
                        payload = json.loads(line.partition(MARKER)[2])
                        if not isinstance(payload, dict):
                            raise ValueError("Expected a JSON object after SG_CHAT_TIMING")
                        return payload, wall
                raise RuntimeError("logcat exited before reporting SG_CHAT_TIMING")
        except subprocess.TimeoutExpired:
            pass
        return None, time.monotonic() - start

    def battery(self):
        try:
            status = self.run("shell", "dumpsys", "battery")
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            print(f"Battery reading unavailable: {error}", file=sys.stderr)
            return "", ""
        level = re.search(r"(?m)^\s*level:\s*(\d+)", status)
        temp = re.search(r"(?m)^\s*temperature:\s*(-?\d+)", status)
        return level[1] if level else "", int(temp[1]) / 10 if temp else ""


def summary(rows):
    print("\nApp timings (ms)")
    print("label | rows | timeouts | fallbacks | first_text median / max | total median / max")
    for label in dict.fromkeys(row["label"] for row in rows):
        group = [row for row in rows if row["label"] == label]
        completed = [row for row in group if str(row["timeout"]) == "0"]
        stats = []
        for key in ("first_text", "total"):
            values = [float(row[key]) for row in completed if row.get(key) not in (None, "")]
            stats.append(f"{statistics.median(values):g} / {max(values):g}" if values else "- / -")
        fallback = sum(str(row.get("fallback")).lower() in ("true", "1") for row in completed)
        print(f"{label or '(unlabelled)'} | {len(group)} | {len(group) - len(completed)} | "
              f"{fallback} | " + " | ".join(stats))


def benchmark(phone, args, questions):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.out or HERE / "results" / f"chat_timing_{stamp}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", newline="", encoding="utf-8") as output:
        output.seek(0)
        reader = csv.DictReader(output)
        if reader.fieldnames is not None and reader.fieldnames != COLUMNS:
            raise ValueError(f"{path} has a different CSV header")
        rows = list(reader)
        writer = csv.DictWriter(output, fieldnames=COLUMNS)
        if reader.fieldnames is None:
            writer.writeheader()
        print(f"CSV: {path}", flush=True)
        try:
            for index, question in enumerate(questions, 1):
                phone.new_chat()
                phone.run("logcat", "-c")
                pid = phone.run("shell", "pidof", "-s", PACKAGE).strip()
                if not pid.isdigit():
                    raise RuntimeError("Cannot identify the SerpentGuard process")
                send = phone.type_draft(question)
                payload, wall = phone.measure(send, args.timeout, pid)
                level, temp = phone.battery()
                timing = payload or {}
                row = {key: timing.get(key) for key in METRICS}
                row.update(question=question, label=args.label, timeout=int(payload is None),
                           wall_seconds=f"{wall:.3f}", battery_level=level, battery_temp_c=temp,
                           timing_json=json.dumps(payload, ensure_ascii=False) if payload is not None else "")
                writer.writerow(row)
                output.flush()
                rows.append(row)
                status = ("timeout" if payload is None else
                          f"first_text={timing.get('first_text', '-')} ms total={timing.get('total', '-')} ms "
                          f"fallback={timing.get('fallback', '-')}")
                print(f"[{index}/{len(questions)}] {question} | {status} | wall={wall:.3f} s", flush=True)
                if payload is None and index < len(questions):
                    # New chat can leave an old generation running. Copy/Retry only
                    # appears on a finished turn, so its late log cannot taint the next.
                    phone.wait_ui("Copy or Retry on the timed-out turn before continuing",
                                  lambda ns: named(ns, "Copy") or named(ns, "Retry"))
        finally:
            summary(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="adb serial (default: first connected device)")
    parser.add_argument("--questions", type=Path, default=HERE / "questions.txt")
    parser.add_argument("--out", type=Path, help="CSV to create or append to")
    parser.add_argument("--label", default="", help="free-text label for this run")
    parser.add_argument("--timeout", type=float, default=300, help="seconds per answer")
    parser.add_argument("--navigate-only", action="store_true", help="type and clear hello without sending")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number of seconds")
    if not args.navigate_only:
        questions = [q.strip() for q in args.questions.read_text(encoding="utf-8-sig").splitlines() if q.strip()]
        if not questions or any(not q.isascii() or not q.isprintable() or len(q) > 4000 for q in questions):
            raise ValueError("Supply printable ASCII questions of 1 to 4000 characters each")
    phone = Phone(select_device(args.serial), args.navigate_only)
    print(f"Device: {phone.command[-1]}", flush=True)
    phone.open_chat()
    if args.navigate_only:
        phone.dry_run()
    else:
        benchmark(phone, args, questions)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, ET.ParseError, subprocess.TimeoutExpired) as error:
        sys.exit(f"Error: {error}")
