"""Turns the logs of the two phone benchmark tests into CSV files and a summary table.

    python3 tool/m6/latency_report.py TIMING_LOG BENCHMARK_LOG OUT_DIR

TIMING_LOG   `flutter test integration_test/photo_timing_test.dart ...` output (lines "TIMING_CSV,...")
BENCHMARK_LOG `flutter test integration_test/latency_benchmark_test.dart ...` output ("LATENCY_CSV,...", "LATENCY_AGREE,...")
Either log may be "-" to skip it. Writes OUT_DIR/stage_timings.csv, latency_runs.csv, agreement.csv and summary.md.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def lines(path, tag):
    if path == "-":
        return []
    out = []
    raw = Path(path).read_bytes()
    # Windows PowerShell 5's Tee-Object writes UTF-16 with a BOM; PowerShell 7 writes UTF-8.
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        i = line.find(tag + ",")
        if i >= 0:
            out.append(line[i + len(tag) + 1:])
    return out


def pct(values, p):
    v = sorted(values)
    return v[round((len(v) - 1) * p)]


def main(timing_log, bench_log, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = []

    # ---- per-stage timings: native C against Dart in the same run
    rows = [r for r in csv.reader(lines(timing_log, "TIMING_CSV")) if r and r[0] != "size"]
    if rows:
        with open(out / "stage_timings.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["size", "stage", "impl", "round", "ms"])
            w.writerows(rows)
        g = defaultdict(lambda: defaultdict(list))
        order = []
        for size, stage, impl, _, ms in rows:
            key = (size, stage)
            if key not in order:
                order.append(key)
            g[key][impl].append(int(ms))
        md += ["## Photo pixel work: Dart against native C (same run, alternating)", "",
               "| size | stage | Dart median ms | Dart p90 | native median ms | native p90 | speed-up |", "|---|---|---|---|---|---|---|"]
        for key in order:
            d, n = g[key]["dart"], g[key]["native"]
            dm, nm = statistics.median(d), statistics.median(n)
            md.append(f"| {key[0]} | {key[1]} | {dm:g} | {pct(d, .9)} | {nm:g} | {pct(n, .9)} | {dm / nm:.1f}x |" if nm else
                      f"| {key[0]} | {key[1]} | {dm:g} | {pct(d, .9)} | {nm:g} | {pct(n, .9)} | n/a |")
        md.append("")

    # ---- latency per path
    runs = [r for r in csv.reader(lines(bench_log, "LATENCY_CSV")) if r and r[0] != "set"]
    if runs:
        with open(out / "latency_runs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["set", "photo", "path", "round", "ms"])
            w.writerows(runs)
        by = defaultdict(list)
        for s, p, path, _, ms in runs:
            if int(ms) >= 0:
                by[(s, path)].append(int(ms))
        md += ["## Latency per photo (on-device = pipeline.run after decoding; Space = upload + check + result)", "",
               "| photo set | path | n | median ms | p90 ms | min | max |", "|---|---|---|---|---|---|---|"]
        for (s, path), v in sorted(by.items()):
            md.append(f"| {s} | {path} | {len(v)} | {statistics.median(v):g} | {pct(v, .9)} | {min(v)} | {max(v)} |")
        errors = sum(1 for r in runs if r[2] == "space_error")
        if errors:
            md.append(f"\nSpace errors: {errors}")
        md.append("")

    # ---- agreement of verdict and top-1
    ag = [r for r in csv.reader(lines(bench_log, "LATENCY_AGREE")) if r and r[0] != "set"]
    if ag:
        with open(out / "agreement.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["set", "photo", "path", "verdict", "top1", "snake_p_or_conf"])
            w.writerows(ag)
        by_photo = defaultdict(dict)
        for s, p, path, verdict, top1, _ in ag:
            by_photo[(s, p)][path] = (verdict, top1)

        def agreement(a, b):
            both = [v for v in by_photo.values() if a in v and b in v]
            if not both:
                return None
            return (len(both), sum(v[a][0] == v[b][0] for v in both), sum(v[a][1] == v[b][1] for v in both))

        md += ["## Agreement", "", "| pair | photos | same verdict | same top-1 species |", "|---|---|---|---|"]
        for a, b in [("device_dart", "device_native"), ("device_native", "space"), ("device_dart", "space")]:
            r = agreement(a, b)
            if r:
                md.append(f"| {a} vs {b} | {r[0]} | {r[1]} / {r[0]} | {r[2]} / {r[0]} |")
        md.append("")
        diffs = [(k, v) for k, v in sorted(by_photo.items()) if "device_native" in v and "space" in v and v["device_native"] != v["space"]]
        if diffs:
            md += ["Photos where the Space and the phone differ:", ""]
            md += [f"- {k[0]}/{k[1]}: phone {v['device_native']}, Space {v['space']}" for k, v in diffs]
            md.append("")

    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
