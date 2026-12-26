#!/usr/bin/env python3
"""sample.py FOLDER: write a small made-up watch log into FOLDER, to try the search on. None of these videos exist.

    python3 examples/sample.py /tmp/sample-log
    WATCHLOG_DIR=/tmp/sample-log watch-log find "how a boat gets up a hill"
"""
import json
import os
import sys

VIDEOS = [
    ("youtube", "sample00001", "How a canal lock works", "Towpath Notes", "kept", "2026-10-02T19:10", [
        "A boat cannot climb a hill, so the water does it.",
        "Shut the lower gates and open the small sluices above. The chamber fills until the boat is level with the upper canal.",
        "Nothing is pumped: every boat costs one chamber of water from the top."]),
    ("youtube", "sample00002", "Reading a sundial", "Garden Geometry", "seen", "2026-10-04T08:00", [
        "The plate leans by the latitude of the place, so its rod points at the pole.",
        "The shadow then moves by the same angle every hour.",
        "It can still be a quarter of an hour off, because the sun does not keep clock time."]),
    ("youtube", "sample00003", "Why a bridge has a gap in it", "Towpath Notes", "inspiration", "2026-10-09T21:45", [
        "Steel grows on a hot day.",
        "A long bridge gets a hand's width longer in summer, and without an expansion joint it would push its own ends away.",
        "The clack under your wheels is that joint."]),
    ("instagram", "sampleDarn", "Mend it, don't bin it", "@needle.example", "kept", "2026-10-11T12:30", [
        "Stretch the sock over a wooden mushroom.",
        "Lay threads one way across the hole, then weave the wool over and under them until it is closed."]),
    ("instagram", "sampleSheet", "The fitted sheet, solved", "@tidy.example", "seen", "2026-10-12T07:20", [
        "Tuck two corners into the other two, lay it flat, and it folds like any other sheet."]),
    ("douyin", "1000000001", "阳台上的薄荷怎么剪", "小院种菜", "kept", "2026-10-14T22:05", [
        "薄荷长高以后要剪顶，剪完旁边会再发出两根新枝。", "剪在叶子上面一点，不要剪光秃的老枝。",
        "剪下来的枝条插在水里，一个星期就会长根，又是一盆。"]),
    ("douyin", "1000000002", "自行车链条怎么上油", "修车老林", "seen", "2026-10-15T18:40", [
        "先用旧布把链条擦干净。", "每一节滴一滴油，转几圈，再把多余的油擦掉。"]),
    ("x", "2000000001", "How a bill of lading works", "@portside_example", "kept", "2026-10-20T09:00", [
        "Whoever holds this paper owns the container.",
        "That is why banks lend money against it while the ship is still at sea."]),
    ("youtube", "sample00004", "Learning a piano piece backwards", "Slow Practice", "key", "2026-10-22T20:15", [
        "Start with the last two bars, then the four before them.",
        "You always play towards the part you already know, so the end is the safest place and not the scariest."]),
    ("youtube", "sample00005", "Der Trick mit der Heizung", "Hausmeister Kurt", "seen", "2026-10-25T17:00", [
        "Wenn der Heizkörper oben kalt bleibt, ist Luft darin.",
        "Das Ventil eine halbe Drehung öffnen, bis Wasser kommt, dann wieder schließen."]),
]

# What `gist_command` would have written for the videos that are not in English.
GISTS = {
    "1000000001": "How to prune mint (薄荷) on a balcony: cut the top just above a leaf and two shoots grow. The cuttings root in "
                  "water within a week.",
    "1000000002": "How to oil a bicycle chain (自行车链条): wipe it, one drop per link, turn, wipe off the rest.",
    "sample00005": "Bleeding a radiator (Heizkörper) that stays cold at the top: open the valve half a turn until water comes.",
}


def main(folder):
    for platform, native, title, creator, tier, watched, lines in VIDEOS:
        rel = os.path.join("transcripts", platform, native + ".txt")
        record = {"id": f"{platform}:{native}", "url": f"https://example.com/{platform}/{native}", "platform": platform,
                  "title": title, "creator": creator, "watched_at": watched, "added_at": watched, "tier": tier,
                  "transcript": rel, "route": "sample", **({"gist": GISTS[native]} if native in GISTS else {})}
        text = "".join(f"[{i * 35 // 60:02d}:{i * 35 % 60:02d}] {line}\n" for i, line in enumerate(lines))
        for path, body in ((rel, text), (os.path.join("items", platform, native + ".json"),
                                         json.dumps(record, ensure_ascii=False, indent=1) + "\n")):
            path = os.path.join(folder, path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(body)
    print(f"{len(VIDEOS)} made-up videos in {folder}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
