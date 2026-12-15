#!/usr/bin/env python3
# dense_sources.py <dense_dir> --images-txt <model images.txt> --list <image_list.txt>
# writes stereo/patch-match.cfg and stereo/fusion.cfg for the listed images only.
# sources: the other cameras of the same frame, then the listed images sharing most sparse points.
# images with almost no sparse points are left out.
import argparse
import os
import sys
from collections import Counter, defaultdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dense_dir")
    p.add_argument("--images-txt", required=True)
    p.add_argument("--list", required=True)
    p.add_argument("--num", type=int, default=20)
    p.add_argument("--min-points", type=int, default=20)
    args = p.parse_args()

    listed = [l.strip() for l in open(args.list) if l.strip()]
    present = [n for n in listed if os.path.isfile(os.path.join(args.dense_dir, "images", n))]
    if not present:
        sys.exit("none of the listed images are in " + os.path.join(args.dense_dir, "images"))
    keep = set(present)

    points_of = {}
    seen_by = defaultdict(list)
    lines = iter(open(args.images_txt))
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        name = line.split()[9]
        ids = next(lines, "").split()[2::3]
        if name not in keep:
            continue
        pts = {i for i in ids if i != "-1"}
        points_of[name] = pts
        for i in pts:
            seen_by[i].append(name)

    # without sparse points colmap has no depth range for the view and aborts
    weak = [n for n in present if len(points_of.get(n, ())) < args.min_points]
    if weak:
        dropped = set(weak)
        present = [n for n in present if n not in dropped]
        for names in seen_by.values():
            names[:] = [m for m in names if m not in dropped]
        print(f"dropped {len(weak)} images with fewer than {args.min_points} sparse points, e.g. {weak[0]}")

    by_frame = defaultdict(list)
    for n in present:
        by_frame[os.path.basename(n)].append(n)

    stereo = os.path.join(args.dense_dir, "stereo")
    few = 0
    with open(os.path.join(stereo, "patch-match.cfg"), "w") as f:
        for n in present:
            sources = [m for m in by_frame[os.path.basename(n)] if m != n]
            shared = Counter()
            for i in points_of.get(n, ()):
                shared.update(seen_by[i])
            for m, _ in shared.most_common():
                if len(sources) >= args.num:
                    break
                if m != n and m not in sources:
                    sources.append(m)
            if len(sources) < 3:
                few += 1
            if not sources:
                continue
            f.write(n + "\n" + ", ".join(sources) + "\n")
    for cfg in ("fusion.cfg", "fusion_all.cfg"):
        with open(os.path.join(stereo, cfg), "w") as f:
            f.write("\n".join(present) + "\n")
    print(f"{len(present)} images with sources from the list only ({few} with fewer than 3 sources)")


if __name__ == "__main__":
    main()
