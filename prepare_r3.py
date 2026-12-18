"""Offline 1215 right-wrist weak labels. No training or source writes."""

import argparse
import json
import os
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

import samples_r2 as r2
from samples import check, digest

Y = np.arange(52, 309, 4)
SLOPES = np.arange(-24, 25) / 50
DX = np.rint(SLOPES[:, None] * (Y - 180)).astype(int)


def detect(rgb):
    check(rgb.shape == (480, 640, 3), "expected native RGB")
    # Smooth only the scan rows, avoiding a per-frame GPU dependency.
    strip = rgb[Y[:, None] + np.arange(-2, 3)].mean(1, dtype=np.float32)
    sums = np.pad(strip, ((0, 0), (4, 3), (0, 0))).cumsum(1)
    r, g, b = ((sums[:, 7:] - sums[:, :-7]) / 7).transpose(2, 0, 1)
    blue = np.minimum((b - r) / 28, (b - g) / 12).clip(0, 1)
    gray = 0.3 * r + 0.6 * g + 0.1 * b

    def pick(field, delta, centers, slopes):
        x = centers[None, :, None] + DX[slopes, None, :]
        rows = np.arange(len(Y))
        score = (field[rows, x + delta] - field[rows, x - delta]).clip(0, 1).mean(-1)
        i, j = np.unravel_index(score.argmax(), score.shape)
        line = x[i, j, [0, -1]]
        competing = np.abs(x[..., [0, -1]] - line).max(-1) > 20
        margin = score[i, j] - score[competing].max()
        return line, score[i, j], margin, centers[j], SLOPES[slopes[i]]

    ref, q, m, c, a = pick(blue, -10, np.arange(206, 371, 2), np.arange(len(SLOPES)))
    seal, p, n, _, _ = pick(
        gray / 55, 6, c + np.arange(22, 138, 2), np.flatnonzero(abs(SLOPES - a) < 0.14)
    )
    return np.stack([ref, seal]), np.array([q, p]), np.array([m, n])


def targets(lines, valid):
    """[N,2 edges,64 rows,64 columns], centered 640x480 -> square letterbox."""
    y = (np.arange(64) + 0.5) * 10 - 80 - 0.5
    x = (np.arange(64) + 0.5) * 10 - 0.5
    center = lines[..., :1] + (lines[..., 1:] - lines[..., :1]) * ((y - 52) / 256)
    mask = valid[..., None] & (y >= 52) & (y <= 308)
    heat = np.exp(-0.5 * ((x - center[..., None]) / 10) ** 2).astype(np.float32)
    heat /= heat.sum(-1, keepdims=True)
    gap = (center[:, 1] - center[:, 0]) / 640
    both = mask.all(1)
    return heat * mask[..., None], mask, (gap * both).astype(np.float32), both


def reviewed(path, annotations):
    """Unreviewed keys have no visual loss; never promote detector scores."""
    with np.load(path, allow_pickle=False) as data:
        keys = data["keys"]
        lines = np.zeros_like(data["lines"], dtype=np.float32)
        valid = np.zeros_like(data["candidate"])
    lookup = {tuple(row): j for j, row in enumerate(keys.tolist())}
    check(len(lookup) == len(keys), "duplicate key")
    for item in annotations:
        check(item["split"] == path.stem, "review split mismatch")
        j = lookup.pop(tuple(item["key"]))
        for k, name in enumerate(("blue", "outer")):
            if item[name] is not None:
                x = np.asarray(item[name], dtype=float)
                check(x.shape == (2,) and np.all((0 <= x) & (x < 640)), "bad endpoints")
                lines[j, k] = x
                valid[j, k] = True
    return keys, lines, valid


def frames(ep, starts):
    times = ep["time"][starts]
    with av.open(str(ep["videos"]["right_wrist_0_rgb"])) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        video.seek(
            int(times[0] / float(stream.time_base)), stream=stream, backward=True
        )
        k = 0
        for frame in video.decode(stream):
            delta = frame.time - times[k]
            if delta <= -1 / 60:
                continue
            check(delta < 1 / 60, f"missing right wrist at {times[k]}")
            yield frame.to_ndarray(format="rgb24")
            k += 1
            if k == len(starts):
                return
    raise ValueError(f"short video at {times[k]}")


def process(ds, out, smoke):
    pool = ds.index[np.isin(ds.index[:, 2], [1, 2])]
    if smoke:
        pool = np.concatenate([pool[pool[:, 2] == k][:16] for k in (1, 2)])
    records = []
    videos = {}
    for i in np.unique(pool[:, 0]):
        ep = ds.episodes[i]
        videos[str(i)] = digest(ep["videos"]["right_wrist_0_rgb"])
        rows = pool[pool[:, 0] == i]
        rows = rows[rows[:, 1].argsort()]
        for row, rgb in zip(rows, frames(ep, rows[:, 1]), strict=True):
            _, t, task = row
            lines, score, margin = detect(rgb)
            valid = (score >= 0.45) & (margin >= 0.04)
            valid[1] &= valid[0]
            if t == rows[rows[:, 2] == task, 1][-1]:
                image = Image.fromarray(rgb)
                draw = ImageDraw.Draw(image)
                for (a, b), color in zip(lines, ("cyan", "lime"), strict=True):
                    draw.line((int(a), 52, int(b), 308), color, width=2)
                image.save(out / f"{ds.split}-{i}-{t}.jpg", quality=93)
            records.append(
                (row, ep["frame"][t], ep["time"][t], lines, score, margin, valid)
            )
    keys, source, time, lines, score, margin, valid = map(
        np.asarray, zip(*records, strict=True)
    )
    check(len(keys) == len(pool) == len(np.unique(keys[:, :2], axis=0)), "bad join")
    path = out / f"{ds.split}.npz"
    np.savez_compressed(
        path,
        keys=keys,
        source_frame=source,
        timestamp=time,
        lines=lines,
        score=score,
        margin=margin,
        candidate=valid,
    )
    summary = {}
    for task in (1, 2):
        subset = valid[keys[:, 2] == task]
        summary[r2.TASKS[task]] = dict(
            rows=len(subset), candidate_counts=subset.sum(0).tolist()
        )
    print(ds.split, summary, flush=True)
    return dict(tasks=summary, sha256=digest(path), video_sha256=videos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root, windows = os.environ["HF_LEROBOT_HOME"], os.environ["R1_WINDOWS"]
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema="r3-1215-v1",
        smoke=args.smoke,
        index_sha256=digest(r2.LOCK),
        windows_sha256=digest(windows),
        code_sha256=digest(__file__),
    )
    for split in ("train", "val"):
        report[split] = process(r2.Dataset(root, windows, split), args.out, args.smoke)
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
