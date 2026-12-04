"""Plot SuperMimic console logs and optional W&B history, with CSV export."""

import argparse
import csv
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter, MaxNLocator

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ITERATION = re.compile(r"^\s*Learning iteration\s+(\d+)\s*/\s*\d+")
PANELS = (
  ("World model state loss", ("Loss/state",)),
  ("Root loss components", ("Loss/root_pos", "Loss/root_ori")),
  ("Joint position loss", ("Loss/joint_pos",)),
  ("Joint velocity loss", ("Loss/joint_vel",)),
  ("Mean episode reward", ("Mean reward",)),
  ("Mean episode length · steps", ("Mean episode length",)),
  (
    "Position tracking error · m",
    ("Metrics/motion/error_anchor_pos", "Metrics/motion/error_body_pos"),
  ),
  (
    "Orientation tracking error · rad",
    ("Metrics/motion/error_anchor_rot", "Metrics/motion/error_body_rot"),
  ),
  (
    "Mean termination counts",
    (
      "Episode_Termination/anchor_pos",
      "Episode_Termination/anchor_ori",
      "Episode_Termination/motion_end",
      "Episode_Termination/time_out",
    ),
  ),
)
COLORS = ("#1b6691", "#ca5b37", "#268070", "#79549b")


def read_log(path: Path) -> list[dict[str, int | float]]:
  """Read one snapshot per console block that contains Total steps."""
  rows: list[dict[str, int | float]] = []
  row: dict[str, int | float] = {}
  with path.open(encoding="utf-8", errors="replace") as log:
    for raw in log:
      line = ANSI.sub("", raw).strip()
      if match := ITERATION.match(line):
        if "steps" in row:
          rows.append(row)
        row = {"log_iteration": int(match[1])}
        continue
      if not row:
        continue

      key, colon, value = line.partition(":")
      if not colon or not key:
        continue
      try:
        if key == "Total steps":
          row["steps"] = int(value.replace(",", ""))
        else:
          row[key] = float(value)
      except ValueError:
        continue
  if "steps" in row:
    rows.append(row)
  if not rows:
    raise ValueError("No SuperMimic Learning iteration and Total steps blocks found.")
  if any(a["steps"] >= b["steps"] for a, b in zip(rows, rows[1:], strict=False)):
    raise ValueError(
      "Total steps restarted or repeated. Supply one log per training run."
    )
  return rows


def merge_wandb_history(rows: list[dict[str, int | float]], path: Path) -> None:
  """Use exact metric values from W&B and environment steps from the console."""
  from wandb.proto.wandb_internal_pb2 import Record
  from wandb.sdk.internal.datastore import DataStore

  key_map = {
    "Train/mean_reward": "Mean reward",
    "Train/mean_episode_length": "Mean episode length",
    "Perf/total_fps": "Steps per second",
  }
  history = {}
  # DataStore opens files read-write even for scans. Preserve the source.
  with tempfile.TemporaryDirectory(prefix="supermimic-wandb-") as tmp:
    scan_path = shutil.copyfile(path, Path(tmp) / path.name)
    store = DataStore()
    store.open_for_scan(str(scan_path))
    try:
      record = Record()
      while (payload := store.scan_data()) is not None:
        record.ParseFromString(payload)
        if record.WhichOneof("record_type") != "history":
          continue
        metrics = {}
        for item in record.history.item:
          name = item.key or "/".join(item.nested_key)
          if name.startswith("_") and name != "_step":
            continue
          value = json.loads(item.value_json)
          if isinstance(value, (int, float)):
            metrics[key_map.get(name, name)] = value
        if (step := metrics.pop("_step", None)) is not None:
          history.setdefault(step, {}).update(metrics)
    finally:
      store.close()

  if set(history) != {row["log_iteration"] for row in rows}:
    raise ValueError("W&B history indices differ from the console log.")
  for row in rows:
    metrics = history[row["log_iteration"]]
    for name in ("Mean reward", "Loss/state", "Metrics/motion/error_anchor_pos"):
      if name in row and name in metrics:
        # Console reward is printed to 2 decimals and the other metrics to 4.
        tolerance = 0.00501 if name == "Mean reward" else 0.000051
        if not math.isclose(row[name], metrics[name], abs_tol=tolerance, rel_tol=0):
          raise ValueError(
            f"W&B and console values differ for {name} at {row['log_iteration']}."
          )
    row.update(metrics)


def save_csv(rows: list[dict[str, int | float]], path: Path) -> None:
  metrics = sorted({key for row in rows for key in row} - {"steps", "log_iteration"})
  with path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=["steps", "log_iteration", *metrics])
    writer.writeheader()
    writer.writerows(rows)


def save_plot(
  rows: list[dict[str, int | float]], name: str, path: Path, *, log_losses: bool = False
) -> None:
  fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, layout="constrained")
  fig.suptitle(f"SuperMimic training · {name}", fontsize=16, fontweight="bold")
  steps = [row["steps"] for row in rows]
  for ax, (title, keys) in zip(axes.flat, PANELS, strict=True):
    ax.set_title(title, loc="left", fontsize=12, pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    loss_panel = log_losses and all(key.startswith("Loss/") for key in keys)
    if loss_panel:
      ax.set_yscale("log")
    else:
      ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(EngFormatter(sep=""))
    shown = 0
    for key, color in zip(keys, COLORS, strict=False):
      values = [float(row.get(key, math.nan)) for row in rows]
      values = [
        value if math.isfinite(value) and (not loss_panel or value > 0) else math.nan
        for value in values
      ]
      if not any(map(math.isfinite, values)):
        continue
      ax.plot(
        steps,
        values,
        label=key.rsplit("/", 1)[-1].replace("_", " "),
        color=color,
        linewidth=1.7,
        marker="o" if len(rows) <= 40 else None,
        markersize=2.8,
      )
      shown += 1
    if shown == 0:
      ax.text(
        0.5,
        0.5,
        "No finite samples logged",
        transform=ax.transAxes,
        ha="center",
        va="center",
        color="#606a70",
      )
    elif len(keys) > 1:
      ax.legend(frameon=False, fontsize=8, loc="best")
  for ax in axes[-1]:
    ax.set_xlabel("Environment steps")
  fig.savefig(path, dpi=150, facecolor="white")
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("log", type=Path, help="One SuperMimic console log.")
  parser.add_argument(
    "--output", type=Path, help="PNG path. The CSV shares its basename."
  )
  parser.add_argument(
    "--wandb-file",
    type=Path,
    help="Matching offline .wandb file for full-precision metrics.",
  )
  args = parser.parse_args()
  png = args.output or args.log.with_suffix(".png")
  if png.suffix.lower() != ".png":
    parser.error("--output must end in .png")
  try:
    rows = read_log(args.log)
    if args.wandb_file is not None:
      merge_wandb_history(rows, args.wandb_file)
  except (OSError, ValueError) as exc:
    parser.error(str(exc))
  png.parent.mkdir(parents=True, exist_ok=True)
  csv_path = png.with_suffix(".csv")
  if args.log.resolve() in (png.resolve(), csv_path.resolve()):
    parser.error("The output path must differ from the input log.")
  save_plot(rows, args.log.stem, png, log_losses=args.wandb_file is not None)
  save_csv(rows, csv_path)
  print(
    f"Read {len(rows)} snapshots, ending at {rows[-1]['steps']:,} environment steps."
  )
  print(f"Saved {png} and {csv_path}")


if __name__ == "__main__":
  main()
