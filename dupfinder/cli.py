"""Command-line interface for DupFinder (exact byte-for-byte duplicate finder)."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import DEFAULT_KEEP_STRATEGY, KEEP_STRATEGIES, format_bytes
from .review import delete_review_files, move_to_review, restore_batch
from .scanner import export_report_csv, export_report_json, scan_exact_duplicates


def _print_report(report: dict, max_groups: int = 25) -> None:
    s = report["summary"]
    print("=" * 72)
    print("DupFinder — Exact Duplicate Report (Bytes & Pixels, ignores filenames)")
    print("=" * 72)
    print(f"Folders scanned   : {', '.join(s.get('folders', []))}")
    print(
        f"Files scanned     : {s['total_scanned']} "
        f"({s.get('size_candidates', 0)} same-size, {s.get('pixel_candidates', 0)} same-dimension pixel candidates)"
    )
    print(
        f"Exact copy groups : {s['total_groups']} "
        f"({s.get('image_groups', 0)} image, {s.get('video_groups', 0)} video | "
        f"{s.get('byte_groups', s['total_groups'])} byte-exact, {s.get('pixel_groups', 0)} pixel-exact)"
    )
    if s.get("match_pixels", True) and s.get("include_videos", True) and not s.get("video_pixel_backend"):
        print("Video pixel check : skipped (install `ffmpeg` or `opencv-python-headless` to compare decoded video frames)")
    print(f"Redundant copies  : {s['redundant_files']}")
    print(f"Reclaimable space : {s['reclaimable_human']}")
    print(f"Keep strategy     : {s.get('keep_strategy', DEFAULT_KEEP_STRATEGY)}")
    print(f"Elapsed           : {s['elapsed_seconds']:.3f}s")
    print("-" * 72)

    groups = report.get("groups", [])
    if not groups:
        print("No exact duplicate copies found.")
        return

    for grp in groups[:max_groups]:
        kind = "VIDEO" if grp["media_type"] == "video" else "IMAGE"
        match_label = "EXACT PIXELS" if grp.get("match_type") == "exact_pixels" else "EXACT BYTES"
        size_note = (
            f"{grp['file_size_human']} each"
            if grp.get("same_file_size", True)
            else f"{format_bytes(grp.get('file_size_min', 0))}–{format_bytes(grp.get('file_size_max', 0))}"
        )
        print(
            f"\n[{grp['group_id']}] {kind} · {match_label} · {grp['count']} identical copies · "
            f"{size_note} (reclaimable {grp['reclaimable_human']})"
        )
        if grp.get("match_type") == "exact_pixels" and grp.get("pixel_sha256"):
            print(f"  pixel_sha256: {grp['pixel_sha256'][:16]}…")
        else:
            print(f"  sha256: {grp['sha256'][:16]}…")
        for item in grp["items"]:
            role = "KEEP" if item["is_recommended_keep"] else "DUP "
            extra = f" ({item['size_human']}, {item['format']})" if not grp.get("same_file_size", True) else ""
            print(f"  [{role}] {item['path']}{extra}")

    remaining = len(groups) - max_groups
    if remaining > 0:
        print(f"\n... and {remaining} more group(s). Export JSON/CSV or run `serve` to review all.")


def _cmd_scan(args: argparse.Namespace) -> int:
    last_pct = {"val": -1}

    def _progress(done: int, total: int, message: str = "") -> None:
        if args.quiet or total <= 0 or not sys.stderr.isatty():
            return
        pct = int((done / total) * 100)
        if pct != last_pct["val"] or done == total:
            last_pct["val"] = pct
            sys.stderr.write(f"\r{message} ({pct}%)")
            if done == total:
                sys.stderr.write("\n")
            sys.stderr.flush()

    exclude_dirs = list(args.exclude or [])
    if args.review_dir:
        exclude_dirs.append(args.review_dir)

    report = scan_exact_duplicates(
        args.folders,
        recursive=not args.no_recursive,
        include_videos=not args.images_only,
        match_pixels=not args.bytes_only,
        exclude_dirs=exclude_dirs,
        keep_strategy=args.keep_strategy,
        primary_folder=args.primary_folder,
        on_progress=_progress,
    )
    _print_report(report, max_groups=args.max_groups)

    if args.export_json:
        out = export_report_json(report, args.export_json)
        print(f"\nSaved JSON report to: {out}")
    if args.export_csv:
        out = export_report_csv(report, args.export_csv)
        print(f"Saved CSV report to : {out}")

    if args.review_dir:
        dup_paths = [
            item["path"]
            for grp in report["groups"]
            for item in grp["items"]
            if not item.get("is_recommended_keep")
        ]
        if not dup_paths:
            print("\nNo duplicate files to move.")
        else:
            outcome = move_to_review(dup_paths, args.review_dir, dry_run=args.dry_run)
            verb = "Would move" if args.dry_run else "Moved"
            print(
                f"\n{verb} {outcome['moved_count']} duplicate copy(ies) "
                f"({format_bytes(outcome['total_bytes'])}) to {outcome['review_dir']}"
            )
            if not args.dry_run and outcome["moved_count"]:
                print(
                    f"Restore anytime with: python3 -m dupfinder restore --review-dir \"{outcome['review_dir']}\""
                )
    return 0


def _cmd_restore(args: argparse.Namespace) -> int:
    outcome = restore_batch(args.review_dir, batch_id=args.batch_id, dry_run=args.dry_run)
    verb = "Would restore" if args.dry_run else "Restored"
    print(
        f"{verb} {outcome['restored_count']} file(s) from {outcome['review_dir']}"
        + (f" (batch {outcome['batch_id']})" if outcome.get("batch_id") else "")
    )
    if outcome.get("message"):
        print(outcome["message"])
    for err in outcome.get("errors", []):
        print(f"  [SKIP] {err['path']}: {err['error']}", file=sys.stderr)
    return 0 if not outcome.get("errors") else 2


def _cmd_empty_quarantine(args: argparse.Namespace) -> int:
    if not args.yes:
        print("Pass --yes to permanently delete quarantined files.", file=sys.stderr)
        return 1
    outcome = delete_review_files(args.review_dir, batch_id=args.batch_id)
    print(
        f"Permanently deleted {outcome['deleted_count']} file(s) "
        f"({outcome['freed_bytes_human']}) from {outcome['review_dir']}"
    )
    return 0 if not outcome.get("errors") else 2


def _cmd_serve(args: argparse.Namespace) -> int:
    from .api import run_server

    run_server(
        default_review_dir=args.review_dir,
        host=args.host,
        port=args.port,
        reload=args.reload,
        open_browser=not args.no_browser,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dupfinder",
        description="Fast exact duplicate image and video finder using SHA-256.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan folders for 100%% exact duplicate copies.")
    p_scan.add_argument("folders", nargs="+", help="One or more folders to scan.")
    p_scan.add_argument("--no-recursive", action="store_true")
    p_scan.add_argument("--images-only", action="store_true", help="Exclude video files.")
    p_scan.add_argument(
        "--bytes-only",
        action="store_true",
        help="Skip decoded pixel/frame matching and only compare raw file bytes (SHA-256).",
    )
    p_scan.add_argument("--exclude", action="append", default=[], metavar="DIR")
    p_scan.add_argument("--keep-strategy", choices=KEEP_STRATEGIES, default=DEFAULT_KEEP_STRATEGY)
    p_scan.add_argument("--primary-folder", default=None)
    p_scan.add_argument("--max-groups", type=int, default=25)
    p_scan.add_argument("--export-json", default=None, metavar="FILE")
    p_scan.add_argument("--export-csv", default=None, metavar="FILE")
    p_scan.add_argument("--review-dir", default=None, metavar="DIR")
    p_scan.add_argument("--dry-run", action="store_true")
    p_scan.add_argument("--quiet", action="store_true")
    p_scan.set_defaults(func=_cmd_scan)

    p_res = sub.add_parser("restore", help="Restore moved duplicates from quarantine.")
    p_res.add_argument("--review-dir", required=True)
    p_res.add_argument("--batch-id", default=None)
    p_res.add_argument("--dry-run", action="store_true")
    p_res.set_defaults(func=_cmd_restore)

    p_del = sub.add_parser("empty-quarantine", help="Permanently delete quarantined duplicates.")
    p_del.add_argument("--review-dir", required=True)
    p_del.add_argument("--batch-id", default=None)
    p_del.add_argument("--yes", action="store_true")
    p_del.set_defaults(func=_cmd_empty_quarantine)

    p_serve = sub.add_parser("serve", help="Start the FastAPI backend and minimalist web UI.")
    p_serve.add_argument("--review-dir", default="artifacts/review_duplicates")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.add_argument("--no-browser", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
