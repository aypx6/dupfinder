"""Command-line interface for the DINOv2 + FAISS Duplicate Image & Video Finder."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import (
    DEFAULT_DINOV2_MODEL,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_KEEP_STRATEGY,
    DEFAULT_THRESHOLD,
    KEEP_STRATEGIES,
    VALID_DINOV2_MODELS,
    VALID_IMAGE_SIZES,
    format_bytes,
)
from .review import delete_review_files, move_to_review, restore_batch


def _print_cluster_report(report: dict, max_groups: int = 25) -> None:
    s = report["summary"]
    model = s.get("model", {})
    print("=" * 72)
    print("DINOv2 Duplicate Finder — Cluster Report")
    print("=" * 72)
    print(f"Model             : {model.get('model_name', 'dinov2')} ({model.get('embed_dim', '?')}-d)")
    print(f"Index directory   : {s['index_dir']}")
    print(f"Indexed items     : {s['total_indexed']}")
    print(f"Cosine threshold  : {s['threshold']:.3f} (top_k={s['top_k']}, keep={s.get('keep_strategy', 'quality')})")
    print(
        f"Duplicate groups  : {s['total_groups']} "
        f"({s['exact_groups']} exact, {s['near_duplicate_groups']} near-duplicate)"
    )
    print(f"Redundant files   : {s['redundant_files']}")
    print(f"Reclaimable space : {s['reclaimable_human']}")
    print(f"Search elapsed    : {s['elapsed_seconds']:.3f}s")
    print("-" * 72)

    groups = report.get("groups", [])
    if not groups:
        print("No duplicate or near-duplicate groups found above the threshold.")
        return

    for grp in groups[:max_groups]:
        kind = "EXACT" if grp["match_type"] == "exact" else f"NEAR-DUP (min sim {grp['min_similarity']:.3f})"
        print(
            f"\n[{grp['group_id']}] {kind} — {grp['count']} items "
            f"(reclaimable {grp['reclaimable_human']})"
        )
        for item in grp["items"]:
            role = "KEEP" if item["is_recommended_keep"] else "DUP "
            dims = f"{item['width']}x{item['height']}" if item.get("width") else "?"
            sharp = f", sharp={item.get('sharpness', 0):.0f}" if item.get("sharpness") else ""
            print(
                f"  [{role}] sim={item['similarity_to_keep']:.4f}  "
                f"({dims}, {item['size_human']}{sharp})  {item['path']}"
            )

    remaining = len(groups) - max_groups
    if remaining > 0:
        print(
            f"\n... and {remaining} more group(s). "
            "Use --export-json/--export-csv or `siamese-dup serve` to inspect all."
        )


def _cmd_index(args: argparse.Namespace) -> int:
    from .indexer import build_and_save_faiss_index

    last_pct = {"val": -1}

    def _progress(done: int, total: int, message: str = "") -> None:
        if args.quiet or total <= 0 or not sys.stderr.isatty():
            return
        pct = int((done / total) * 100)
        if pct != last_pct["val"] or done == total:
            last_pct["val"] = pct
            text = message or f"Encoding {done}/{total}"
            sys.stderr.write(f"\r{text} ({pct}%)")
            if done == total:
                sys.stderr.write("\n")
            sys.stderr.flush()

    exclude_dirs = list(args.exclude or [])
    exclude_dirs.append(args.index_dir)

    summary = build_and_save_faiss_index(
        folders=args.folders,
        index_dir=args.index_dir,
        model_name=args.model,
        image_size=args.image_size,
        batch_size=args.batch_size,
        recursive=not args.no_recursive,
        include_videos=args.include_videos,
        video_frames=args.video_frames,
        incremental=not args.no_incremental,
        exclude_dirs=exclude_dirs,
        device=args.device,
        on_progress=_progress,
    )
    st = summary.get("stats", {})
    print(
        f"Indexed {summary['count']} item(s) with {summary['model']['model_name']} "
        f"-> {summary['embed_dim']}-d FAISS IndexFlatIP at {summary['index_dir']} "
        f"in {summary['elapsed_seconds']:.2f}s "
        f"(reused={st.get('reused_from_cache', 0)}, exact_skipped={st.get('exact_dedup_skipped', 0)}, "
        f"encoded={st.get('newly_encoded', 0)}, skipped={summary['error_count']})"
    )
    return 0


def _cmd_find_duplicates(args: argparse.Namespace) -> int:
    from .indexer import export_report_csv, export_report_json, find_duplicate_clusters

    report = find_duplicate_clusters(
        args.index_dir,
        threshold=args.threshold,
        top_k=args.top_k,
        keep_strategy=args.keep_strategy,
        primary_folder=args.primary_folder,
    )
    _print_cluster_report(report, max_groups=args.max_groups)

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
                f"\n{verb} {outcome['moved_count']} duplicate file(s) "
                f"({format_bytes(outcome['total_bytes'])}) to {outcome['review_dir']}"
            )
            if not args.dry_run and outcome["moved_count"]:
                print(
                    f"Restore anytime with: python3 -m siamese_dup restore --review-dir \"{outcome['review_dir']}\""
                )
            for err in outcome["errors"]:
                print(f"  [ERROR] {err['path']}: {err['error']}", file=sys.stderr)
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
        default_index_dir=args.index_dir,
        default_review_dir=args.review_dir,
        host=args.host,
        port=args.port,
        reload=args.reload,
        open_browser=not args.no_browser,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="siamese-dup",
        description="Pretrained DINOv2 + FAISS duplicate image and video finder.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # index
    p_idx = sub.add_parser("index", help="Encode folders with pretrained DINOv2 and build a FAISS IndexFlatIP.")
    p_idx.add_argument("folders", nargs="+", help="One or more folders to index.")
    p_idx.add_argument("--index-dir", default="artifacts/faiss_index", help="Output directory for index bundle.")
    p_idx.add_argument("--model", choices=VALID_DINOV2_MODELS, default=DEFAULT_DINOV2_MODEL, help="DINOv2 model variant.")
    p_idx.add_argument("--image-size", type=int, choices=VALID_IMAGE_SIZES, default=DEFAULT_IMAGE_SIZE)
    p_idx.add_argument("--batch-size", type=int, default=32)
    p_idx.add_argument("--no-recursive", action="store_true")
    p_idx.add_argument("--include-videos", action="store_true", help="Also scan video files (requires opencv or ffmpeg).")
    p_idx.add_argument("--video-frames", type=int, default=6, help="Keyframes sampled per video (default: 6).")
    p_idx.add_argument("--no-incremental", action="store_true", help="Re-encode all files instead of reusing cached vectors.")
    p_idx.add_argument("--exclude", action="append", default=[], metavar="DIR")
    p_idx.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu.")
    p_idx.add_argument("--quiet", action="store_true")
    p_idx.set_defaults(func=_cmd_index)

    # find-duplicates
    p_find = sub.add_parser("find-duplicates", help="Query FAISS index and cluster near-duplicate items.")
    p_find.add_argument("--index-dir", default="artifacts/faiss_index")
    p_find.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p_find.add_argument("--top-k", type=int, default=50)
    p_find.add_argument("--keep-strategy", choices=KEEP_STRATEGIES, default=DEFAULT_KEEP_STRATEGY)
    p_find.add_argument("--primary-folder", default=None, help="Preferred folder when --keep-strategy=primary_folder.")
    p_find.add_argument("--max-groups", type=int, default=25)
    p_find.add_argument("--export-json", default=None, metavar="FILE")
    p_find.add_argument("--export-csv", default=None, metavar="FILE")
    p_find.add_argument("--review-dir", default=None, metavar="DIR")
    p_find.add_argument("--dry-run", action="store_true")
    p_find.set_defaults(func=_cmd_find_duplicates)

    # restore
    p_res = sub.add_parser("restore", help="Restore moved duplicates from a review folder.")
    p_res.add_argument("--review-dir", required=True)
    p_res.add_argument("--batch-id", default=None)
    p_res.add_argument("--dry-run", action="store_true")
    p_res.set_defaults(func=_cmd_restore)

    # empty-quarantine
    p_del = sub.add_parser("empty-quarantine", help="Permanently delete quarantined duplicates.")
    p_del.add_argument("--review-dir", required=True)
    p_del.add_argument("--batch-id", default=None)
    p_del.add_argument("--yes", action="store_true", help="Confirm permanent deletion.")
    p_del.set_defaults(func=_cmd_empty_quarantine)

    # serve
    p_serve = sub.add_parser("serve", help="Start the FastAPI backend and web UI.")
    p_serve.add_argument("--index-dir", default="artifacts/faiss_index")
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
