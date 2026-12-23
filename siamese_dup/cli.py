"""Command-line interface for the DINOv2 + FAISS Duplicate Image Finder."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import (
    DEFAULT_DINOV2_MODEL,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_THRESHOLD,
    VALID_DINOV2_MODELS,
    VALID_IMAGE_SIZES,
    format_bytes,
)
from .review import move_to_review, restore_batch


def _print_cluster_report(report: dict, max_groups: int = 25) -> None:
    s = report["summary"]
    model = s.get("model", {})
    print("=" * 72)
    print("DINOv2 Duplicate Image Finder — Cluster Report")
    print("=" * 72)
    print(f"Model             : {model.get('model_name', 'dinov2')} ({model.get('embed_dim', '?')}-d)")
    print(f"Index directory   : {s['index_dir']}")
    print(f"Indexed images    : {s['total_indexed']}")
    print(f"Cosine threshold  : {s['threshold']:.3f} (top_k={s['top_k']})")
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
            f"\n[{grp['group_id']}] {kind} — {grp['count']} files "
            f"(reclaimable {grp['reclaimable_human']})"
        )
        for item in grp["items"]:
            role = "KEEP" if item["is_recommended_keep"] else "DUP "
            dims = f"{item['width']}x{item['height']}" if item.get("width") else "?"
            print(
                f"  [{role}] sim={item['similarity_to_keep']:.4f}  "
                f"({dims}, {item['size_human']})  {item['path']}"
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

    def _progress(done: int, total: int) -> None:
        if args.quiet or total <= 0 or not sys.stderr.isatty():
            return
        pct = int((done / total) * 100)
        if pct != last_pct["val"] or done == total:
            last_pct["val"] = pct
            sys.stderr.write(f"\rEncoding with {args.model}: {done}/{total} ({pct}%)")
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
        exclude_dirs=exclude_dirs,
        device=args.device,
        on_progress=_progress,
    )
    print(
        f"Indexed {summary['count']} image(s) with {summary['model']['model_name']} "
        f"-> {summary['embed_dim']}-d FAISS IndexFlatIP at {summary['index_dir']} "
        f"in {summary['elapsed_seconds']:.2f}s (skipped={summary['error_count']})"
    )
    return 0


def _cmd_find_duplicates(args: argparse.Namespace) -> int:
    from .indexer import export_report_csv, export_report_json, find_duplicate_clusters

    report = find_duplicate_clusters(
        args.index_dir,
        threshold=args.threshold,
        top_k=args.top_k,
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
        description="Pretrained DINOv2 + FAISS duplicate and near-duplicate image finder.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # index
    p_idx = sub.add_parser("index", help="Encode folders with pretrained DINOv2 and build a FAISS IndexFlatIP.")
    p_idx.add_argument("folders", nargs="+", help="One or more folders of images to index.")
    p_idx.add_argument("--index-dir", default="artifacts/faiss_index", help="Output directory for index bundle.")
    p_idx.add_argument("--model", choices=VALID_DINOV2_MODELS, default=DEFAULT_DINOV2_MODEL, help="DINOv2 ViT model variant.")
    p_idx.add_argument("--image-size", type=int, choices=VALID_IMAGE_SIZES, default=DEFAULT_IMAGE_SIZE, help="Input resolution (multiple of 14).")
    p_idx.add_argument("--batch-size", type=int, default=32)
    p_idx.add_argument("--no-recursive", action="store_true")
    p_idx.add_argument("--exclude", action="append", default=[], metavar="DIR")
    p_idx.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu.")
    p_idx.add_argument("--quiet", action="store_true")
    p_idx.set_defaults(func=_cmd_index)

    # find-duplicates
    p_find = sub.add_parser("find-duplicates", help="Query FAISS index and cluster near-duplicate images.")
    p_find.add_argument("--index-dir", default="artifacts/faiss_index", help="Path to FAISS index directory.")
    p_find.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help=f"Cosine similarity threshold (default: {DEFAULT_THRESHOLD}).")
    p_find.add_argument("--top-k", type=int, default=50, help="Nearest neighbors to inspect per image.")
    p_find.add_argument("--max-groups", type=int, default=25)
    p_find.add_argument("--export-json", default=None, metavar="FILE")
    p_find.add_argument("--export-csv", default=None, metavar="FILE")
    p_find.add_argument("--review-dir", default=None, metavar="DIR", help="Safely move non-recommended duplicates into DIR.")
    p_find.add_argument("--dry-run", action="store_true", help="Preview review moves without moving files.")
    p_find.set_defaults(func=_cmd_find_duplicates)

    # restore
    p_res = sub.add_parser("restore", help="Restore moved duplicates from a review folder.")
    p_res.add_argument("--review-dir", required=True, help="Review/quarantine folder containing manifest.json.")
    p_res.add_argument("--batch-id", default=None, help="Specific batch ID (defaults to latest active batch).")
    p_res.add_argument("--dry-run", action="store_true")
    p_res.set_defaults(func=_cmd_restore)

    # serve (FastAPI + Uvicorn backend & web UI)
    p_serve = sub.add_parser("serve", help="Start the FastAPI backend and web UI.")
    p_serve.add_argument("--index-dir", default="artifacts/faiss_index", help="Default FAISS index directory.")
    p_serve.add_argument("--review-dir", default="artifacts/review_duplicates", help="Default review/quarantine directory.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload for development.")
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
