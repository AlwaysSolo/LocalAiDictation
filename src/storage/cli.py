"""CLI helper to manage Phase 4 vocabulary, tone rules, active window check, and config.

Examples:
    .\\.venv\\Scripts\\python.exe -m src.storage.cli vocab add "LocalFlow" --lang en
    .\\.venv\\Scripts\\python.exe -m src.storage.cli vocab add "می‌خواهم" --lang fa
    .\\.venv\\Scripts\\python.exe -m src.storage.cli vocab list
    .\\.venv\\Scripts\\python.exe -m src.storage.cli tones list
    .\\.venv\\Scripts\\python.exe -m src.storage.cli active --delay 3
    .\\.venv\\Scripts\\python.exe -m src.storage.cli config show
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from src.llm.snippet_matcher import match_snippets, restore_placeholders
from src.storage.config import DEFAULT_CONFIG_PATH, DEFAULT_DB_PATH, load_config
from src.storage.database import Database
from src.storage.snippets import SnippetRepository
from src.storage.tone_rules import ToneRulesRepository
from src.storage.vocabulary import VocabularyRepository
from src.win32.active_window import capture_active_window


def _configure_utf8_console() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LocalFlow Phase 4 storage & context CLI")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="JSON config path")
    sub = parser.add_subparsers(dest="section", required=True)

    # vocab subcommands
    vocab_p = sub.add_parser("vocab", help="Manage custom dictionary terms")
    vocab_sub = vocab_p.add_subparsers(dest="action", required=True)
    v_add = vocab_sub.add_parser("add", help="Add a custom vocabulary term")
    v_add.add_argument("term", type=str)
    v_add.add_argument("--lang", choices=("both", "en", "fa"), default="both")
    v_add.add_argument("--notes", type=str, default="")
    vocab_sub.add_parser("list", help="List custom vocabulary terms")
    v_rem = vocab_sub.add_parser("remove", help="Remove a vocabulary term or ID")
    v_rem.add_argument("term_or_id", type=str)

    # tones subcommands
    tones_p = sub.add_parser("tones", help="Manage app/title tone adaptation rules")
    tones_sub = tones_p.add_subparsers(dest="action", required=True)
    tones_sub.add_parser("list", help="List tone rules ordered by priority")
    t_add = tones_sub.add_parser("add", help="Add a custom tone rule")
    t_add.add_argument("name", type=str)
    t_add.add_argument("--tone", choices=("default", "casual", "professional", "technical"), required=True)
    t_add.add_argument("--exe", type=str, default="", help="Executable name(s), comma-separated")
    t_add.add_argument("--title", type=str, default="", help="Window title substring(s), comma-separated")
    t_add.add_argument("--priority", type=int, default=10, help="Lower runs first (default: 10)")
    t_rem = tones_sub.add_parser("remove", help="Remove a tone rule by ID")
    t_rem.add_argument("rule_id", type=int)

    # snippets subcommands
    snip_p = sub.add_parser("snippets", help="Manage voice snippets (exact & inline)")
    snip_sub = snip_p.add_subparsers(dest="action", required=True)
    s_add = snip_sub.add_parser("add", help="Add a voice snippet")
    s_add.add_argument("trigger", type=str)
    s_add.add_argument("expansion", type=str)
    s_add.add_argument("--mode", choices=("exact", "inline"), default="exact")
    snip_sub.add_parser("list", help="List voice snippets")
    s_rem = snip_sub.add_parser("remove", help="Remove a snippet by ID or trigger")
    s_rem.add_argument("trigger_or_id", type=str)
    s_test = snip_sub.add_parser("test", help="Test how an utterance matches configured snippets")
    s_test.add_argument("utterance", type=str)

    # active window check
    active_p = sub.add_parser("active", help="Inspect focused window and resolved tone")
    active_p.add_argument("--delay", type=float, default=0.0, help="Seconds to wait before capturing")

    # config inspection
    cfg_p = sub.add_parser("config", help="Inspect persisted user config")
    cfg_sub = cfg_p.add_subparsers(dest="action", required=True)
    cfg_sub.add_parser("show", help="Print current config JSON")

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    args = build_parser().parse_args(argv)

    if args.section == "config":
        cfg = load_config(args.config)
        print(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
        return 0

    with Database(args.db) as db:
        if args.section == "vocab":
            repo = VocabularyRepository(db)
            if args.action == "add":
                entry = repo.add(args.term, language=args.lang, notes=args.notes)
                print(f"Added [{entry.id}] {entry.term} (lang={entry.language})")
                return 0
            if args.action == "list":
                entries = repo.list_entries()
                if not entries:
                    print("Vocabulary is empty.")
                    return 0
                for e in entries:
                    status = "ON" if e.enabled else "OFF"
                    notes = f" — {e.notes}" if e.notes else ""
                    print(f"  [{e.id:>2}] ({status}) [{e.language:<4}] {e.term}{notes}")
                print(f"Whisper prompt preview: {repo.build_whisper_prompt()!r}")
                return 0
            if args.action == "remove":
                target: str | int = int(args.term_or_id) if args.term_or_id.isdigit() else args.term_or_id
                removed = repo.remove(target)
                print("Removed." if removed else "Not found.")
                return 0 if removed else 1

        if args.section == "tones":
            repo = ToneRulesRepository(db)
            if args.action == "list":
                for r in repo.list_rules():
                    status = "ON" if r.enabled else "OFF"
                    scope = f"exe={r.exe_pattern or '-'} title={r.title_pattern or '-'}"
                    print(f"  [{r.id:>2}] p={r.priority:<3} ({status}) {r.tone:<12} | {r.name:<20} | {scope}")
                return 0
            if args.action == "add":
                rule = repo.add_rule(
                    args.name,
                    tone=args.tone,
                    exe_pattern=args.exe,
                    title_pattern=args.title,
                    priority=args.priority,
                )
                print(f"Added rule [{rule.id}] {rule.name} -> {rule.tone} (priority={rule.priority})")
                return 0
            if args.action == "remove":
                removed = repo.remove_rule(args.rule_id)
                print("Removed." if removed else "Not found.")
                return 0 if removed else 1

        if args.section == "snippets":
            repo = SnippetRepository(db)
            if args.action == "add":
                entry = repo.add(args.trigger, args.expansion, match_mode=args.mode)
                print(f"Added snippet [{entry.id}] ({entry.match_mode}) '{entry.trigger}' -> {entry.expansion!r}")
                return 0
            if args.action == "list":
                entries = repo.list_entries()
                if not entries:
                    print("No snippets configured.")
                    return 0
                for e in entries:
                    status = "ON" if e.enabled else "OFF"
                    preview = e.expansion.replace("\n", "\\n")
                    print(f"  [{e.id:>2}] ({status}) [{e.match_mode:<6}] {e.trigger!r} -> {preview}")
                return 0
            if args.action == "remove":
                target = int(args.trigger_or_id) if args.trigger_or_id.isdigit() else args.trigger_or_id
                removed = repo.remove(target)
                print("Removed." if removed else "Not found.")
                return 0 if removed else 1
            if args.action == "test":
                result = match_snippets(args.utterance, repo.list_entries(enabled_only=True))
                print(f"Mode     : {result.mode}")
                print(f"Triggers : {', '.join(result.matched_triggers) or '(none)'}")
                if result.mode == "exact":
                    print(f"Expanded : {result.exact_expansion}")
                elif result.mode == "inline":
                    restored, _ = restore_placeholders(result.text_for_llm, result.placeholders)
                    print(f"For LLM  : {result.text_for_llm}")
                    print(f"Restored : {restored}")
                else:
                    print(f"Output   : {args.utterance}")
                return 0

        if args.section == "active":
            if args.delay > 0:
                print(f"Switch to your target app — capturing in {args.delay:.1f}s...")
                time.sleep(args.delay)
            info = capture_active_window()
            match = ToneRulesRepository(db).match_tone(info)
            print(f"HWND    : {info.hwnd}")
            print(f"PID     : {info.pid}")
            print(f"Exe     : {info.exe_name or '(none)'}")
            print(f"Browser : {info.is_browser}")
            print(f"Title   : {info.window_title or '(none)'}")
            print(f"Tone    : {match.tone} (rule={match.rule_name}, matched_by={match.matched_by})")
            return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
