"""Bundles modular `rescue_bot/` source files into one standalone .py for Erebus submission."""

import argparse
import ast
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


MODULE_ORDER: List[str] = [
    "config.py",
    "logging_utils.py",
    "hal.py",
    "camera.py",
    "victim_recognition.py",
    "cognitive_recognition.py",
    "sensors.py",
    "perception.py",
    "localization.py",
    "target_localization.py",
    "target_registry.py",
    "terrain.py",
    "obstacle_detection.py",
    "maze_map.py",
    "path_planner.py",
    "kinematics.py",
    "comms.py",
    "rescue_reporting.py",
    "watchdog.py",
    "rescue_coordinator.py",
    "exploration.py",
    "perception_eval.py",
    "main.py",
]


def _extract_imports_and_body(source: str, filename: str) -> Tuple[List[str], List[str]]:
    """Split module source into external top-level imports and body lines using AST."""
    tree = ast.parse(source, filename=filename)
    lines = source.splitlines()

    skip_line_indices: Set[int] = set()
    external_imports: List[str] = []

    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith("rescue_bot"):
                for ln in range(node.lineno - 1, node.end_lineno):
                    skip_line_indices.add(ln)
            elif node.level > 0:
                for ln in range(node.lineno - 1, node.end_lineno):
                    skip_line_indices.add(ln)
            else:
                stmt = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                external_imports.append(stmt)
                for ln in range(node.lineno - 1, node.end_lineno):
                    skip_line_indices.add(ln)
        elif isinstance(node, ast.Import):
            stmt = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            external_imports.append(stmt)
            for ln in range(node.lineno - 1, node.end_lineno):
                skip_line_indices.add(ln)
        elif isinstance(node, ast.If):
            # Strip direct-run sys.path shim from main.py if present
            segment = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            if "_repo_root" in segment and "sys.path.insert" in segment:
                for ln in range(node.lineno - 1, node.end_lineno):
                    skip_line_indices.add(ln)

    # Also skip leading module docstring lines cleanly; section banner replaces them
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(
        getattr(tree.body[0], "value", None), ast.Constant
    ) and isinstance(tree.body[0].value.value, str):
        doc_node = tree.body[0]
        for ln in range(doc_node.lineno - 1, doc_node.end_lineno):
            skip_line_indices.add(ln)

    body_lines = [line for idx, line in enumerate(lines) if idx not in skip_line_indices]
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()

    return external_imports, body_lines


def _merge_imports(import_statements: List[str]) -> List[str]:
    """Deduplicate and group external top-level imports cleanly."""
    plain_imports: Set[str] = set()
    from_imports: Dict[str, Set[str]] = {}

    for stmt in import_statements:
        parsed = ast.parse(stmt).body[0]
        if isinstance(parsed, ast.Import):
            for alias in parsed.names:
                plain_imports.add(
                    f"import {alias.name}" if alias.asname is None else f"import {alias.name} as {alias.asname}"
                )
        elif isinstance(parsed, ast.ImportFrom) and parsed.module:
            names = from_imports.setdefault(parsed.module, set())
            for alias in parsed.names:
                names.add(alias.name if alias.asname is None else f"{alias.name} as {alias.asname}")

    ordered: List[str] = []
    for mod in sorted(from_imports):
        items = ", ".join(sorted(from_imports[mod]))
        ordered.append(f"from {mod} import {items}")
    for imp in sorted(plain_imports):
        ordered.append(imp)
    return ordered


def bundle_controller(
    src_dir: Path,
    output_path: Path,
    module_order: List[str] = MODULE_ORDER,
    competition_entry: bool = False,
    build_id: str = "rescue_bot_bundled",
    override_files: Optional[Dict[str, Path]] = None,
) -> Path:
    """Combine `rescue_bot/` modules into a single standalone Python controller file."""
    all_imports: List[str] = []
    sections: List[str] = []

    for mod_name in module_order:
        mod_path = (override_files or {}).get(mod_name) or (src_dir / mod_name)
        if not mod_path.is_file():
            raise FileNotFoundError(f"Expected source module not found: {mod_path}")
        source = mod_path.read_text(encoding="utf-8")
        if mod_name == "main.py":
            if competition_entry and "STANDALONE_COMPETITION_DEFAULT: bool = False" in source:
                source = source.replace(
                    "STANDALONE_COMPETITION_DEFAULT: bool = False",
                    "STANDALONE_COMPETITION_DEFAULT: bool = True",
                    1,
                )
            if build_id and 'CONTROLLER_BUILD_ID: str = "rescue_bot_modular"' in source:
                source = source.replace(
                    'CONTROLLER_BUILD_ID: str = "rescue_bot_modular"',
                    f'CONTROLLER_BUILD_ID: str = "{build_id}"',
                    1,
                )
        ext_imports, body_lines = _extract_imports_and_body(source, str(mod_path))
        all_imports.extend(ext_imports)
        banner = f"# {'=' * 74}\n# Module: rescue_bot/{mod_name}\n# {'=' * 74}"
        sections.append(f"{banner}\n" + "\n".join(body_lines))

    merged_imports = _merge_imports(all_imports)
    header = (
        '"""Auto-generated single-file Erebus controller bundled from rescue_bot/.\n'
        'Upload this file via MainSupervisorWindow -> Load (robot0Controller).\n'
        '"""\n\n'
        + "\n".join(merged_imports)
        + "\n\n"
    )
    bundled_source = header + "\n\n\n".join(sections) + "\n"

    # Validate syntax before writing output
    ast.parse(bundled_source, filename=str(output_path))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(bundled_source, encoding="utf-8")
    return output_path


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Bundle rescue_bot into a standalone Erebus controller.")
    parser.add_argument("--src-dir", type=Path, default=repo_root / "rescue_bot")
    parser.add_argument("--out-file", type=Path, default=repo_root / "dist" / "rescue_bot_bundled.py")
    parser.add_argument("--main-file", type=Path, default=None)
    parser.add_argument("--competition-entry", action="store_true")
    parser.add_argument("--build-id", type=str, default="rescue_bot_bundled")
    args = parser.parse_args()

    overrides = {"main.py": args.main_file} if args.main_file is not None else None
    written = bundle_controller(
        args.src_dir,
        args.out_file,
        competition_entry=bool(args.competition_entry),
        build_id=args.build_id,
        override_files=overrides,
    )
    print(f"Bundled single-file controller written to: {written} ({written.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
