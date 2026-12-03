"""
validate_arch.py — run this from the repo root to check architecture readiness.

Usage:
    python validate_arch.py

Expected output for the complete enterprise-ai-assistant spec: score 100/100.
"""

import sys
from pathlib import Path
from typing import Any, Sequence

from app.core.arch_spec import ARCHITECTURE_SPEC
from app.core.architecture_validator import ArchitectureValidator
from app.production.inventory import DEFAULT_MULTIPLIER_LIMIT, STAGING_DECLARED, STAGING_REQUEST_PATH

REPO_ROOT = Path(__file__).resolve().parent


def check_inventory(
    root: Path,
    path: Sequence[str],
    declared: Sequence[dict[str, Any]] = (),
    limit: int = DEFAULT_MULTIPLIER_LIMIT,
) -> list[str]:
    """Проверка курса 11: ретраи слоёв на пути запроса не умножаются сверх limit.

    # TODO: собрать инвентарь пакета app из папки root (scan_package), слить его с декларацией
    #       declared (load_declared + merge_inventories) и вернуть check_retry_multiplication(..., path, limit).
    #       Все функции — из app.production.inventory.
    """
    ...


def main() -> None:
    validator = ArchitectureValidator()

    issues = validator.validate(ARCHITECTURE_SPEC)
    score = validator.get_score(ARCHITECTURE_SPEC)
    suggestions = validator.suggest_improvements(ARCHITECTURE_SPEC)

    print(f"Architecture readiness score: {score}/100")
    print()

    if not issues:
        print("All production readiness checks passed.")
    else:
        print(f"Issues found ({len(issues)}):")
        for issue in issues:
            print(f"  - {issue}")
        print()
        print("Suggestions:")
        for suggestion in suggestions:
            print(f"  * {suggestion}")

    print()
    inventory_issues = check_inventory(REPO_ROOT, STAGING_REQUEST_PATH, STAGING_DECLARED)
    if inventory_issues is None:
        print("Inventory check: not implemented yet (course 11, lesson 1.1)")
        return
    if not inventory_issues:
        print("Inventory check passed: retries do not multiply on the request path.")
    else:
        print(f"Inventory issues ({len(inventory_issues)}):")
        for issue in inventory_issues:
            print(f"  - {issue}")
        sys.exit(1)


if __name__ == "__main__":
    main()
