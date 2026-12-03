"""
validate_arch.py — run this from the repo root to check architecture readiness.

Usage:
    python validate_arch.py

Expected output for the complete enterprise-ai-assistant spec: score 100/100.
"""

import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from app.core.arch_spec import ARCHITECTURE_SPEC, production_layer_spec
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


def check_production_layer(root: Path) -> Optional[list[str]]:
    """Проверка курса 11: слой app/production/ и его артефакты на месте.

    # TODO: spec = production_layer_spec(root). Вернуть список замечаний (пустой, если spec["enabled"]), в порядке:
    #       по одному "missing module: app/production/<имя>.py" на каждый spec["missing_modules"];
    #       по одному "missing ADR: <префикс>" на каждый spec["missing_adrs"];
    #       "no runbooks in docs/runbooks" при runbook_count == 0;
    #       "missing docs/postmortems/TEMPLATE.md" при отсутствии шаблона.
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
    failed = False
    inventory_issues = check_inventory(REPO_ROOT, STAGING_REQUEST_PATH, STAGING_DECLARED)
    if inventory_issues is None:
        print("Inventory check: not implemented yet (course 11, lesson 1.1)")
    elif not inventory_issues:
        print("Inventory check passed: retries do not multiply on the request path.")
    else:
        print(f"Inventory issues ({len(inventory_issues)}):")
        for issue in inventory_issues:
            print(f"  - {issue}")
        failed = True

    print()
    production_issues = check_production_layer(REPO_ROOT)
    if production_issues is None:
        print("Production layer check: not implemented yet (course 11, lesson 8.1)")
    elif not production_issues:
        print("Production layer check passed: modules, ADR, runbooks and postmortem template are in place.")
    else:
        print(f"Production layer issues ({len(production_issues)}):")
        for issue in production_issues:
            print(f"  - {issue}")
        failed = True

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
