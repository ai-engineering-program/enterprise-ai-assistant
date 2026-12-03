import ast
from pathlib import Path

import pytest

from app.production.inventory import (
    KIND_CACHE,
    KIND_RETRY,
    KIND_TIMEOUT,
    STAGING_DECLARED,
    STAGING_REQUEST_PATH,
    CascadeReport,
    Component,
    DuplicateGroup,
    InventoryError,
    Mechanism,
    cascade_report,
    check_retry_multiplication,
    component_from_dict,
    find_duplicates,
    find_number,
    load_declared,
    merge_inventories,
    retry_multiplier,
    scan_module,
    scan_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

ROUTING_SRC = '''"""Ретраи маршрутизации по моделям.

Вторая строка docstring не нужна.
"""
DEFAULT_MAX_ATTEMPTS = 3
MAX_ATTEMPTS = 9


class RetryPolicy:
    pass


def with_deadline():
    pass
'''

STRUCTURED_SRC = '''
from dataclasses import dataclass


@dataclass
class OutputRetryPolicy:
    max_attempts: int = 3
'''

RELIABILITY_SRC = '''
def jittered_backoff(attempt, max_attempts=3):
    return attempt
'''

CACHE_A_SRC = '''
class ResponseCache:
    def __init__(self, ttl_s: float = 3600.0):
        self.ttl_s = ttl_s
'''

CACHE_B_SRC = '''
class SemanticCache:
    def __init__(self, *, threshold=0.9, ttl_s=600.0):
        pass
'''


def make_package(root: Path, files: dict[str, str]) -> None:
    for rel, src in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src, encoding="utf-8")


@pytest.fixture
def mini(tmp_path):
    make_package(
        tmp_path,
        {
            "app/__init__.py": "",
            "app/routing/__init__.py": "",
            "app/routing/retry.py": ROUTING_SRC,
            "app/structured/__init__.py": "",
            "app/structured/retry.py": STRUCTURED_SRC,
            "app/reliability/__init__.py": "",
            "app/reliability/retry_policy.py": RELIABILITY_SRC,
            "app/cache/__init__.py": "",
            "app/cache/response_cache.py": CACHE_A_SRC,
            "app/rag/__init__.py": "",
            "app/rag/semantic_cache.py": CACHE_B_SRC,
            "app/ingestion/__init__.py": "",
            "app/ingestion/retry_dead_letter.py": "DEFAULT_MAX_ATTEMPTS = 5\ndef retry_later():\n    pass\n",
            "app/__pycache__/junk.py": "this is not python (",
        },
    )
    return tmp_path


def comp(module, *mechs, resp=""):
    return Component(module, "layer", resp, tuple(mechs))


def retry(attempts, name="R", budget_id=None, scope="llm_call"):
    return Mechanism(KIND_RETRY, name, scope, attempts=attempts, budget_id=budget_id)


# ------------------------------------------------------------------ упражнение 1


@pytest.mark.unit
class TestFindNumber:
    def parse(self, src):
        return ast.parse(src)

    def test_module_constant_has_priority_over_parameter(self):
        tree = self.parse("def f(max_attempts=7):\n    pass\nMAX_ATTEMPTS = 4\n")
        assert find_number(tree, ("DEFAULT_MAX_ATTEMPTS", "MAX_ATTEMPTS"), ("max_attempts",)) == 4

    def test_constant_name_order_is_priority(self):
        tree = self.parse("MAX_ATTEMPTS = 9\nDEFAULT_MAX_ATTEMPTS = 3\n")
        assert find_number(tree, ("DEFAULT_MAX_ATTEMPTS", "MAX_ATTEMPTS"), ()) == 3

    def test_annotated_constant_and_float(self):
        tree = self.parse("TTL_S: float = 12.5\n")
        assert find_number(tree, ("TTL_S",), ()) == 12.5

    def test_class_field_default(self):
        tree = self.parse("class P:\n    max_attempts: int = 3\n")
        assert find_number(tree, (), ("max_attempts",)) == 3

    def test_positional_and_keyword_only_defaults(self):
        pos = self.parse("def f(a, b=1, ttl_s=60.0):\n    pass\n")
        kw = self.parse("def f(a, *, ttl_s=30.0, other=None):\n    pass\n")
        assert find_number(pos, (), ("ttl_s",)) == 60.0
        assert find_number(kw, (), ("ttl_s",)) == 30.0

    def test_positional_defaults_align_to_last_parameters(self):
        tree = self.parse("def f(max_attempts, b=2):\n    pass\n")
        assert find_number(tree, (), ("max_attempts",)) is None

    def test_kw_only_without_default_is_skipped(self):
        tree = self.parse("def f(*, ttl_s, other=2):\n    pass\n")
        assert find_number(tree, (), ("ttl_s",)) is None

    def test_bool_and_non_constant_ignored(self):
        tree = self.parse("MAX_ATTEMPTS = True\nDEFAULT_MAX_ATTEMPTS = 2 + 1\n")
        assert find_number(tree, ("DEFAULT_MAX_ATTEMPTS", "MAX_ATTEMPTS"), ()) is None

    def test_async_function_default(self):
        tree = self.parse("async def f(timeout_s=2.5):\n    pass\n")
        assert find_number(tree, (), ("timeout_s",)) == 2.5


@pytest.mark.unit
class TestScanModule:
    def test_retry_with_responsibility_and_constants(self):
        c = scan_module(ROUTING_SRC, "app.routing.retry")
        assert c.module == "app.routing.retry"
        assert c.layer == "Routing (курс 5)"
        assert c.responsibility == "Ретраи маршрутизации по моделям."
        retry_m = c.mechanism(KIND_RETRY)
        assert (retry_m.name, retry_m.attempts, retry_m.scope) == ("RetryPolicy", 3, "llm_call")
        # with_deadline даёт механизм timeout; числа в модуле нет
        timeout_m = c.mechanism(KIND_TIMEOUT)
        assert timeout_m.name == "with_deadline" and timeout_m.timeout_s is None
        assert [m.kind for m in c.mechanisms] == [KIND_RETRY, KIND_TIMEOUT]

    def test_class_field_default_is_found(self):
        m = scan_module(STRUCTURED_SRC, "app.structured.retry").mechanism(KIND_RETRY)
        assert (m.name, m.attempts) == ("OutputRetryPolicy", 3)

    def test_function_parameter_default_and_first_definition_wins(self):
        src = "def backoff(max_attempts=4):\n    pass\n\ndef retry_again(max_attempts=8):\n    pass\n"
        m = scan_module(src, "app.reliability.x").mechanism(KIND_RETRY)
        assert (m.name, m.attempts) == ("backoff", 4)

    def test_one_definition_can_give_two_kinds(self):
        c = scan_module("class RetryCache:\n    pass\n", "app.cache.retry_cache")
        assert [m.kind for m in c.mechanisms] == [KIND_RETRY, KIND_CACHE]
        assert all(m.name == "RetryCache" for m in c.mechanisms)

    def test_cache_ttl_and_timeout_values(self):
        cache = scan_module(CACHE_A_SRC, "app.cache.response_cache").mechanism(KIND_CACHE)
        assert cache.ttl_s == 3600.0 and cache.scope == "response"
        timeout = scan_module("DEFAULT_TIMEOUT_S = 30\ndef call_timeout():\n    pass\n", "app.llm.x").mechanism(
            KIND_TIMEOUT
        )
        assert timeout.timeout_s == 30.0 and isinstance(timeout.timeout_s, float)

    def test_non_positive_and_non_integer_values_are_unknown(self):
        src = "DEFAULT_MAX_ATTEMPTS = 2.5\nDEFAULT_TTL_S = 0\nDEFAULT_TIMEOUT_S = -1\n"
        src += "def retry():\n    pass\ndef cache():\n    pass\ndef timeout():\n    pass\n"
        c = scan_module(src, "app.routing.z")
        assert c.mechanism(KIND_RETRY).attempts is None
        assert c.mechanism(KIND_CACHE).ttl_s is None
        assert c.mechanism(KIND_TIMEOUT).timeout_s is None

    def test_nested_definitions_do_not_count(self):
        src = "def outer():\n    def retry_inner():\n        pass\n\nretry_flag = 1\n"
        assert scan_module(src, "app.routing.nested").mechanisms == ()

    def test_no_docstring_means_empty_responsibility(self):
        assert scan_module("x = 1\n", "app.routing.empty").responsibility == ""

    def test_offline_scope_outside_request_path(self):
        m = scan_module("def retry_later():\n    pass\n", "app.ingestion.retry_dead_letter").mechanism(KIND_RETRY)
        assert m.scope == "offline:ingestion"

    def test_syntax_error_names_module(self):
        with pytest.raises(InventoryError, match="app.routing.bad"):
            scan_module("def (:\n", "app.routing.bad")


@pytest.mark.unit
class TestScanPackage:
    def test_scans_sorted_and_skips_init_and_pycache(self, mini):
        modules = [c.module for c in scan_package(mini)]
        assert modules == sorted(modules)
        assert "app.routing.retry" in modules
        assert "app.ingestion.retry_dead_letter" in modules
        assert not any(m.endswith("__init__") or "__pycache__" in m or m.endswith("junk") for m in modules)
        assert len(modules) == 6

    def test_facts_from_files(self, mini):
        by_module = {c.module: c for c in scan_package(mini)}
        assert by_module["app.routing.retry"].mechanism(KIND_RETRY).attempts == 3
        assert by_module["app.structured.retry"].mechanism(KIND_RETRY).attempts == 3
        assert by_module["app.reliability.retry_policy"].mechanism(KIND_RETRY).attempts == 3
        assert by_module["app.rag.semantic_cache"].mechanism(KIND_CACHE).ttl_s == 600.0

    def test_missing_package(self, tmp_path):
        with pytest.raises(InventoryError):
            scan_package(tmp_path)

    def test_other_package_name(self, tmp_path):
        make_package(tmp_path, {"svc/a.py": "def retry():\n    pass\n"})
        assert [c.module for c in scan_package(tmp_path, "svc")] == ["svc.a"]

    def test_real_repo_facts(self):
        by_module = {c.module: c for c in scan_package(REPO_ROOT)}
        assert by_module["app.routing.retry"].mechanism(KIND_RETRY).attempts == 3
        assert by_module["app.structured.retry"].mechanism(KIND_RETRY).attempts == 3
        assert by_module["app.cache.response_cache"].mechanism(KIND_CACHE).scope == "response"


@pytest.mark.unit
class TestDeclared:
    def test_minimal_component(self):
        c = component_from_dict({"module": "app.routing.retry"})
        assert c == Component("app.routing.retry", "Routing (курс 5)", "", ())

    def test_full_mechanism(self):
        c = component_from_dict(
            {
                "module": "app.reliability.retry_policy",
                "responsibility": "Ретраи",
                "mechanisms": [
                    {"kind": "retry", "name": "P", "attempts": 3, "budget_id": "provider"},
                    {"kind": "cache", "name": "C", "ttl_s": 60, "scope": "custom"},
                ],
            }
        )
        r, ca = c.mechanism(KIND_RETRY), c.mechanism(KIND_CACHE)
        assert (r.attempts, r.budget_id, r.scope) == (3, "provider", "llm_call")
        assert (ca.ttl_s, ca.scope) == (60, "custom")
        assert c.responsibility == "Ретраи"

    @pytest.mark.parametrize(
        "raw, fragment",
        [
            ({}, "module"),
            ({"module": "app.a", "mechanisms": [{"name": "x"}]}, "kind"),
            ({"module": "app.a", "mechanisms": [{"kind": "retry"}]}, "name"),
            ({"module": "app.a", "mechanisms": [{"kind": "queue", "name": "x"}]}, "queue"),
            ({"module": "app.a", "mechanisms": [{"kind": "retry", "name": "x", "attempts": 0}]}, "attempts"),
            ({"module": "app.a", "mechanisms": [{"kind": "cache", "name": "x", "ttl_s": float("nan")}]}, "ttl_s"),
            (
                {
                    "module": "app.a",
                    "mechanisms": [{"kind": "retry", "name": "x"}, {"kind": "retry", "name": "y"}],
                },
                "app.a",
            ),
        ],
    )
    def test_errors_are_inventory_errors(self, raw, fragment):
        with pytest.raises(InventoryError, match=fragment):
            component_from_dict(raw)

    def test_load_declared_keeps_order_and_rejects_repeats(self):
        loaded = load_declared([{"module": "app.b"}, {"module": "app.a"}])
        assert [c.module for c in loaded] == ["app.b", "app.a"]
        with pytest.raises(InventoryError, match="app.a"):
            load_declared([{"module": "app.a"}, {"module": "app.a"}])

    def test_staging_declaration_is_loadable(self):
        loaded = load_declared(STAGING_DECLARED)
        assert loaded[0].mechanism(KIND_RETRY).attempts == 3


@pytest.mark.unit
class TestMerge:
    def test_declared_fills_unknown_attempts(self, mini):
        scanned = [c for c in scan_package(mini)]
        declared = load_declared(
            [{"module": "app.reliability.retry_policy", "mechanisms": [{"kind": "retry", "name": "P", "attempts": 5}]}]
        )
        merged = {c.module: c for c in merge_inventories(scanned, declared)}
        assert merged["app.reliability.retry_policy"].mechanism(KIND_RETRY).attempts == 5
        assert merged["app.routing.retry"].mechanism(KIND_RETRY).attempts == 3

    def test_merge_by_kind_keeps_other_mechanisms_and_responsibility(self):
        scanned = [comp("app.routing.retry", retry(3, "A"), Mechanism(KIND_TIMEOUT, "T", "request", timeout_s=5.0), resp="из кода")]
        declared = [comp("app.routing.retry", retry(2, "B"))]
        (merged,) = merge_inventories(scanned, declared)
        assert merged.mechanism(KIND_RETRY).name == "B"
        assert merged.mechanism(KIND_TIMEOUT).timeout_s == 5.0
        assert merged.responsibility == "из кода"
        declared2 = [comp("app.routing.retry", resp="из декларации")]
        assert merge_inventories(scanned, declared2)[0].responsibility == "из декларации"

    def test_sorted_union_and_no_input_mutation(self):
        scanned = [comp("app.z"), comp("app.b")]
        declared = [comp("app.a")]
        result = merge_inventories(scanned, declared)
        assert [c.module for c in result] == ["app.a", "app.b", "app.z"]
        assert [c.module for c in scanned] == ["app.z", "app.b"]

    def test_repeats_inside_one_list_rejected(self):
        with pytest.raises(InventoryError, match="app.a"):
            merge_inventories([comp("app.a"), comp("app.a")], [])
        with pytest.raises(InventoryError, match="app.a"):
            merge_inventories([], [comp("app.a"), comp("app.a")])


# ------------------------------------------------------------------ упражнение 2


@pytest.mark.unit
class TestDuplicates:
    def test_three_response_caches(self, mini):
        groups = find_duplicates(scan_package(mini))
        response = [g for g in groups if g.kind == KIND_CACHE]
        assert response == [
            DuplicateGroup(KIND_CACHE, "response", ("app.cache.response_cache", "app.rag.semantic_cache"))
        ]

    def test_retry_in_request_path_is_one_group(self, mini):
        groups = {(g.kind, g.scope): g for g in find_duplicates(scan_package(mini))}
        g = groups[(KIND_RETRY, "llm_call")]
        assert g.modules == (
            "app.reliability.retry_policy",
            "app.routing.retry",
            "app.structured.retry",
        )
        # ретрай ingestion лежит вне пути запроса и в этот дубль не попадает
        assert (KIND_RETRY, "offline:ingestion") not in groups

    def test_same_module_twice_is_not_duplicate(self):
        c = comp("app.a", retry(3), Mechanism(KIND_CACHE, "C", "response"))
        assert find_duplicates([c]) == []

    def test_different_scope_is_not_duplicate(self):
        a = comp("app.a", Mechanism(KIND_CACHE, "C", "response"))
        b = comp("app.b", Mechanism(KIND_CACHE, "C", "prefix"))
        assert find_duplicates([a, b]) == []

    def test_different_kind_same_scope_is_not_duplicate(self):
        a = comp("app.a", Mechanism(KIND_CACHE, "C", "x"))
        b = comp("app.b", Mechanism(KIND_TIMEOUT, "T", "x"))
        assert find_duplicates([a, b]) == []

    def test_sorted_by_kind_and_scope(self):
        comps = [
            comp("app.b", Mechanism(KIND_TIMEOUT, "T", "request"), retry(2, scope="z"), Mechanism(KIND_CACHE, "C", "a")),
            comp("app.a", Mechanism(KIND_TIMEOUT, "T", "request"), retry(2, scope="z"), Mechanism(KIND_CACHE, "C", "a")),
        ]
        keys = [(g.kind, g.scope) for g in find_duplicates(comps)]
        assert keys == sorted(keys) and len(keys) == 3


@pytest.mark.unit
class TestRetryMultiplier:
    def test_product(self):
        assert retry_multiplier([3, 3, 3]) == 27
        assert retry_multiplier([2, 1, 4]) == 8

    def test_empty_is_one(self):
        assert retry_multiplier([]) == 1

    @pytest.mark.parametrize("bad", [[0], [3, -1], [True], [2.0], ["3"]])
    def test_invalid(self, bad):
        with pytest.raises(ValueError):
            retry_multiplier(bad)


@pytest.mark.unit
class TestCascade:
    def components(self):
        return [
            comp("app.routing.retry", retry(3)),
            comp("app.structured.retry", retry(3)),
            comp("app.reliability.retry_policy", retry(3)),
            comp("app.api.routes"),
        ]

    def test_incident_27(self):
        path = ("app.routing.retry", "app.structured.retry", "app.reliability.retry_policy")
        report = cascade_report(self.components(), path)
        assert isinstance(report, CascadeReport)
        assert report.multiplier == 27
        assert report.factors == tuple((m, 3) for m in path)
        assert report.path == path

    def test_module_without_retry_is_skipped(self):
        report = cascade_report(self.components(), ["app.api.routes", "app.routing.retry"])
        assert report.multiplier == 3 and report.factors == (("app.routing.retry", 3),)

    def test_empty_path(self):
        assert cascade_report(self.components(), []).multiplier == 1

    def test_unknown_module(self):
        with pytest.raises(InventoryError, match="app.nowhere"):
            cascade_report(self.components(), ["app.nowhere"])

    def test_unknown_attempts_is_error(self):
        with pytest.raises(InventoryError, match="app.x"):
            cascade_report([comp("app.x", retry(None))], ["app.x"])

    def test_shared_budget_counts_once_as_max(self):
        comps = [
            comp("app.a", retry(3, budget_id="provider")),
            comp("app.b", retry(2, budget_id="provider")),
            comp("app.c", retry(4)),
        ]
        report = cascade_report(comps, ["app.a", "app.c", "app.b"])
        assert report.factors == (("budget:provider", 3), ("app.c", 4))
        assert report.multiplier == 12

    def test_different_budgets_still_multiply(self):
        comps = [comp("app.a", retry(3, budget_id="p")), comp("app.b", retry(3, budget_id="q"))]
        assert cascade_report(comps, ["app.a", "app.b"]).multiplier == 9

    def test_repeated_module_in_path_counts_once(self):
        report = cascade_report(self.components(), ["app.routing.retry", "app.routing.retry"])
        assert report.multiplier == 3


@pytest.mark.unit
class TestCheck:
    PATH = ("app.a", "app.b", "app.c")

    def comps(self, a=3, b=3, c=3):
        return [comp("app.a", retry(a)), comp("app.b", retry(b)), comp("app.c", retry(c))]

    def test_issue_text(self):
        (issue,) = check_retry_multiplication(self.comps(), self.PATH)
        assert issue == "retry cascade: 27x LLM calls per request (limit 4): app.a=3, app.b=3, app.c=3"

    def test_within_limit_is_clean(self):
        assert check_retry_multiplication(self.comps(2, 2, 1), self.PATH) == []
        assert check_retry_multiplication(self.comps(), self.PATH, limit=27) == []
        assert len(check_retry_multiplication(self.comps(), self.PATH, limit=26)) == 1

    def test_shared_budget_fixes_cascade(self):
        comps = [comp(m, retry(3, budget_id="provider")) for m in self.PATH]
        assert check_retry_multiplication(comps, self.PATH) == []
        report = cascade_report(comps, self.PATH)
        assert report.multiplier == 3
        assert check_retry_multiplication(comps, self.PATH, limit=3) == []

    def test_invalid_limit(self):
        with pytest.raises(ValueError):
            check_retry_multiplication(self.comps(), self.PATH, limit=0)

    def test_staging_declaration_on_mini_package(self, mini):
        comps = merge_inventories(scan_package(mini), load_declared(STAGING_DECLARED))
        (issue,) = check_retry_multiplication(comps, STAGING_REQUEST_PATH)
        assert "27x" in issue


@pytest.mark.unit
class TestValidateArch:
    def test_check_inventory_finds_cascade(self, mini):
        import validate_arch

        issues = validate_arch.check_inventory(mini, STAGING_REQUEST_PATH, STAGING_DECLARED)
        assert len(issues) == 1 and "27x" in issues[0]

    def test_check_inventory_clean_with_budget(self, mini):
        import validate_arch

        declared = [
            {"module": m, "mechanisms": [{"kind": "retry", "name": "P", "attempts": 3, "budget_id": "provider"}]}
            for m in STAGING_REQUEST_PATH
        ]
        assert validate_arch.check_inventory(mini, STAGING_REQUEST_PATH, declared) == []

    def test_check_inventory_without_declaration_needs_known_attempts(self, mini):
        import validate_arch

        # в mini-пакете у всех трёх модулей попытки видны из кода
        issues = validate_arch.check_inventory(mini, STAGING_REQUEST_PATH, (), limit=27)
        assert issues == []

    def test_real_repo_staging_has_27(self):
        import validate_arch

        issues = validate_arch.check_inventory(REPO_ROOT, STAGING_REQUEST_PATH, STAGING_DECLARED)
        assert len(issues) == 1 and "27x" in issues[0]
