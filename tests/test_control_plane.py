import json
import logging
import math
from dataclasses import replace
from datetime import date

import pytest

from app.routing.budget import BLOCK, NORMAL
from app.routing.control_plane import (
    ACTION_APPLIED,
    ACTION_FLAG_OVERRIDE,
    ACTION_LOAD_FAILED,
    ACTION_REJECTED,
    ACTION_ROLLED_BACK,
    DEFAULT_TTL_S,
    FLAG_DYNAMIC,
    FLAG_HEALTH,
    FLAG_LATENCY,
    FLAG_PRICES,
    STATUS_APPLIED,
    STATUS_BLOCKED,
    STATUS_REJECTED,
    STATUS_UNAVAILABLE,
    STATUS_UNCHANGED,
    UNKNOWN_KIND_TTL_S,
    ConfigBundle,
    ConfigError,
    ConfigStore,
    DryRunLimits,
    DryRunOutcome,
    DwellGate,
    DynamicConfig,
    DynamicRouter,
    StateBoard,
    ValidationIssue,
    bundle_from_dict,
    check_dry_run,
    dry_run,
    file_loader,
    has_errors,
    poll_delay_s,
    price_factors,
    reprice_profiles,
    validate_bundle,
)
from app.routing.objectives import ModelProfile
from app.routing.router import RouteDecision, RouteRequest, Router


# ----------------------------------------------------------------------------------------------------------------------
# Вспомогательное
# ----------------------------------------------------------------------------------------------------------------------

class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def models_section(mid=(540, 1080), strong=(2700, 5400), fx=108.0, as_of="2027-06-01"):
    return {
        "prices_as_of": as_of,
        "prices_fx_rub_per_usd": fx,
        "models": {
            "small-local": {"price": {"input_per_mtok": 135, "output_per_mtok": 270}},
            "mid-domestic": {"price": {"input_per_mtok": mid[0], "output_per_mtok": mid[1]}},
            "strong-default": {
                "currency_exposure": "USD",
                "price": {"input_per_mtok": strong[0], "output_per_mtok": strong[1]},
            },
        },
    }


def make_sections(**overrides):
    sections = {
        "models": models_section(),
        "policies": {"tiers": {"standard": {"weights": {"quality": 0.5, "cost": 0.3, "latency": 0.2}}}},
        "fallbacks": {
            "chains": {
                "strong-default": ["mid-domestic"],
                "mid-domestic": ["strong-default", "small-local"],
                "small-local": ["mid-domestic"],
            }
        },
        "experiments": {
            "experiments": {
                "cell": {"share": 0.05, "control_model": "mid-domestic", "treatment_model": "small-local"}
            }
        },
        "flags": {FLAG_DYNAMIC: True, FLAG_LATENCY: True, FLAG_HEALTH: True, FLAG_PRICES: True},
    }
    sections.update(overrides)
    return sections


def make_raw(version=1, author="ilya", approved_by="maria", sections=None, **extra):
    raw = {
        "version": version,
        "author": author,
        "approved_by": approved_by,
        "created_at": 1_700_000_000.0,
        "note": "test",
        "sections": sections if sections is not None else make_sections(),
    }
    raw.update(extra)
    return raw


def make_bundle(version=1, **kwargs) -> ConfigBundle:
    return bundle_from_dict(make_raw(version=version, **kwargs))


def codes(issues):
    return [i.code for i in issues]


class Source:
    """Поддельная плоскость управления: что вернуть, или какую ошибку бросить."""

    def __init__(self, value=None):
        self.value = value
        self.error = None
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.value


class StubRouter(Router):
    def __init__(self, reason="level:classifier"):
        self.default_model = "strong-default"
        self.reason = reason

    def route(self, request):
        return RouteDecision(
            model="mid-domestic", request_class="medium", fallback_model="strong-default", reason=self.reason
        )


REQUEST = RouteRequest(text="Как оформить возврат?", request_id="r1")


def make_store(clock, source=None, **kwargs):
    source = source if source is not None else Source(make_raw())
    return ConfigStore(source, clock=clock, **kwargs), source


# ----------------------------------------------------------------------------------------------------------------------
# ConfigBundle
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestConfigBundle:
    def test_bundle_copies_and_freezes_sections(self):
        sections = make_sections()
        bundle = ConfigBundle(version=1, sections=sections, author="ilya", approved_by="maria")
        sections["models"]["models"]["mid-domestic"]["price"]["input_per_mtok"] = 1
        assert bundle.section("models")["models"]["mid-domestic"]["price"]["input_per_mtok"] == 540
        with pytest.raises(TypeError):
            bundle.sections["x"] = 1
        with pytest.raises(Exception):
            bundle.version = 5

    def test_digest_ignores_key_order_and_sees_changes(self):
        a = ConfigBundle(1, {"flags": {"a": True, "b": False}}, "ilya")
        b = ConfigBundle(1, {"flags": {"b": False, "a": True}}, "ilya")
        c = ConfigBundle(1, {"flags": {"a": False, "b": False}}, "ilya")
        assert a.digest == b.digest
        assert a.digest != c.digest
        assert len(a.digest) == 12

    @pytest.mark.parametrize("version", [-1, "1", 1.5, True, None])
    def test_bad_version(self, version):
        with pytest.raises(ConfigError):
            ConfigBundle(version, {}, "ilya")

    def test_author_required_and_config_error_is_value_error(self):
        with pytest.raises(ConfigError):
            ConfigBundle(1, {}, "  ")
        assert issubclass(ConfigError, ValueError)

    def test_flag_reads_only_booleans(self):
        bundle = ConfigBundle(1, {"flags": {"on": True, "off": False, "junk": "yes"}}, "ilya")
        assert bundle.flag("on") is True
        assert bundle.flag("off", default=True) is False
        assert bundle.flag("junk") is False
        assert bundle.flag("missing") is False
        assert bundle.flag("missing", default=True) is True
        assert ConfigBundle(1, {}, "ilya").flag("on") is False

    def test_bundle_from_dict(self):
        bundle = bundle_from_dict(make_raw(version=7))
        assert (bundle.version, bundle.author, bundle.approved_by) == (7, "ilya", "maria")
        assert bundle.created_at == 1_700_000_000.0
        assert bundle.note == "test"

    @pytest.mark.parametrize("missing", ["version", "author", "sections"])
    def test_bundle_from_dict_requires_keys(self, missing):
        raw = make_raw()
        del raw[missing]
        with pytest.raises(ConfigError):
            bundle_from_dict(raw)

    def test_bundle_from_dict_rejects_non_mapping(self):
        for raw in ([], "text", 5):
            with pytest.raises(ConfigError):
                bundle_from_dict(raw)


# ----------------------------------------------------------------------------------------------------------------------
# Проверка комплекта
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestValidateBundle:
    def test_valid_bundle_has_no_issues(self):
        assert validate_bundle(make_bundle()) == []

    def test_missing_required_sections(self):
        sections = make_sections()
        del sections["policies"]
        sections["fallbacks"] = {}
        issues = validate_bundle(make_bundle(sections=sections))
        assert [(i.code, i.path) for i in issues if i.code == "missing_section"] == [
            ("missing_section", "policies"),
            ("missing_section", "fallbacks"),
        ]
        assert all(i.severity == "error" for i in issues if i.code == "missing_section")

    def test_author_must_differ_from_approver(self):
        assert "self_approval" in codes(validate_bundle(make_bundle(author="maria", approved_by="maria")))

    def test_approval_required(self):
        assert "not_approved" in codes(validate_bundle(make_bundle(approved_by="")))

    def test_version_must_increase(self):
        previous = make_bundle(version=5)
        assert "version_not_increasing" in codes(validate_bundle(make_bundle(version=5), previous=previous))
        assert "version_not_increasing" in codes(validate_bundle(make_bundle(version=4), previous=previous))
        assert "version_not_increasing" not in codes(validate_bundle(make_bundle(version=6), previous=previous))
        assert "version_not_increasing" not in codes(validate_bundle(make_bundle(version=1)))

    @pytest.mark.parametrize("price", [{"input_per_mtok": -1, "output_per_mtok": 10}, {"input_per_mtok": True, "output_per_mtok": 10},
                                       {"input_per_mtok": 10}, "дорого", None])
    def test_bad_price(self, price):
        models = models_section()
        models["models"]["mid-domestic"]["price"] = price
        issues = validate_bundle(make_bundle(sections=make_sections(models=models)))
        assert [(i.code, i.path) for i in issues] == [("bad_price", "models.mid-domestic.price")]

    def test_prices_date(self):
        bad = validate_bundle(make_bundle(sections=make_sections(models=models_section(as_of="вчера"))))
        assert [i.code for i in bad] == ["prices_date_invalid"] and bad[0].severity == "error"
        old = models_section(as_of="2026-11-01")
        issues = validate_bundle(make_bundle(sections=make_sections(models=old)), today=date(2027, 6, 1))
        assert [(i.code, i.severity) for i in issues] == [("prices_stale", "warning")]
        fresh = validate_bundle(make_bundle(), today=date(2027, 6, 20))
        assert fresh == []
        assert validate_bundle(make_bundle(sections=make_sections(models=old))) == []   # today не задан — возраст не считаем

    def test_price_jump_is_a_warning_against_typos(self):
        previous = make_bundle(version=1)
        typo = make_bundle(version=2, sections=make_sections(models=models_section(mid=(54, 108))))
        halved = make_bundle(version=2, sections=make_sections(models=models_section(mid=(270, 540))))
        issues = validate_bundle(typo, previous=previous)
        assert [(i.code, i.path, i.severity) for i in issues] == [("price_jump", "models.mid-domestic.price", "warning")]
        assert validate_bundle(halved, previous=previous) == []   # вдвое — штатное снижение цены
        assert not has_errors(issues)

    def test_fx_required_for_usd_models(self):
        models = models_section()
        del models["prices_fx_rub_per_usd"]
        issues = validate_bundle(make_bundle(sections=make_sections(models=models)))
        assert [(i.code, i.severity) for i in issues] == [("fx_missing", "warning")]

    def test_fallback_chains_use_registered_models(self):
        fb = {"chains": {"strong-default": ["mid-domestic", "small-local", "ghost-model"], "code-local": ["mid-domestic"]}}
        issues = validate_bundle(make_bundle(sections=make_sections(fallbacks=fb)))
        got = [(i.code, i.path, i.severity) for i in issues]
        assert ("unknown_model", "fallbacks.chains.strong-default", "error") in got
        assert ("not_in_registry", "fallbacks.chains.code-local", "warning") in got
        assert ("chain_too_long", "fallbacks.chains.strong-default", "error") in got

    def test_unknown_primary_model_is_an_error(self):
        fb = {"chains": {"ghost-model": ["mid-domestic"]}}
        issues = validate_bundle(make_bundle(sections=make_sections(fallbacks=fb)))
        assert [(i.code, i.severity) for i in issues] == [("unknown_model", "error")]

    def test_experiments(self):
        exps = {"experiments": {"a": {"share": 1.5, "control_model": "mid-domestic", "treatment_model": "ghost"}}}
        issues = validate_bundle(make_bundle(sections=make_sections(experiments=exps)))
        assert [(i.code, i.path) for i in issues] == [
            ("bad_share", "experiments.a.share"),
            ("unknown_model", "experiments.a.treatment_model"),
        ]

    def test_flags_and_weights(self):
        sections = make_sections(
            flags={FLAG_DYNAMIC: "yes"},
            policies={"tiers": {"standard": {"weights": {"quality": 0, "cost": 0}}, "batch": {"weights": {"quality": -1}}}},
        )
        issues = validate_bundle(make_bundle(sections=sections))
        assert [(i.code, i.path) for i in issues] == [
            ("bad_weights", "policies.tiers.batch.weights"),
            ("bad_weights", "policies.tiers.standard.weights"),
            ("bad_flag", f"flags.{FLAG_DYNAMIC}"),
        ]

    def test_extra_checks_run_and_cannot_crash_validation(self):
        def consistency(bundle):
            return [ValidationIssue("matrix_mismatch", "capabilities", "error", "code-local")]

        def broken(bundle):
            raise RuntimeError("boom")

        issues = validate_bundle(make_bundle(), extra_checks=[consistency, broken])
        assert codes(issues) == ["matrix_mismatch", "check_failed"]
        assert issues[1].path == "broken" and "boom" in issues[1].detail

    def test_has_errors_ignores_warnings(self):
        assert not has_errors([ValidationIssue("x", "p", "warning")])
        assert has_errors([ValidationIssue("x", "p", "warning"), ValidationIssue("y", "p", "error")])
        assert not has_errors([])


# ----------------------------------------------------------------------------------------------------------------------
# Пробный прогон на записанной выборке
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestDryRun:
    @staticmethod
    def old(rec):
        return DryRunOutcome("mid-domestic" if rec % 10 else "strong-default", 0.72 if rec % 10 else 3.62)

    def test_report_counts_flips_and_cost(self):
        def new(rec):
            if rec % 10 == 0:
                return DryRunOutcome("strong-default", 3.62)
            if rec % 5 == 0:
                return DryRunOutcome("small-local", 0.18)
            return DryRunOutcome("mid-domestic", 0.36)

        report = dry_run(range(1, 101), self.old, new)
        assert report.total == 100
        assert report.changed == 10
        assert report.changed_share == pytest.approx(0.10)
        assert report.flips == {("mid-domestic", "small-local"): 10}
        assert report.failures == 0
        assert report.mean_cost_old == pytest.approx((90 * 0.72 + 10 * 3.62) / 100)
        assert report.cost_change < 0

    def test_failures_are_counted_not_raised(self):
        def new(rec):
            if rec == 3:
                raise RuntimeError("no model")
            return self.old(rec)

        report = dry_run(range(1, 11), self.old, new)
        assert report.failures == 1
        assert report.total == 9

    def test_empty_sample(self):
        report = dry_run([], self.old, self.old)
        assert (report.total, report.changed_share, report.cost_change) == (0, 0.0, 0.0)

    def test_limits(self):
        def pricey(rec):
            return DryRunOutcome("strong-default", 3.62)

        report = dry_run(range(200), self.old, pricey)
        got = codes(check_dry_run(report))
        assert got == ["too_many_changes", "cost_increase"]
        assert all(i.severity == "error" for i in check_dry_run(report))

    def test_small_sample_and_failures_block(self):
        report = dry_run(range(1, 11), self.old, lambda rec: 1 / 0)
        assert codes(check_dry_run(report, DryRunLimits(min_records=5))) == ["sample_too_small", "dry_run_failures"]

    def test_clean_report_passes(self):
        report = dry_run(range(1, 201), self.old, self.old)
        assert check_dry_run(report) == []
        assert check_dry_run(report, DryRunLimits(min_records=500)) != []


# ----------------------------------------------------------------------------------------------------------------------
# Хранилище конфигурации: горячая перезагрузка, последняя исправная, откат, журнал
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestConfigStore:
    def test_first_refresh_applies_and_audits(self):
        clock = Clock()
        store, _ = make_store(clock)
        assert store.bundle is None
        with pytest.raises(ConfigError):
            store.current
        result = store.refresh()
        assert (result.status, result.version) == (STATUS_APPLIED, 1)
        assert store.current.version == 1
        entry = store.audit[-1]
        assert (entry.action, entry.version, entry.by, entry.at) == (ACTION_APPLIED, 1, "maria", 1000.0)
        assert entry.digest == store.current.digest

    def test_same_bundle_is_unchanged_and_not_audited_again(self):
        store, _ = make_store(Clock())
        store.refresh()
        assert store.refresh().status == STATUS_UNCHANGED
        assert len(store.audit) == 1

    def test_atomic_swap_readers_keep_their_snapshot(self):
        store, source = make_store(Clock())
        store.refresh()
        in_flight = store.current
        source.value = make_raw(version=2, sections=make_sections(models=models_section(mid=(270, 540))))
        assert store.refresh().status == STATUS_APPLIED
        assert in_flight.version == 1
        assert in_flight.section("models")["models"]["mid-domestic"]["price"]["input_per_mtok"] == 540
        assert store.current.version == 2
        assert store.current.section("models")["models"]["mid-domestic"]["price"]["input_per_mtok"] == 270

    def test_invalid_bundle_never_becomes_current(self):
        store, source = make_store(Clock())
        store.refresh()
        good = store.current
        source.value = make_raw(version=2, author="maria", approved_by="maria")
        result = store.refresh()
        assert result.status == STATUS_REJECTED
        assert "self_approval" in codes(result.issues)
        assert store.current is good
        assert store.audit[-1].action == ACTION_REJECTED
        assert "self_approval" in store.audit[-1].detail

    def test_rejected_bundle_is_audited_once(self):
        store, source = make_store(Clock())
        store.refresh()
        source.value = make_raw(version=2, approved_by="")
        for _ in range(5):
            assert store.refresh().status == STATUS_REJECTED
        assert [e.action for e in store.audit].count(ACTION_REJECTED) == 1

    def test_garbage_from_control_plane_is_rejected(self):
        store, source = make_store(Clock())
        store.refresh()
        for garbage in ([1, 2], "oops", {"version": 3}):
            source.value = garbage
            result = store.refresh()
            assert result.status == STATUS_REJECTED and codes(result.issues) == ["bad_format"]
        assert store.current.version == 1

    def test_old_version_is_rejected(self):
        store, source = make_store(Clock())
        source.value = make_raw(version=5)
        store.refresh()
        source.value = make_raw(version=4, sections=make_sections(models=models_section(mid=(270, 540))))
        result = store.refresh()
        assert result.status == STATUS_REJECTED and "version_not_increasing" in codes(result.issues)
        assert store.current.version == 5

    def test_control_plane_down_keeps_last_good(self):
        clock = Clock()
        store, source = make_store(clock)
        store.refresh()
        source.error = ConnectionError("control plane is down")
        clock.advance(120)
        result = store.refresh()
        assert (result.status, result.version) == (STATUS_UNAVAILABLE, 1)
        assert store.current.version == 1
        assert store.audit[-1].action == ACTION_LOAD_FAILED and "ConnectionError" in store.audit[-1].detail
        status = store.status()
        assert status["age_s"] == pytest.approx(120.0) and status["stale"] is False
        assert "ConnectionError" in status["last_error"]

    def test_stale_after_ttl_and_recovery(self):
        clock = Clock()
        store, source = make_store(clock, stale_after_s=3600)
        store.refresh()
        source.error = OSError("down")
        clock.advance(3601)
        store.refresh()
        assert store.is_stale and store.status()["stale"] is True
        assert store.current.version == 1            # устарела, но работает: отказ управления не останавливает данные
        source.error = None
        assert store.refresh().status == STATUS_UNCHANGED
        assert not store.is_stale and store.status()["last_error"] == ""

    def test_none_from_loader_means_no_changes(self):
        clock = Clock()
        store, source = make_store(clock)
        store.refresh()
        source.value = None
        clock.advance(50)
        assert store.refresh().status == STATUS_UNCHANGED
        assert store.age_s == pytest.approx(0.0)

    def test_initial_bundle_serves_when_control_plane_is_down_at_start(self):
        clock = Clock()
        builtin = make_bundle(version=0, author="build")
        source = Source()
        source.error = OSError("down")
        store = ConfigStore(source, clock=clock, initial=builtin)
        assert store.refresh().status == STATUS_UNAVAILABLE
        assert store.current is builtin
        assert ConfigStore(source, clock=clock).age_s == math.inf

    def test_initial_bundle_is_replaced_by_first_valid_one(self):
        builtin = make_bundle(version=0, author="build", approved_by="")
        store, _ = make_store(Clock(), initial=builtin)
        assert store.refresh().status == STATUS_APPLIED
        assert store.current.version == 1

    def test_rollback_restores_previous_and_blocks_the_bad_bundle(self):
        store, source = make_store(Clock())
        store.refresh()
        bad = make_raw(version=2, sections=make_sections(models=models_section(mid=(270, 540))))
        source.value = bad
        store.refresh()
        restored = store.rollback(by="ilya", reason="жалобы")
        assert restored.version == 1 and store.current.version == 1
        assert store.audit[-1].action == ACTION_ROLLED_BACK and store.audit[-1].by == "ilya"
        assert "жалобы" in store.audit[-1].detail
        # источник всё ещё отдаёт плохую версию — повторно её не применяем
        assert store.refresh().status == STATUS_BLOCKED
        assert store.current.version == 1
        # исправленная версия с новым номером применяется
        source.value = make_raw(version=3, sections=make_sections(models=models_section(mid=(300, 600))))
        assert store.refresh().status == STATUS_APPLIED and store.current.version == 3

    def test_rollback_requires_author_and_history(self):
        store, source = make_store(Clock())
        store.refresh()
        with pytest.raises(ConfigError):
            store.rollback(by="ilya")          # откатываться некуда
        source.value = make_raw(version=2, sections=make_sections(models=models_section(mid=(270, 540))))
        store.refresh()
        with pytest.raises(ValueError):
            store.rollback(by="")
        assert store.current.version == 2

    def test_history_is_bounded(self):
        store, source = make_store(Clock(), history_size=2)
        for v in range(1, 6):
            source.value = make_raw(version=v, sections=make_sections(models=models_section(mid=(500 + v, 1000 + v))))
            store.refresh()
        assert store.rollback("ilya").version == 4
        assert store.rollback("ilya").version == 3
        with pytest.raises(ConfigError):
            store.rollback("ilya")

    def test_custom_validator_is_used(self):
        def forbid_version_2(bundle, previous):
            return [ValidationIssue("nope", "version", "error")] if bundle.version == 2 else []

        store, source = make_store(Clock(), validate=forbid_version_2)
        store.refresh()
        source.value = make_raw(version=2)
        assert store.refresh().status == STATUS_REJECTED
        source.value = make_raw(version=3, author="maria", approved_by="maria")
        assert store.refresh().status == STATUS_APPLIED     # встроенные правила заменены

    def test_warnings_do_not_block_but_are_reported(self):
        store, source = make_store(Clock())
        store.refresh()
        source.value = make_raw(version=2, sections=make_sections(models=models_section(mid=(54, 108))))
        result = store.refresh()
        assert result.status == STATUS_APPLIED and codes(result.issues) == ["price_jump"]
        assert "price_jump" in store.audit[-1].detail

    def test_audit_goes_to_log_as_json(self, caplog):
        store, _ = make_store(Clock())
        with caplog.at_level(logging.INFO):
            store.refresh()
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("config_change ")]
        assert len(lines) == 1
        payload = json.loads(lines[0][len("config_change "):])
        assert payload["action"] == ACTION_APPLIED and payload["version"] == 1 and payload["by"] == "maria"
        assert set(payload) == {"at", "action", "version", "digest", "by", "detail"}

    def test_flags_follow_bundle_and_overrides(self):
        clock = Clock()
        store, _ = make_store(clock)
        assert store.flag(FLAG_LATENCY) is False and store.flag(FLAG_LATENCY, default=True) is True
        store.refresh()
        assert store.flag(FLAG_LATENCY) is True
        store.override_flag(FLAG_LATENCY, False, by="duty-engineer", ttl_s=600)
        assert store.flag(FLAG_LATENCY) is False
        assert store.audit[-1].action == ACTION_FLAG_OVERRIDE and store.audit[-1].by == "duty-engineer"
        assert store.status()["overrides"] == [FLAG_LATENCY]
        clock.advance(601)
        assert store.flag(FLAG_LATENCY) is True            # ручное выключение само истекло
        assert store.status()["overrides"] == []

    def test_override_validation_and_clear(self):
        clock = Clock()
        store, _ = make_store(clock)
        store.refresh()
        for kwargs in ({"by": ""}, {"by": "x", "ttl_s": 0}, {"by": "x", "value": "no"}):
            args = {"name": FLAG_DYNAMIC, "value": False, "by": "x"}
            args.update(kwargs)
            with pytest.raises(ValueError):
                store.override_flag(**args)
        store.override_flag(FLAG_DYNAMIC, False, by="x")           # срок по умолчанию — 2 часа, как в уроке 6.3
        clock.advance(7199)
        assert store.flag(FLAG_DYNAMIC) is False
        assert store.clear_flag_override(FLAG_DYNAMIC, by="x") is True
        assert store.flag(FLAG_DYNAMIC) is True
        assert store.clear_flag_override(FLAG_DYNAMIC, by="x") is False

    def test_status_snapshot(self):
        store, _ = make_store(Clock())
        assert store.status()["version"] is None and store.status()["age_s"] is None
        store.refresh()
        status = store.status()
        assert set(status) == {"version", "digest", "age_s", "stale", "last_error", "rollbacks", "overrides"}
        assert status["version"] == 1 and status["digest"] == store.current.digest and status["rollbacks"] == 0

    def test_constructor_validation(self):
        with pytest.raises(ValueError):
            ConfigStore(Source(), history_size=0)
        with pytest.raises(ValueError):
            ConfigStore(Source(), stale_after_s=0)


@pytest.mark.unit
class TestLoaders:
    def test_poll_delay_has_jitter(self):
        assert poll_delay_s(30, 10, rng=lambda: 0.0) == 30.0
        assert poll_delay_s(30, 10, rng=lambda: 0.5) == 35.0
        assert poll_delay_s(15, 0) == 15.0
        for kwargs in ({"interval_s": 0}, {"interval_s": 10, "jitter_s": -1}):
            with pytest.raises(ValueError):
                poll_delay_s(**kwargs)

    def test_file_loader_reads_json_and_yaml(self, tmp_path):
        raw = make_raw(version=3)
        json_path = tmp_path / "bundle.json"
        json_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        assert file_loader(json_path)()["version"] == 3

        import yaml

        yaml_path = tmp_path / "bundle.yaml"
        yaml_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
        assert file_loader(str(yaml_path))()["sections"]["flags"][FLAG_DYNAMIC] is True

    def test_store_with_file_loader_hot_reloads(self, tmp_path):
        path = tmp_path / "bundle.json"
        path.write_text(json.dumps(make_raw(version=1)), encoding="utf-8")
        store = ConfigStore(file_loader(path), clock=Clock())
        assert store.refresh().status == STATUS_APPLIED
        path.write_text(json.dumps(make_raw(version=2, sections=make_sections(models=models_section(mid=(270, 540))))), encoding="utf-8")
        assert store.refresh().status == STATUS_APPLIED and store.current.version == 2
        path.write_text("{ не json", encoding="utf-8")
        assert store.refresh().status == STATUS_UNAVAILABLE and store.current.version == 2
        path.unlink()
        assert store.refresh().status == STATUS_UNAVAILABLE and store.current.version == 2


# ----------------------------------------------------------------------------------------------------------------------
# Доска состояния
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
class TestStateBoard:
    def test_put_get_and_ttl(self):
        clock = Clock()
        board = StateBoard(clock=clock)
        assert board.put("latency_s", "strong-default", 5.5) is True
        assert board.get("latency_s", "strong-default") == 5.5
        clock.advance(DEFAULT_TTL_S["latency_s"])
        assert board.get("latency_s", "strong-default") == 5.5     # ровно TTL — ещё свежо
        clock.advance(0.1)
        assert board.get("latency_s", "strong-default") is None
        assert board.age("latency_s", "strong-default") == pytest.approx(30.1)

    def test_unknown_things(self):
        board = StateBoard(clock=Clock())
        assert board.get("health", "ghost") is None and board.age("health", "ghost") is None
        assert board.ttl_of("something_new") == UNKNOWN_KIND_TTL_S
        assert StateBoard({"x": 5.0}).ttl_of("x") == 5.0

    def test_older_sample_does_not_overwrite_newer(self):
        clock = Clock(100.0)
        board = StateBoard(clock=clock)
        assert board.put("latency_s", "m", 2.0, at=100.0)
        assert board.put("latency_s", "m", 9.0, at=90.0) is False
        assert board.get("latency_s", "m") == 2.0
        assert board.put("latency_s", "m", 3.0, at=100.0) is True

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "5", None])
    def test_bad_values(self, value):
        with pytest.raises(ValueError):
            StateBoard(clock=Clock()).put("latency_s", "m", value)

    def test_bad_names_and_ttl(self):
        board = StateBoard(clock=Clock())
        for kind, subject in (("", "m"), ("latency_s", "")):
            with pytest.raises(ValueError):
                board.put(kind, subject, 1.0)
        with pytest.raises(ValueError):
            StateBoard({"latency_s": 0})

    def test_fresh_and_drop_stale(self):
        clock = Clock()
        board = StateBoard(clock=clock)
        board.put("health", "small-local", 1.0)
        clock.advance(20)
        board.put("health", "mid-domestic", 0.0)
        assert board.fresh("health") == {"mid-domestic": 0.0, "small-local": 1.0}
        clock.advance(15)
        assert board.fresh("health") == {"mid-domestic": 0.0}
        assert board.fresh("nothing") == {}
        assert board.drop_stale() == 1
        assert board.drop_stale() == 0

    def test_snapshot_marks_stale_values(self):
        clock = Clock()
        board = StateBoard(clock=clock)
        board.put("latency_s", "strong-default", 5.5)
        board.put("health", "strong-default", 1.0)
        clock.advance(31)
        board.put("health", "strong-default", 1.0)
        snap = board.snapshot()
        assert list(snap) == ["health", "latency_s"]
        assert snap["latency_s"]["strong-default"] == {"value": 5.5, "age_s": 31.0, "stale": True}
        assert snap["health"]["strong-default"]["stale"] is False


# ----------------------------------------------------------------------------------------------------------------------
# Выдержки против колебаний
# ----------------------------------------------------------------------------------------------------------------------

def make_gate(clock, **kwargs):
    params = dict(enter_hold_s=30.0, exit_hold_s=300.0, min_dwell_s=300.0, jitter_s=0.0, clock=clock, rng=lambda: 0.0)
    params.update(kwargs)
    return DwellGate(**params)


@pytest.mark.unit
class TestDwellGate:
    def test_enter_needs_the_hold(self):
        clock = Clock()
        gate = make_gate(clock)
        assert gate.update(True) is False
        clock.advance(29)
        assert gate.update(True) is False
        clock.advance(1)
        assert gate.update(True) is True
        assert gate.flips == 1

    def test_short_blip_resets_the_timer(self):
        clock = Clock()
        gate = make_gate(clock)
        gate.update(True)
        clock.advance(20)
        gate.update(None)                 # мёртвая зона сбрасывает отсчёт
        clock.advance(20)
        assert gate.update(True) is False
        clock.advance(30)
        assert gate.update(True) is True

    def test_opposite_wish_resets_the_timer(self):
        clock = Clock()
        gate = make_gate(clock)
        gate.update(True)
        clock.advance(25)
        gate.update(False)                # хочет «выключено», а оно уже выключено — отсчёт входа сброшен
        clock.advance(10)
        assert gate.update(True) is False

    def test_exit_needs_longer_hold(self):
        clock = Clock()
        gate = make_gate(clock)
        gate.update(True)
        clock.advance(30)
        gate.update(True)
        assert gate.on
        gate.update(False)
        clock.advance(299)
        assert gate.update(False) is True
        clock.advance(1)
        assert gate.update(False) is False
        assert gate.flips == 2

    def test_min_dwell_blocks_quick_return(self):
        clock = Clock()
        gate = make_gate(clock, exit_hold_s=10.0, min_dwell_s=300.0)
        gate.update(True)
        clock.advance(30)
        gate.update(True)
        assert gate.on and gate.since_s == 0.0
        gate.update(False)
        clock.advance(60)
        assert gate.update(False) is True          # выдержка выхода прошла, но минимальное время удержания — нет
        clock.advance(240)
        assert gate.update(False) is False

    def test_jitter_is_drawn_once_per_attempt(self):
        clock = Clock()
        gate = make_gate(clock, jitter_s=20.0, rng=lambda: 0.5)
        gate.update(True)
        clock.advance(39)
        assert gate.update(True) is False
        clock.advance(1)
        assert gate.update(True) is True           # 30 + 0,5·20 = 40 с

    def test_different_copies_flip_at_different_moments(self):
        clock = Clock()
        early = make_gate(clock, jitter_s=20.0, rng=lambda: 0.0)
        late = make_gate(clock, jitter_s=20.0, rng=lambda: 1.0)
        for gate in (early, late):
            gate.update(True)
        clock.advance(30)
        assert early.update(True) is True and late.update(True) is False
        clock.advance(20)
        assert late.update(True) is True

    def test_no_change_when_wish_equals_state(self):
        gate = make_gate(Clock())
        for _ in range(5):
            assert gate.update(False) is False
        assert gate.flips == 0 and gate.since_s is None

    def test_validation(self):
        for kwargs in ({"enter_hold_s": -1}, {"exit_hold_s": -1}, {"min_dwell_s": -1}, {"jitter_s": -1}):
            with pytest.raises(ValueError):
                DwellGate(**kwargs)

    def test_dwell_cuts_flips_on_flapping_input(self):
        """Входной сигнал «качается» каждые 2 минуты: без выдержек 30 переключений за час, с выдержками — не больше 2."""
        clock = Clock()
        gate = make_gate(clock)
        naive_state, naive_flips = False, 0
        for step in range(360):                                  # час с шагом 10 с
            high = (step // 12) % 2 == 0                         # 120 с «медленно», 120 с «быстро»
            if high != naive_state:
                naive_state, naive_flips = high, naive_flips + 1
            gate.update(True if high else False)
            clock.advance(10)
        assert naive_flips == 30
        assert gate.flips <= 2


# ----------------------------------------------------------------------------------------------------------------------
# Цены
# ----------------------------------------------------------------------------------------------------------------------

def profiles_fixture():
    return {
        "simple": {
            "small-local": ModelProfile("small-local", 0.92, 0.10, 1.16),
            "mid-domestic": ModelProfile("mid-domestic", 0.96, 0.40, 1.85),
            "strong-default": ModelProfile("strong-default", 0.97, 2.00, 2.98),
        },
        "medium": {
            "mid-domestic": ModelProfile("mid-domestic", 0.86, 0.72, 2.89),
            "strong-default": ModelProfile("strong-default", 0.95, 3.62, 4.33),
        },
    }


@pytest.mark.unit
class TestPriceFactors:
    def test_halved_price_gives_factor_half(self):
        new = models_section(mid=(270, 540))
        factors = price_factors(new, models_section())
        assert factors["mid-domestic"] == pytest.approx(0.5)
        assert factors["small-local"] == pytest.approx(1.0)
        assert factors["strong-default"] == pytest.approx(1.0)

    def test_exchange_rate_touches_only_usd_models(self):
        factors = price_factors(models_section(), models_section(), fx_now=116.0)
        assert factors["strong-default"] == pytest.approx(116 / 108)
        assert factors["mid-domestic"] == pytest.approx(1.0)
        assert price_factors(models_section(), models_section(), fx_now=None)["strong-default"] == pytest.approx(1.0)

    def test_price_cut_and_rate_combine(self):
        new = models_section(strong=(2430, 4860))             # −10%
        assert price_factors(new, models_section(), fx_now=108.0)["strong-default"] == pytest.approx(0.9)
        assert price_factors(new, models_section(), fx_now=118.8)["strong-default"] == pytest.approx(0.99)

    def test_absurd_factors_are_ignored(self):
        typo = models_section(mid=(54, 108))
        factors = price_factors(typo, models_section())
        assert "mid-domestic" not in factors and "small-local" in factors
        assert "strong-default" not in price_factors(models_section(), models_section(), fx_now=1000.0)

    def test_broken_input_gives_empty_result(self):
        assert price_factors({}, models_section()) == {}
        assert price_factors(models_section(), {}) == {}
        broken = models_section()
        broken["models"]["mid-domestic"]["price"] = "дорого"
        assert "mid-domestic" not in price_factors(broken, models_section())
        assert "mid-domestic" not in price_factors(models_section(), broken)

    def test_models_missing_from_baseline_are_skipped(self):
        baseline = models_section()
        del baseline["models"]["small-local"]
        assert "small-local" not in price_factors(models_section(), baseline)

    def test_reprice_profiles(self):
        profiles = profiles_fixture()
        repriced = reprice_profiles(profiles, {"mid-domestic": 0.5})
        assert repriced["simple"]["mid-domestic"].cost_rub == pytest.approx(0.20)
        assert repriced["medium"]["mid-domestic"].cost_rub == pytest.approx(0.36)
        assert repriced["simple"]["mid-domestic"].quality == 0.96          # остальные поля не тронуты
        assert repriced["simple"]["small-local"] is profiles["simple"]["small-local"]
        assert profiles["simple"]["mid-domestic"].cost_rub == 0.40         # исходные профили не изменены
        assert repriced is not profiles


# ----------------------------------------------------------------------------------------------------------------------
# Динамический маршрутизатор
# ----------------------------------------------------------------------------------------------------------------------

def make_dynamic(clock, *, flags=True, base=None, source=None, with_profiles=True, **kwargs):
    source = source or Source(make_raw())
    store = ConfigStore(source, clock=clock)
    if flags is not None:
        store.refresh()
    board = StateBoard(clock=clock)
    router = DynamicRouter(
        base if base is not None else StubRouter(),
        store,
        board,
        base_profiles=profiles_fixture() if with_profiles else None,
        baseline_models=models_section(),
        clock=clock,
        rng=lambda: 0.0,
        **kwargs,
    )
    return router, store, board, source


def feed(board, model, *, ratio=None, latency=None, health=None, remaining=None):
    if ratio is not None:
        board.put("latency_ratio", model, ratio)
    if latency is not None:
        board.put("latency_s", model, latency)
    if health is not None:
        board.put("health", model, health)
    if remaining is not None:
        board.put("rate_limit_remaining", model, remaining)


def tick(clock, router, board, model, seconds, step=10, **values):
    """Каждые step секунд обновляем доску и вызываем update(); возвращаем все изменения."""
    changes = []
    for _ in range(int(seconds // step)):
        feed(board, model, **values)
        changes += router.update()
        clock.advance(step)
    return changes


@pytest.mark.unit
class TestDynamicConfig:
    def test_defaults(self):
        c = DynamicConfig()
        assert (c.enter_ratio, c.exit_factor, c.enter_hold_s, c.exit_hold_s, c.min_dwell_s) == (1.5, 0.7, 30.0, 300.0, 300.0)
        assert (c.quota_floor, c.quota_resume, c.stale_release_s) == (0.05, 0.15, 600.0)

    @pytest.mark.parametrize("kwargs", [
        {"enter_ratio": 1.0}, {"exit_factor": 1.0}, {"exit_factor": 0.0}, {"smoothing": 0.0}, {"smoothing": 1.5},
        {"enter_hold_s": -1}, {"min_dwell_s": -1}, {"quota_floor": 0.2, "quota_resume": 0.1},
        {"quota_floor": -0.1}, {"quota_resume": 1.5},
    ])
    def test_validation(self, kwargs):
        with pytest.raises(ValueError):
            DynamicConfig(**kwargs)


@pytest.mark.unit
class TestDynamicRouterLatency:
    def test_slow_state_appears_after_hold_and_feeds_signals(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        changes = tick(clock, router, board, "strong-default", 20, ratio=2.0, latency=5.5)
        assert changes == [] and router.slow_models() == frozenset()
        assert router.signals_of(REQUEST).live_latency_s == {}
        changes = tick(clock, router, board, "strong-default", 20, ratio=2.0, latency=5.5)
        assert [(c.model, c.kind, c.on) for c in changes] == [("strong-default", "slow", True)]
        signals = router.signals_of(REQUEST)
        assert signals.live_latency_s == {"strong-default": 5.5}
        assert signals.budget_state == NORMAL

    def test_stale_latency_value_is_not_passed_on(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        tick(clock, router, board, "strong-default", 50, ratio=2.0, latency=5.5)
        assert "strong-default" in router.slow_models()
        clock.advance(45)                                   # замеры перестали приходить
        assert router.signals_of(REQUEST).live_latency_s == {}

    def test_dead_band_keeps_state(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        tick(clock, router, board, "strong-default", 60, ratio=2.0)
        assert "strong-default" in router.slow_models()
        # 1,2 — между порогом выхода (1,05) и порогом входа (1,5): ни вход, ни выход
        tick(clock, router, board, "strong-default", 900, ratio=1.2)
        assert "strong-default" in router.slow_models()

    def test_exit_needs_five_minutes_below_exit_threshold(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        tick(clock, router, board, "strong-default", 60, ratio=2.0)
        changes = tick(clock, router, board, "strong-default", 200, ratio=1.0)
        assert changes == [] and "strong-default" in router.slow_models()
        changes = tick(clock, router, board, "strong-default", 200, ratio=1.0)
        assert [(c.model, c.on) for c in changes] == [("strong-default", False)]
        assert router.slow_models() == frozenset()

    def test_flapping_input_causes_one_switch_not_thirty(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        changes, naive, state = [], 0, False
        for step in range(360):
            high = (step // 12) % 2 == 0
            if high != state:
                naive, state = naive + 1, high
            feed(board, "strong-default", ratio=2.0 if high else 1.0)
            changes += router.update()
            clock.advance(10)
        assert naive == 30
        assert len(changes) <= 2

    def test_stale_ratio_releases_slow_state_after_timeout(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        tick(clock, router, board, "strong-default", 60, ratio=2.0)
        assert "strong-default" in router.slow_models()
        # данных нет: сначала держим состояние, потом (после 600 с) считаем, что это «условие выхода», ещё 300 с выдержки
        for _ in range(60):
            router.update()
            clock.advance(10)
        assert "strong-default" in router.slow_models()
        changes = []
        for _ in range(40):
            changes += router.update()
            clock.advance(10)
        assert [(c.model, c.on) for c in changes] == [("strong-default", False)]

    def test_models_are_independent(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        for _ in range(6):
            feed(board, "strong-default", ratio=2.0, latency=6.0)
            feed(board, "mid-domestic", ratio=1.0, latency=2.0)
            router.update()
            clock.advance(10)
        assert router.slow_models() == frozenset({"strong-default"})
        assert router.signals_of(REQUEST).live_latency_s == {"strong-default": 6.0}


@pytest.mark.unit
class TestDynamicRouterHealth:
    def test_unhealthy_model_is_excluded_after_hold(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        decision = StubRouter().route(REQUEST)
        tick(clock, router, board, "mid-domestic", 10, health=0.0)
        assert router.excluded_models() == frozenset()
        tick(clock, router, board, "mid-domestic", 10, health=0.0)
        assert router.excluded_models() == frozenset({"mid-domestic"})
        assert router.admissible_of(REQUEST, decision) == ["strong-default"]

    def test_nothing_excluded_by_default(self):
        router, *_ = make_dynamic(Clock())
        assert router.admissible_of(REQUEST, StubRouter().route(REQUEST)) == ["mid-domestic", "strong-default"]

    def test_if_everything_is_excluded_keep_the_original_candidates(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        for _ in range(3):
            feed(board, "mid-domestic", health=0.0)
            feed(board, "strong-default", health=0.0)
            router.update()
            clock.advance(10)
        assert router.excluded_models() == frozenset({"mid-domestic", "strong-default"})
        assert router.admissible_of(REQUEST, StubRouter().route(REQUEST)) == ["mid-domestic", "strong-default"]

    def test_exhausted_rate_limit_excludes_and_recovers_with_margin(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        tick(clock, router, board, "strong-default", 30, remaining=0.03)
        assert router.excluded_models() == frozenset({"strong-default"})
        # 10% — выше порога входа (5%), но ниже порога возврата (15%): состояние держится
        tick(clock, router, board, "strong-default", 600, remaining=0.10, health=1.0)
        assert router.excluded_models() == frozenset({"strong-default"})
        tick(clock, router, board, "strong-default", 130, remaining=0.60, health=1.0)
        assert router.excluded_models() == frozenset()

    def test_missing_health_data_does_not_exclude(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        tick(clock, router, board, "mid-domestic", 20, health=0.0)
        assert "mid-domestic" in router.excluded_models()
        clock.advance(40)                                    # пробы замолчали: данные устарели
        changes = []
        for _ in range(20):
            changes += router.update()
            clock.advance(10)
        assert router.excluded_models() == frozenset()       # молчание — не «болен»: возвращаемся к статике

    def test_excluded_model_is_logged_in_reason(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        tick(clock, router, board, "mid-domestic", 20, health=0.0)
        assert ";dyn:out:mid-domestic" in router.route(REQUEST).reason


@pytest.mark.unit
class TestDynamicRouterPricesAndConfig:
    def test_prices_follow_the_bundle_without_restart(self):
        clock = Clock()
        router, store, board, source = make_dynamic(clock)
        assert router.profiles()["simple"]["mid-domestic"].cost_rub == pytest.approx(0.40)
        source.value = make_raw(version=2, sections=make_sections(models=models_section(mid=(270, 540))))
        assert store.refresh().status == STATUS_APPLIED
        profiles = router.profiles()
        assert profiles["simple"]["mid-domestic"].cost_rub == pytest.approx(0.20)
        assert profiles["medium"]["mid-domestic"].cost_rub == pytest.approx(0.36)
        assert profiles["simple"]["strong-default"].cost_rub == pytest.approx(2.00)
        store.rollback("ilya")
        assert router.profiles()["simple"]["mid-domestic"].cost_rub == pytest.approx(0.40)

    def test_exchange_rate_moves_only_the_foreign_model(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        board.put("fx_rub_per_usd", "USD", 116.0)
        profiles = router.profiles()
        assert profiles["simple"]["strong-default"].cost_rub == pytest.approx(2.00 * 116 / 108)
        assert profiles["simple"]["mid-domestic"].cost_rub == pytest.approx(0.40)
        clock.advance(DEFAULT_TTL_S["fx_rub_per_usd"] + 1)
        assert router.profiles()["simple"]["strong-default"].cost_rub == pytest.approx(2.00)   # курс устарел — не учитываем

    def test_factors_and_profiles_are_empty_without_config_or_when_flag_is_off(self):
        clock = Clock()
        router, store, board, _ = make_dynamic(clock, flags=None)
        assert store.bundle is None and router.factors() == {}
        assert router.profiles()["simple"]["mid-domestic"].cost_rub == pytest.approx(0.40)
        router, store, board, _ = make_dynamic(clock, source=Source(make_raw(
            sections=make_sections(models=models_section(mid=(270, 540)), flags={FLAG_DYNAMIC: True, FLAG_PRICES: False}))))
        assert router.factors() == {}
        assert router.profiles()["simple"]["mid-domestic"].cost_rub == pytest.approx(0.40)

    def test_kill_switch_turns_everything_dynamic_off(self):
        clock = Clock()
        router, store, board, _ = make_dynamic(clock)
        tick(clock, router, board, "strong-default", 60, ratio=2.0, latency=6.0, health=0.0)
        board.put("fx_rub_per_usd", "USD", 116.0)
        assert router.signals_of(REQUEST).live_latency_s and router.excluded_models() and router.factors()
        store.override_flag(FLAG_DYNAMIC, False, by="duty-engineer")
        assert router.signals_of(REQUEST).live_latency_s == {}
        assert router.admissible_of(REQUEST, StubRouter().route(REQUEST)) == ["mid-domestic", "strong-default"]
        assert router.factors() == {}
        assert ";dyn:off" in router.route(REQUEST).reason
        store.clear_flag_override(FLAG_DYNAMIC, by="duty-engineer")
        assert router.signals_of(REQUEST).live_latency_s

    def test_single_flags_work_separately(self):
        clock = Clock()
        router, store, board, _ = make_dynamic(clock)
        tick(clock, router, board, "strong-default", 60, ratio=2.0, latency=6.0, health=0.0)
        store.override_flag(FLAG_LATENCY, False, by="x")
        assert router.signals_of(REQUEST).live_latency_s == {}
        assert router.excluded_models() and router.admissible_of(REQUEST, replace(StubRouter().route(REQUEST), model="strong-default", fallback_model=None)) == ["strong-default"]
        store.override_flag(FLAG_HEALTH, False, by="x")
        decision = replace(StubRouter().route(REQUEST), model="strong-default", fallback_model="mid-domestic")
        assert router.admissible_of(REQUEST, decision) == ["strong-default", "mid-domestic"]

    def test_budget_state_comes_from_the_callback(self):
        clock = Clock()
        router, *_ = make_dynamic(clock, budget_state_of=lambda request: BLOCK)
        assert router.signals_of(REQUEST).budget_state == BLOCK

    def test_budget_callback_failure_falls_back_to_normal(self, caplog):
        def broken(request):
            raise RuntimeError("ledger is down")

        router, *_ = make_dynamic(Clock(), budget_state_of=broken)
        with caplog.at_level(logging.ERROR):
            assert router.signals_of(REQUEST).budget_state == NORMAL
        assert any(r.levelno == logging.ERROR for r in caplog.records)


@pytest.mark.unit
class TestDynamicRouterRoute:
    def test_reason_gets_config_version(self):
        clock = Clock()
        router, *_ = make_dynamic(clock)
        decision = router.route(REQUEST)
        assert decision.reason == "level:classifier;cfg:1"
        assert (decision.model, decision.fallback_model, decision.request_class) == ("mid-domestic", "strong-default", "medium")

    def test_empty_reason_has_no_leading_separator(self):
        router, *_ = make_dynamic(Clock(), base=StubRouter(reason=""))
        assert router.route(REQUEST).reason == "cfg:1"

    def test_slow_models_are_listed_in_reason(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        tick(clock, router, board, "strong-default", 60, ratio=2.0, latency=6.0)
        assert router.route(REQUEST).reason == "level:classifier;cfg:1;dyn:slow:strong-default"

    def test_same_object_when_there_is_nothing_to_add(self):
        fixed = RouteDecision(model="mid-domestic", request_class="medium", reason="level:rules")

        class Fixed(Router):
            def route(self, request):
                return fixed

        router, store, *_ = make_dynamic(Clock(), flags=None, base=Fixed())
        assert store.bundle is None
        assert router.route(REQUEST).reason == "level:rules;dyn:off"      # нет конфигурации — динамика выключена
        store.override_flag(FLAG_DYNAMIC, True, by="ilya")
        assert router.route(REQUEST) is fixed                              # включена, но добавить нечего

    def test_unbound_router_fails_loudly_and_bind_fixes_it(self):
        clock = Clock()
        router = DynamicRouter(None, ConfigStore(Source(make_raw()), clock=clock), StateBoard(clock=clock))
        with pytest.raises(RuntimeError):
            router.route(REQUEST)
        router.bind(StubRouter())
        assert router.route(REQUEST).model == "mid-domestic"

    def test_base_router_errors_are_not_swallowed(self):
        class Broken(Router):
            def route(self, request):
                raise KeyError("boom")

        router, *_ = make_dynamic(Clock(), base=Broken())
        with pytest.raises(KeyError):
            router.route(REQUEST)

    def test_status_snapshot(self):
        clock = Clock()
        router, _, board, _ = make_dynamic(clock)
        tick(clock, router, board, "strong-default", 60, ratio=2.0, latency=6.0)
        status = router.status()
        assert status["slow"] == ["strong-default"] and status["out"] == []
        assert status["config"]["version"] == 1
        assert status["factors"]["mid-domestic"] == 1.0
        assert status["flips"] == {"small-local": 0, "mid-domestic": 0, "strong-default": 1}


@pytest.mark.integration
class TestDynamicRouterWithPolicyRouter:
    """Нужны решённые задания урока 5.4 (PolicyRouter, профили, политики). Запуск вручную:
    pytest tests/test_control_plane.py -m integration"""

    def test_live_latency_changes_the_choice_for_frontline(self):
        from app.routing.objectives import PolicyRouter, load_policies, load_profiles

        clock = Clock()
        dyn, _, board, _ = make_dynamic(clock)
        try:
            policy = PolicyRouter(
                StubRouter(), load_policies(), load_profiles(),
                tier_of=lambda request: "frontline",
                signals_of=dyn.signals_of, admissible_of=dyn.admissible_of,
            )
            dyn.bind(policy)
            before = dyn.route(REQUEST)
            tick(clock, dyn, board, "mid-domestic", 60, ratio=3.0, latency=12.0)
            after = dyn.route(REQUEST)
        except Exception as exc:  # noqa: BLE001 - задания 5.4 ещё не выполнены
            pytest.skip(f"PolicyRouter не готов: {exc!r}")
        if before.model is None:
            pytest.skip("PolicyRouter не реализован")
        assert before.model == "mid-domestic"
        assert after.model == "strong-default"
        assert "dyn:slow:mid-domestic" in after.reason
