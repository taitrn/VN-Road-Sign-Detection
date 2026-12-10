"""Explicit, rank-zero W&B tracking without native duplicate integrations."""
from __future__ import annotations
import os
from urllib.parse import urlsplit
from vn_tsd.utils.io import save_json


def tracking_settings(cfg):
    """Resolve explicit runtime overrides, environment, then team defaults."""
    runtime, project = cfg.get("runtime_cfg", {}), cfg["project"]
    settings = {key: runtime.get(f"wandb_{key}") or os.environ.get(f"WANDB_{key.upper()}")
                or project.get(f"wandb_{key}") for key in ("base_url", "entity", "project")}
    host = str(settings["base_url"] or "https://api.forge.coreweave.com").rstrip("/")
    if host == "https://forge.coreweave.com":
        host = "https://api.forge.coreweave.com"
    url = urlsplit(host)
    if url.scheme not in ("http", "https") or not url.netloc or url.username or url.password or url.query or url.fragment:
        raise ValueError("W&B base URL must be an HTTP(S) endpoint without credentials or query parameters")
    settings["base_url"] = host
    if any(not isinstance(settings[key], str) or not settings[key].strip() for key in ("entity", "project")):
        raise ValueError("W&B entity and project must be explicit nonempty names")
    return settings


def _has_explicit_entity(cfg) -> bool:
    runtime = cfg.get("runtime_cfg") or {}
    return bool(runtime.get("wandb_entity") or os.environ.get("WANDB_ENTITY", "").strip())


def tracking_preflight(cfg, *, timeout=15, check_write=False):
    """Authenticate a viewer query and optionally require write access to the team entity (no fallback)."""
    if os.environ.get("WANDB_MODE", "online") != "online":
        raise ValueError("Required W&B tracking cannot use offline/disabled mode")
    settings = tracking_settings(cfg)
    key = os.environ.get("WANDB_API_KEY", "").strip()
    if not key:
        raise ValueError("Set WANDB_API_KEY through the environment or Kaggle Secrets")
    import wandb
    try:
        api = wandb.Api(overrides=settings, api_key=key, timeout=timeout)
        viewer = api.viewer
        if not viewer:
            raise RuntimeError("No authenticated viewer")
    except Exception as error:
        raise RuntimeError(f"W&B authentication/connectivity failed ({type(error).__name__}); "
                           "check the configured endpoint, network access, API key, and team permissions") from None
    default_entity = getattr(api, "default_entity", None) or (
        viewer.get("entity") if isinstance(viewer, dict) else getattr(viewer, "entity", None)
    )
    if (
        check_write
        and not _has_explicit_entity(cfg)
        and isinstance(default_entity, str)
        and default_entity.strip()
        and default_entity.strip() != settings["entity"]
    ):
        writable = False
        create_fn = getattr(api, "create_project", None)
        if callable(create_fn):
            try:
                create_fn(settings["project"], entity=settings["entity"])
                writable = True
            except Exception:
                writable = False
        else:
            try:
                projects = list(api.projects(entity=settings["entity"]))
                writable = any(getattr(p, "name", None) == settings["project"] for p in projects)
            except Exception:
                writable = False
        if not writable:
            raise RuntimeError(f"W&B API key cannot write to entity '{settings['entity']}' project "
                               f"'{settings['project']}'; join the team or use a team member's key")
    return settings


def run_tags(cfg):
    """The shared run name has no variant slot; tags keep refine/baseline runs filterable."""
    refine = cfg.get("model", {}).get("refine", {}).get("enabled")
    online = cfg.get("online_preprocess", {}).get("enabled")
    return ["refine" if refine else "baseline", "online" if online else "offline"]


_EPOCH_STEP_METRICS = ("train_loss", "val_loss", "lr", "val/*", "refine/*", "is_best", "patience_count")
_SUMMARY_EXTENDED_KEYS = ("AP_small", "AR100_small", "mAP_medium", "mAP_large", "AR100_medium", "AR100_large")


class Tracking:
    def __init__(self, cfg, run_dir, main):
        self.cfg, self.run_dir, self.main = cfg, run_dir, main
        self.run = None

    def start(self):
        if not self.main or not self.cfg["train"]["require_wandb"]:
            return
        try:
            settings = tracking_preflight(self.cfg, check_write=not _has_explicit_entity(self.cfg))
        except TypeError:
            settings = tracking_preflight(self.cfg)
        import wandb
        if wandb.run is not None:
            raise RuntimeError("Finish the existing W&B run before starting an experiment")
        try:
            # Avoid inheriting a stale wandb-core service from a parent notebook/launcher process.
            os.environ.pop("WANDB_SERVICE", None)
            self.run = wandb.init(entity=settings["entity"], project=settings["project"],
                                  name=self.cfg["train"]["run_name"], config=self.cfg, tags=run_tags(self.cfg),
                                  dir=str(self.run_dir), mode="online",
                                  settings=wandb.Settings(base_url=settings["base_url"], init_timeout=60))
            if self.run is None:
                raise RuntimeError("W&B did not return an online run")
            define_metric = getattr(self.run, "define_metric", None)
            if callable(define_metric):
                define_metric("epoch")
                for prefix in _EPOCH_STEP_METRICS:
                    define_metric(prefix, step_metric="epoch")
            save_json(dict(id=self.run.id, url=self.run.url, api_base_url=settings["base_url"],
                           entity=settings["entity"], project=settings["project"]), self.run_dir / "wandb_run.json")
        except Exception as error:
            self.run = self.run or wandb.run
            try:
                self.finish(False)
            except Exception:
                self.run = None
            detail = f"{type(error).__name__}: {error}"
            key = os.environ.get("WANDB_API_KEY", "").strip()
            if key:
                detail = detail.replace(key, "[REDACTED]")
            raise RuntimeError(
                f"W&B run initialization failed ({detail[:300]}); "
                f"verify endpoint={settings['base_url']} entity={settings['entity']} "
                f"project={settings['project']} and project permissions"
            ) from None

    def log(self, row):
        if self.run is not None:
            payload = {key: row[key] for key in ("epoch", "train_loss", "val_loss", "lr", "is_best", "patience_count")}
            payload.update({f"val/{key}": row[key] for key in ("mAP50-95", "mAP50", "mAP75", "AR100")
                            if row.get(key) is not None})
            alpha = row.get("refine_alpha")
            if isinstance(alpha, dict):
                for stat in ("min", "mean", "max", "effective_rms"):
                    if alpha.get(stat) is not None:
                        key = "refine/effective_rms" if stat == "effective_rms" else f"refine/alpha_{stat}"
                        payload[key] = alpha[stat]
            self.run.log(payload, step=row["epoch"])
            if row["is_best"]:
                # Summary of val/* is the last epoch; keep the selected epoch under separate keys.
                best = {f"best_val/{key}": row[key] for key in ("mAP50-95", "mAP50", "mAP75", "AR100")
                        if row.get(key) is not None}
                best.update({f"best_val/{key}": value for key, value in (row.get("extended") or {}).items()
                             if key in _SUMMARY_EXTENDED_KEYS and value is not None})
                self.run.summary.update(dict(best, best_epoch=row["epoch"]))

    def log_evaluation(self, split, result):
        if self.run is not None:
            payload = {f"{split}/{key}": value for key, value in result["metrics"].items() if value is not None}
            extended = result.get("extended") or {}
            payload.update({f"{split}/{key}": extended[key] for key in _SUMMARY_EXTENDED_KEYS
                            if extended.get(key) is not None})
            if payload:
                self.run.summary.update(payload)

    def finish(self, success):
        if self.run is not None:
            run = self.run
            self.run = None
            run.finish(exit_code=0 if success else 1)
