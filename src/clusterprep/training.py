"""Expériences supervisées, avec sélection sur validation ou durée fixe."""

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import csv
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import re
import time
import uuid
import warnings
from .labels import (
    BINARY_TASKS,
    SUBTYPE_TASKS,
    TASK_NAMES,
    labels_for,
    task_target,
    merge_cluster_labels,
)
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, BatchSampler, RandomSampler
from .dataset import ClusterDataset
from .augmentation import validate_zoom, variant_count
from .io import CLASS_NAMES
from .metrics import (
    classification_metrics,
    multilabel_metrics,
    resolve_thresholds,
    select_multilabel_thresholds,
)
from .models import build_model, _list_models_with_scattering
from .splits import split_data_keys, split_distribution
from .processed import prepare_processed
from .progress import progress, message
from .training_core import (
    TrainingConfig,
    LEGACY_TRAINING_CONFIG,
    EarlyStopping,
    compute_class_weights,
    build_criterion,
    build_optimizer,
    build_scheduler,
    mixup_batch,
    move_batch_to_device,
    forward_model,
    compile_training_model,
)
from .transfer import (
    TransferConfig,
    TransferPhase,
    load_pretrained_modules_from_state,
    read_checkpoint_state,
    configure_transfer_phase,
    set_transfer_train_mode,
    validate_transfer_plan,
    prepare_transfer_source,
)
from .modular_transfer import (
    ModularTransferConfig,
    TransferError,
    initialize_transfer,
    parse_transfer,
)
from .experiment_loader import resolve_transfer_splits, audit_transfer_splits
from .cross_validation import CrossValidationConfig, parse_cross_validation


@dataclass(frozen=True)
class ExperimentConfig(TrainingConfig):
    name: str
    mode: str = "raw"
    model: str = "cnn"
    task: str = "de_nde"
    candidate_policy: str = "positive"
    thresholds: dict = field(default_factory=lambda: {"RR": 0.5, "RH": 0.5})
    threshold_selection: str = "fixed"
    threshold_min_precision: float = 0.8
    threshold_grid: list = field(
        default_factory=lambda: [i / 100 for i in range(5, 100, 5)]
    )
    transfer: TransferConfig | ModularTransferConfig | None = None
    training_phases: list[TransferPhase] = field(default_factory=list)
    cross_validation: CrossValidationConfig | None = None
    seed: int = 42
    size: int = 128
    width: int = 16
    augmentation: dict = field(default_factory=dict)
    augment: bool = True
    balanced_rr_sampling: bool = False
    cache: bool = True
    processed_dir: str | None = "processed"
    verbose: bool = True
    num_workers: int = 0
    device: str = "auto"
    monitor: str = "val_loss"
    min_delta: float = 0.0
    class_weight: str = "balanced"
    model_params: dict = field(default_factory=dict)
    modalities: list | None = None
    missing_modality_policy: str = "optional"
    legacy: dict = field(default_factory=dict)
    include_masks: bool = True
    normalization: dict = field(default_factory=dict)
    normalization_bounds: dict = field(default_factory=dict)
    radio_source: str = "RAW"
    missing_radio_policy: str = "error"
    radio_preprocessing: str = "historical"
    matched_resolution: dict | None = None
    matched_records: dict | None = None
    matched_cache_dir: str | None = None
    evaluate_test: bool = True
    planck: dict = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.evaluate_test, bool):
            raise ValueError("evaluate_test must be boolean")
        if self.radio_preprocessing not in {"historical", "matched_resolution"}:
            raise ValueError("Unknown radio_preprocessing")
        if self.radio_preprocessing == "matched_resolution":
            from .matched_dataset import MatchedResolutionConfig

            MatchedResolutionConfig.parse(self.matched_resolution)
            if self.modalities != ["radio", "xray"] and (
                not self.modalities
                or "planck" not in self.modalities
                or "radio" not in self.modalities
                or set(self.modalities) - {"radio", "xray", "planck"}
            ):
                raise ValueError(
                    "Matched training requires explicit radio/xray or radio/planck modalities"
                )
        from .planck import validate_planck, normalization_options

        validate_planck(self.planck, self.modalities)
        object.__setattr__(
            self,
            "normalization",
            normalization_options(self.normalization, self.modalities),
        )
        from .io import validate_radio_source

        validate_radio_source(self.radio_source)
        if self.missing_radio_policy != "error":
            raise ValueError("missing_radio_policy: seule 'error' est supportée")
        from .modalities import validate_modalities

        validate_modalities(
            self.modalities,
            self.missing_modality_policy,
            self.legacy,
            self.include_masks,
        )
        from .radio_noise import validate_radio_noise

        if not isinstance(self.augmentation, dict) or set(self.augmentation) - {
            "radio_noise",
            "zoom",
        }:
            raise ValueError(
                "augmentation: seules les clés radio_noise et zoom sont acceptées"
            )
        validate_zoom(self.augmentation.get("zoom"))
        noise = validate_radio_noise(self.augmentation.get("radio_noise"))
        if noise["enabled"] and self.model == "dual_ssn":
            raise ValueError(
                "radio_noise incompatible avec dual_ssn (scattering précalculé)"
            )
        object.__setattr__(
            self, "cross_validation", parse_cross_validation(self.cross_validation)
        )
        object.__setattr__(self, "transfer", parse_transfer(self.transfer))
        if isinstance(self.transfer, TransferConfig) and self.task != "rr_rh":
            raise ValueError(
                "Legacy transfer learning requires task='rr_rh'; use sources/mappings for other tasks"
            )
        if not isinstance(self.training_phases, (list, tuple)):
            raise ValueError("training_phases must be a list")
        phases = [
            TransferPhase(**p) if isinstance(p, dict) else p
            for p in self.training_phases
        ]
        if not all(isinstance(p, TransferPhase) for p in phases):
            raise ValueError("training_phases must contain phase objects")
        for phase in phases:
            phase.__post_init__()
        if len({p.name for p in phases}) != len(phases):
            raise ValueError("Duplicate training phase names")
        if phases and isinstance(self.transfer, TransferConfig):
            raise ValueError(
                "Use either legacy transfer.phases or training_phases, not both"
            )
        object.__setattr__(self, "training_phases", phases)
        resolve_thresholds(self.thresholds)
        if self.threshold_selection not in {"fixed", "f1", "recall_at_precision"}:
            raise ValueError("threshold_selection : fixed, f1 ou recall_at_precision")
        if self.task in BINARY_TASKS and self.threshold_selection != "fixed":
            raise ValueError("La sélection de seuils est réservée à rr_rh")
        if (
            not np.isfinite(self.threshold_min_precision)
            or not 0 <= self.threshold_min_precision <= 1
        ):
            raise ValueError("threshold_min_precision doit être entre 0 et 1")
        if (
            not isinstance(self.threshold_grid, (list, tuple))
            or not self.threshold_grid
            or any(
                not isinstance(v, (int, float)) or not np.isfinite(v) or not 0 < v < 1
                for v in self.threshold_grid
            )
        ):
            raise ValueError("threshold_grid : liste non vide de nombres entre 0 et 1")
        if not isinstance(self.model_params, dict) or not all(
            isinstance(k, str) for k in self.model_params
        ):
            raise ValueError("model_params doit être un dictionnaire à clés texte")
        try:
            json.dumps(self.model_params, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("model_params doit être sérialisable en JSON") from error
        if self.processed_dir is not None:
            object.__setattr__(self, "processed_dir", str(self.processed_dir))
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.name):
            raise ValueError("name doit être un identifiant sans chemin")
        if self.mode not in {"raw", "pair", "multimodal"}:
            raise ValueError("mode doit être raw, pair ou multimodal")
        for key in ("size", "width", "batch_size", "epochs", "patience"):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f"{key} doit être un entier positif")
        if (
            self.size < 2
            or not isinstance(self.num_workers, int)
            or self.num_workers < 0
        ):
            raise ValueError("size >= 2 et num_workers >= 0 requis")
        for key in ("learning_rate", "weight_decay", "min_delta"):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} doit être fini et positif ou nul")
        if self.learning_rate == 0:
            raise ValueError("learning_rate doit être strictement positif")
        if self.monitor not in {"val_loss", "val_macro_f1", "val_balanced_accuracy"}:
            raise ValueError(
                "monitor attendu : val_loss, val_macro_f1, val_balanced_accuracy"
            )
        if self.class_weight not in {"none", "balanced"}:
            raise ValueError("class_weight doit être none ou balanced")
        if self.task not in TASK_NAMES:
            raise ValueError("task doit être de_nde, rr_rh, rr_binary ou rh_binary")
        if self.candidate_policy not in {"positive", "ignore"}:
            raise ValueError("candidate_policy doit être positive ou ignore")


def _training_phases(config):
    if isinstance(getattr(config, "transfer", None), TransferConfig):
        return config.transfer.phases
    return getattr(config, "training_phases", [])


class _MergeSingletonBatchSampler(BatchSampler):
    """Fusionne le dernier singleton avec le lot précédent, sans perdre de données."""

    def __iter__(self):
        previous = None
        for batch in super().__iter__():
            if previous is not None:
                if len(batch) == 1:
                    yield previous + batch
                    previous = None
                    continue
                yield previous
            previous = batch
        if previous is not None:
            yield previous

    def __len__(self):
        count = super().__len__()
        return count - int(count > 1 and len(self.sampler) % self.batch_size == 1)


def _json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _validate_splits(
    info,
    splits,
    class_names,
    task="de_nde",
    candidate_policy="positive",
    *,
    allow_empty_validation=False,
    allow_empty_test=False,
):
    if len(class_names) < 2 or len(set(class_names)) != len(class_names):
        raise ValueError("Au moins deux classes distinctes requises")
    if len(splits) != 3:
        raise ValueError("Trois splits train/validation/test attendus")
    seen = set()
    for index, keys in enumerate(splits):
        if (
            not keys
            and not (index == 1 and allow_empty_validation)
            and not (index == 2 and allow_empty_test)
        ) or len(keys) != len(set(keys)):
            raise ValueError("Splits non vides et sans clés dupliquées requis")
        clusters = set()
        for key in keys:
            task_target(info[key], task, candidate_policy, class_names)
            if info[key]["cluster_id"] in clusters:
                raise ValueError(
                    "Cluster dupliqué dans un split : dédupliquer les observations"
                )
            clusters.add(info[key]["cluster_id"])
        if seen & clusters:
            raise ValueError("Fuite de clusters entre les splits")
        seen.update(clusters)
        if task in SUBTYPE_TASKS and keys:
            targets = {task_target(info[k], task, candidate_policy)[0] for k in keys}
            if len(targets) != 2:
                warnings.warn(
                    f"{task} split {index}: classe absente, ROC-AUC indéfinie",
                    UserWarning,
                )
    labels = {}
    for keys in splits:
        for key in keys:
            item = info[key]
            previous = labels.setdefault(item["cluster_id"], labels_for(item))
            if previous != labels_for(item):
                raise ValueError("Classes contradictoires pour un cluster")


def _inputs(batch, mode, model=None):
    if "image" in batch:
        return batch["image"]
    names = ("raw",) if mode == "raw" else ("raw", "chandra", "chandra_mask")
    x = torch.cat([batch[name] for name in names], dim=1)
    if model is not None and getattr(
        model,
        "uses_precomputed_scattering",
        False,
    ):
        if "scattering" not in batch:
            raise ValueError("Le modèle requiert un scattering précalculé")
        return x, batch["scattering"]
    return x


def compute_task_counts(
    data_info,
    train_keys,
    task,
    candidate_policy="positive",
):
    targets = [task_target(data_info[k], task, candidate_policy)[0] for k in train_keys]
    if task in BINARY_TASKS:
        return [sum(t == i for t in targets) for i in range(2)]
    masks = [task_target(data_info[k], task, candidate_policy)[1] for k in train_keys]
    return (np.asarray(targets) * np.asarray(masks)).sum(axis=0).tolist()


from .profiling import (
    scope as _profile_scope,
    current as _profile_current,
    timed as _profile_timed,
)


@_profile_timed("epoch_loop")
def _epoch(
    model,
    loader,
    config,
    device,
    class_names,
    optimizer=None,
    weights=None,
    description=None,
    criterion=None,
    scheduler=None,
    input_adapter=None,
    frozen_modules=(),
    training_model=None,
):
    training = optimizer is not None
    profile = _profile_current()
    measured_loader = (
        profile.batches(loader, training) if profile is not None else loader
    )
    model.train(training)
    if training and frozen_modules:
        set_transfer_train_mode(model, frozen_modules)
    labels, probabilities, predictions, masks = [], [], [], []
    loss_denominator = 0.0
    task = getattr(config, "task", "de_nde")
    total_loss, count = 0.0, 0
    prediction_thresholds = (
        np.array(list(resolve_thresholds(config.thresholds, class_names).values()))
        if task == "rr_rh" and not training
        else None
    )
    criterion = criterion or (
        nn.BCEWithLogitsLoss()
        if task == "rr_rh"
        else nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing)
    )
    with (
        torch.enable_grad() if training else torch.inference_mode(),
        progress(
            measured_loader,
            description or ("Entraînement" if training else "Évaluation"),
            getattr(config, "verbose", False),
        ) as bar,
    ):
        for batch in bar:
            with _profile_scope("host_to_device"):
                batch = move_batch_to_device(
                    batch, device, non_blocking=config.non_blocking
                )
            target = batch["label"]
            if task == "rr_rh":
                observed = batch.get("label_mask", torch.ones_like(target))
                if (
                    observed.shape != target.shape
                    or not ((observed == 0) | (observed == 1)).all()
                ):
                    raise ValueError("Masque de labels binaire [B, 2] requis")
                target = torch.where(observed.bool(), target, torch.zeros_like(target))
            if training:
                optimizer.zero_grad(set_to_none=True)
            inputs = (
                input_adapter(batch)
                if input_adapter
                else _inputs(batch, getattr(config, "mode", "raw"), model)
            )
            mixed = (
                training
                and config.use_mixup
                and random.random() < config.mixup_probability
            )
            if mixed and getattr(model, "uses_precomputed_scattering", False):
                raise ValueError("MixUp incompatible avec scattering précalculé")
            if mixed:
                if task == "rr_rh":
                    packed = torch.stack(
                        (target, batch.get("label_mask", torch.ones_like(target))),
                        dim=1,
                    )
                    inputs, packed_a, packed_b, lam = mixup_batch(
                        inputs, packed, config.mixup_alpha
                    )
                    target_a, mask_a = packed_a.unbind(1)
                    target_b, mask_b = packed_b.unbind(1)
                else:
                    inputs, target_a, target_b, lam = mixup_batch(
                        inputs, target, config.mixup_alpha
                    )
            with (
                _profile_scope("forward"),
                (
                    profile.autocast()
                    if profile is not None
                    else _profile_scope("precision_disabled")
                ),
            ):
                logits = forward_model(
                    (
                        training_model
                        if training and training_model is not None
                        else model
                    ),
                    inputs,
                )
            if (
                logits.shape != (len(target), len(class_names))
                or not torch.isfinite(logits).all()
            ):
                raise ValueError(
                    "Le modèle doit retourner des logits finis [B, nombre_classes]"
                )
            if getattr(config, "task", "de_nde") == "rr_rh":
                if target.shape != logits.shape:
                    raise ValueError(
                        f"Target multi-label invalide : "
                        f"{target.shape} != {logits.shape}"
                    )
                if target.dtype != torch.float32:
                    raise TypeError("Les cibles RR/RH doivent être float32")
                if (
                    not torch.isfinite(target).all()
                    or not ((target == 0) | (target == 1)).all()
                ):
                    raise ValueError("Targets binaires finis requis")
            with (
                _profile_scope("loss"),
                (
                    profile.autocast()
                    if profile is not None
                    else _profile_scope("precision_disabled")
                ),
            ):
                # CE simple conservée séparément pour les comparaisons de cohortes.
                if getattr(config, "task", "de_nde") in BINARY_TASKS:
                    if not training:
                        losses = nn.functional.cross_entropy(
                            logits, target, reduction="none"
                        )
                    if mixed:
                        loss = lam * criterion(logits, target_a) + (
                            1 - lam
                        ) * criterion(logits, target_b)
                    else:
                        loss = criterion(logits, target)
                elif getattr(config, "task", "de_nde") == "rr_rh":
                    mask = batch.get("label_mask", torch.ones_like(target))
                    if (
                        mask.shape != target.shape
                        or not ((mask == 0) | (mask == 1)).all()
                    ):
                        raise ValueError("Masque de labels binaire [B, 2] requis")
                    if not training:
                        elements = nn.functional.binary_cross_entropy_with_logits(
                            logits, target, reduction="none"
                        )
                        losses = (elements * mask).sum(1) / mask.sum(1).clamp_min(1)

                    def masked_loss(y, m):
                        values = nn.functional.binary_cross_entropy_with_logits(
                            logits, y, pos_weight=criterion.pos_weight, reduction="none"
                        )
                        return (values * m).sum(), m.sum()

                    if mixed:
                        numerator_a, denominator_a = masked_loss(target_a, mask_a)
                        numerator_b, denominator_b = masked_loss(target_b, mask_b)
                        denominator = lam * denominator_a + (1 - lam) * denominator_b
                        loss = (
                            lam * numerator_a + (1 - lam) * numerator_b
                        ) / denominator.clamp_min(1)
                    else:
                        numerator, denominator = masked_loss(target, mask)
                        loss = numerator / denominator.clamp_min(1)
                    masks.extend(mask.cpu().tolist())
                else:
                    raise ValueError(f"Tâche inconnue : {config.task}")
            if not torch.isfinite(loss):
                raise ValueError("Perte non finie")
            if training and (task != "rr_rh" or float(denominator) > 0):
                with _profile_scope("backward"):
                    scaler = profile.scaler if profile is not None else None
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                    else:
                        loss.backward()
                    if config.gradient_clip_norm > 0:
                        nn.utils.clip_grad_norm_(
                            model.parameters(), max_norm=config.gradient_clip_norm
                        )
                with _profile_scope("optimizer"):
                    stepped = True
                    if scaler is not None:
                        previous_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        stepped = scaler.get_scale() >= previous_scale
                    else:
                        optimizer.step()
                    if scheduler is not None and stepped:
                        scheduler.step()
            with _profile_scope("batch_metrics"):
                metric_logits = logits.detach()
                if profile is not None and (profile.benchmark or {}).get(
                    "precision"
                ) in ("bf16", "fp16"):
                    metric_logits = metric_logits.float()
                if getattr(config, "task", "de_nde") in BINARY_TASKS:
                    proba = metric_logits.softmax(dim=1).cpu().numpy()
                elif getattr(config, "task", "de_nde") == "rr_rh":
                    proba = metric_logits.sigmoid().cpu().numpy()
                else:
                    raise ValueError(f"Tâche inconnue : {config.task}")
                truth = target.cpu().numpy()
                if task == "rr_rh":
                    batch_denominator = float(denominator)
                elif (
                    isinstance(criterion, nn.CrossEntropyLoss)
                    and criterion.weight is not None
                ):
                    batch_denominator = float(criterion.weight[target].sum())
                else:
                    batch_denominator = len(target)
                total_loss += loss.item() * batch_denominator
                loss_denominator += batch_denominator
                count += len(target)
                bar.set_postfix(
                    loss=f"{total_loss / max(loss_denominator, 1):.4f}", refresh=False
                )
                labels.extend(truth.tolist())
                probabilities.extend(proba.tolist())
                if not training:
                    sample_losses = losses.detach().cpu().tolist()
                    for i in range(len(target)):
                        if getattr(config, "task", "de_nde") in BINARY_TASKS:
                            true_label = int(truth[i])
                            predicted_label = int(proba[i].argmax())
                        elif getattr(config, "task", "de_nde") == "rr_rh":
                            true_label = truth[i].astype(int).tolist()
                            predicted_label = (
                                (proba[i] >= prediction_thresholds).astype(int).tolist()
                            )
                        else:
                            raise ValueError(f"Tâche inconnue : {config.task}")
                        predictions.append(
                            {
                                "key": batch.get(
                                    "key", list(range(count - len(target), count))
                                )[i],
                                "cluster_id": batch.get(
                                    "cluster_id", [None] * len(target)
                                )[i],
                                **(
                                    {"annotations": batch["annotations"][i]}
                                    if task in SUBTYPE_TASKS
                                    else {}
                                ),
                                "label": true_label,
                                "label_mask": (
                                    mask[i].cpu().tolist() if task == "rr_rh" else None
                                ),
                                "prediction": predicted_label,
                                "has_chandra": bool(
                                    batch.get("has_chandra", [False] * len(target))[i]
                                ),
                                "loss": sample_losses[i],
                                "probabilities": proba[i].tolist(),
                            }
                        )
    if loss_denominator == 0 and count:
        raise ValueError("Aucun label connu dans ce split")
    if count == 0:
        raise ValueError("Aucun exemple dans le DataLoader")
    with _profile_scope("metrics"):
        if getattr(config, "task", "de_nde") in BINARY_TASKS:
            metrics = classification_metrics(
                labels,
                probabilities,
                class_names,
            )
        elif getattr(config, "task", "de_nde") == "rr_rh":
            metrics = multilabel_metrics(
                labels,
                probabilities,
                label_names=class_names,
                thresholds=getattr(config, "thresholds", None),
                mask=masks,
            )
        else:
            raise ValueError(f"Tâche inconnue : {config.task}")
    if task in SUBTYPE_TASKS:
        metrics["task"] = task
        metrics["positive_class"] = class_names[1]
        metrics["negative_categories"] = {
            category: {
                "count": len(rows),
                "false_positives": sum(p["prediction"] == 1 for p in rows),
            }
            for category in sorted(
                {p["annotations"] for p in predictions if p["label"] == 0}
            )
            for rows in [
                [
                    p
                    for p in predictions
                    if p["label"] == 0 and p["annotations"] == category
                ]
            ]
        }
    metrics["loss"] = total_loss / max(loss_denominator, 1)
    return metrics, predictions


def _record_history(run_dir, record):
    """Shared scalar CSV and full JSONL logs for normal and phased training."""
    with (run_dir / "history.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    flat = {k: record[k] for k in ("epoch", "seconds", "learning_rate")}
    for key in ("phase", "phase_epoch"):
        if key in record:
            flat[key] = record[key]
    for prefix, metrics in (("train", record["train"]), ("val", record["validation"])):
        if metrics is None:
            continue
        flat.update(
            {
                f"{prefix}_{k}": v
                for k, v in metrics.items()
                if not isinstance(v, (dict, list))
            }
        )
        for label, scores in metrics.get("per_label", {}).items():
            flat.update(
                {
                    f"{prefix}_{label}_{k}": v
                    for k, v in scores.items()
                    if not isinstance(v, (dict, list))
                }
            )
    path = run_dir / "history.csv"
    new = not path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat))
        if new:
            writer.writeheader()
        writer.writerow(flat)


class Trainer:
    """Moteur générique ; input_adapter(batch) sélectionne les entrées du modèle.

    L'adaptateur renvoie un tenseur, un tuple d'arguments ou un dict d'arguments
    nommés. Toutes ces entrées partagent le même MixUp. Les batches contiennent
    au minimum « label » ; les métadonnées de prédiction sont facultatives.
    """

    def __init__(
        self,
        model,
        config,
        class_names,
        class_counts,
        *,
        device="cpu",
        steps_per_epoch,
        input_adapter=None,
        n_train=None,
    ):
        from .devices import resolve_device

        device = resolve_device(device)
        self.model = model.to(device)
        # Keep model identity and checkpoint keys independent of OptimizedModule.
        # Build once per Trainer, never once per epoch or batch.
        self.training_model = compile_training_model(self.model, config, device)
        if self.training_model is not self.model:
            message(
                f"torch.compile activé : {config.compile_backend}, {config.compile_mode}, "
                f"dynamic={config.compile_dynamic}. Les premiers lots incluent la compilation.",
                getattr(config, "verbose", False),
            )
        self.config, self.class_names, self.device = config, tuple(class_names), device
        self.input_adapter = input_adapter
        self.criterion = build_criterion(config, class_counts, device, n_train=n_train)
        self.steps_per_epoch = steps_per_epoch
        self.frozen_modules = []
        self.optimizer = (
            None if _training_phases(config) else build_optimizer(model, config)
        )
        self.scheduler = (
            build_scheduler(self.optimizer, config, steps_per_epoch)
            if self.optimizer
            else None
        )
        monitor = getattr(config, "monitor", "val_loss")
        self.stopping = EarlyStopping(
            config.patience,
            getattr(config, "min_delta", 0.0),
            "min" if monitor == "val_loss" else "max",
        )
        self.best_epoch = 0
        self.stopped_early = False

    def train_one_epoch(self, loader, description=None):
        if self.optimizer is None:
            raise RuntimeError(
                "Transfer optimizer is not configured; call fit_transfer()"
            )
        return _epoch(
            self.model,
            loader,
            self.config,
            self.device,
            self.class_names,
            optimizer=self.optimizer,
            criterion=self.criterion,
            scheduler=self.scheduler,
            input_adapter=self.input_adapter,
            description=description,
            frozen_modules=self.frozen_modules,
            training_model=self.training_model,
        )

    def evaluate(self, loader, description=None):
        return _epoch(
            self.model,
            loader,
            self.config,
            self.device,
            self.class_names,
            criterion=self.criterion,
            input_adapter=self.input_adapter,
            description=description,
        )

    def fit(
        self,
        train_loader,
        val_loader=None,
        *,
        run_dir=None,
        phase=None,
        selection="validation",
        epoch_callback=None,
    ):
        """Restaure le meilleur modèle sur validation, ou garde la dernière époque.

        Sans val_loader (ou avec un loader vide), entraîne exactement epochs fois.
        Créer un Trainer et un modèle neufs pour chaque expérience.
        """
        if selection not in {"validation", "last_epoch"}:
            raise ValueError("selection must be validation or last_epoch")
        self.has_validation = val_loader is not None and len(val_loader) > 0
        self.select_last = selection == "last_epoch" or not self.has_validation
        if (
            not self.has_validation
            and getattr(self.config, "threshold_selection", "fixed") != "fixed"
        ):
            raise ValueError("Sans validation, threshold_selection doit être fixed")
        history = []
        if run_dir is not None:
            run_dir = Path(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
        profile = _profile_current()
        for epoch in range(1, self.config.epochs + 1):
            if profile is not None:
                profile.epoch = epoch - 1
                profile.sync()
            started = time.perf_counter()
            if run_dir is None:
                train, _ = self.train_one_epoch(train_loader)
                validation, val_predictions = (
                    self.evaluate(val_loader) if self.has_validation else (None, [])
                )
            else:
                train, _ = self.train_one_epoch(
                    train_loader, f"Époque {epoch}/{self.config.epochs} · train"
                )
                validation, val_predictions = (
                    self.evaluate(
                        val_loader, f"Époque {epoch}/{self.config.epochs} · validation"
                    )
                    if self.has_validation
                    else (None, [])
                )
            record = {
                "epoch": epoch,
                "seconds": time.perf_counter() - started,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "train": train,
                "validation": validation,
            }
            if phase is not None:
                record.update(
                    phase=phase,
                    phase_epoch=epoch,
                    learning_rates={
                        g["name"]: g["lr"] for g in self.optimizer.param_groups
                    },
                )
            history.append(record)
            if epoch_callback is not None:
                epoch_callback(record, val_predictions)
            if run_dir is not None:
                _record_history(run_dir, record)
            if self.select_last:
                self.best_epoch = (
                    epoch  # Selected epoch, retained for artifact compatibility.
                )
                if getattr(self.config, "verbose", False):
                    message(
                        f"Époque {epoch:03d}/{self.config.epochs} | loss train={train['loss']:.4f} | durée fixe",
                        True,
                    )
                if profile is not None:
                    profile.sync()
                    profile.record("epoch_total", time.perf_counter() - started)
                continue
            key = getattr(self.config, "monitor", "val_loss").removeprefix("val_")
            if validation[key] is None:
                raise ValueError(f"Métrique val_{key} non définie ; utiliser val_loss")
            improved, stop = self.stopping.update(validation[key], self.model)
            if improved:
                self.best_epoch = epoch
                if run_dir is not None:
                    with _profile_scope("checkpoint"):
                        torch.save(self._checkpoint(epoch, phase), run_dir / "best.pt")
            if getattr(self.config, "verbose", False):
                message(
                    f"Époque {epoch:03d}/{self.config.epochs} | loss train={train['loss']:.4f} "
                    f"val={validation['loss']:.4f} | F1 val={validation.get('macro_f1', 0.):.3f} | "
                    f"{'checkpoint enregistré' if improved else f'patience {self.stopping.bad_epochs}/{self.config.patience}'} "
                    f"| {record['seconds']:.1f} s",
                    True,
                )
            if profile is not None:
                profile.sync()
                profile.record("epoch_total", time.perf_counter() - started)
            if stop and self.config.use_early_stopping:
                self.stopped_early = True
                message("Arrêt anticipé.", getattr(self.config, "verbose", False))
                break
        if not self.select_last:
            self.stopping.restore(self.model)
        elif run_dir is not None:
            with _profile_scope("checkpoint"):
                torch.save(
                    self._checkpoint(self.best_epoch, phase), run_dir / "best.pt"
                )
        return history

    def _checkpoint(self, epoch, phase=None):
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler else None
            ),
            "config": asdict(self.config),
            "class_names": list(self.class_names),
            "epoch": epoch,
            "selection": "last_epoch" if self.select_last else "validation",
            "monitor": (
                getattr(self.config, "monitor", "val_loss")
                if not self.select_last
                else None
            ),
            "score": self.stopping.best,
            "phase": phase,
            "preprocessing": {
                "size": getattr(self.config, "size", None),
                "mode": getattr(self.config, "mode", None),
                "normalization": {
                    "percentile_lo": 30,
                    "percentile_hi": 99,
                    "alpha": 10.0,
                },
            },
            "transfer_report": getattr(self, "initialization_report", None),
        }

    def fit_transfer(
        self,
        train_loader,
        val_loader,
        *,
        run_dir=None,
        phases=None,
        selection="validation",
        epoch_callback=None,
    ):
        """Train phases through fit(), restoring each best before the next phase.

        With validation, compare phase bests. Without it, retain the final phase's
        last epoch. Test loaders are deliberately absent from this API.
        """
        original = self.config
        phase_plan = list(phases) if phases is not None else _training_phases(original)
        if not phase_plan:
            raise ValueError(
                "fit_transfer requires training_phases or legacy config.transfer.phases"
            )
        if isinstance(getattr(original, "transfer", None), TransferConfig):
            modules = validate_transfer_plan(
                self.model, replace(original.transfer, phases=phase_plan)
            )
        else:
            from .transfer import validate_training_phases

            modules = validate_training_phases(self.model, phase_plan)
        if len(train_loader) < 1:
            raise ValueError("No training batches")
        if original.use_scheduler and any(
            original.warmup_fraction * p.epochs * len(train_loader) == 1
            for p in phase_plan
        ):
            raise ValueError(
                "OneCycleLR: warmup_fraction * total_steps must not equal 1 in any phase"
            )
        history, reports = [], []
        best_score = None
        selected_state = None
        selected_stopping = None
        selected_epoch = 0
        selected_phase = None
        any_stopped = False
        run_dir = Path(run_dir) if run_dir is not None else None
        monitor = getattr(original, "monitor", "val_loss")
        try:
            for phase in phase_plan:
                self.config = replace(
                    original,
                    epochs=phase.epochs,
                    patience=phase.patience,
                    weight_decay=phase.weight_decay,
                )
                self.optimizer, self.frozen_modules = configure_transfer_phase(
                    self.model, phase
                )
                self.scheduler = build_scheduler(
                    self.optimizer, self.config, len(train_loader)
                )
                self.stopping = EarlyStopping(
                    phase.patience,
                    getattr(original, "min_delta", 0.0),
                    "min" if monitor == "val_loss" else "max",
                )
                self.best_epoch, self.stopped_early = 0, False
                phase_dir = run_dir / "phases" / phase.name if run_dir else None
                offset = len(history)
                records = self.fit(
                    train_loader,
                    val_loader,
                    run_dir=phase_dir,
                    phase=phase.name,
                    selection=selection,
                    epoch_callback=(
                        (
                            lambda record, predictions: epoch_callback(
                                {**record, "epoch": offset + record["epoch"]},
                                predictions,
                            )
                        )
                        if epoch_callback
                        else None
                    ),
                )
                phase_report = {
                    **asdict(phase),
                    "trainable_groups": list(phase.learning_rates),
                    "frozen_groups": sorted(set(modules) - set(phase.learning_rates)),
                    "epochs_ran": len(records),
                    "best_epoch": self.best_epoch,
                    "global_best_epoch": offset + self.best_epoch,
                    "monitor": monitor if not self.select_last else None,
                    "selection": "last_epoch" if self.select_last else "validation",
                    "monitor_best": self.stopping.best,
                    "stopped_early": self.stopped_early,
                    "validation": records[self.best_epoch - 1]["validation"],
                }
                reports.append(phase_report)
                if phase_dir:
                    _json(phase_dir / "metrics.json", phase_report)
                for record in records:
                    global_record = {**record, "epoch": offset + record["epoch"]}
                    history.append(global_record)
                    if run_dir:
                        _record_history(run_dir, global_record)
                score = self.stopping.best
                better = (
                    self.select_last
                    or best_score is None
                    or (
                        score < best_score
                        if monitor == "val_loss"
                        else score > best_score
                    )
                )
                if better:
                    best_score, selected_phase = score, phase.name
                    selected_epoch = offset + self.best_epoch
                    selected_stopping = self.stopping
                    selected_state = (
                        self.stopping.best_state_dict
                        if not self.select_last
                        else copy.deepcopy(self.model.state_dict())
                    )
                    if run_dir:
                        checkpoint = torch.load(
                            phase_dir / "best.pt", map_location="cpu", weights_only=True
                        )
                        checkpoint.update(
                            config=asdict(original),
                            phase_epoch=self.best_epoch,
                            epoch=selected_epoch,
                        )
                        with _profile_scope("checkpoint"):
                            torch.save(checkpoint, run_dir / "best.pt")
                any_stopped |= self.stopped_early
            self.model.load_state_dict(selected_state)
            self.stopping = selected_stopping
            self.best_epoch, self.stopped_early = selected_epoch, any_stopped
            self.transfer_report = {
                "phases": reports,
                "selected_phase": selected_phase,
                "selection": monitor if not self.select_last else "last_epoch",
                "epochs_ran": len(history),
            }
            return history
        finally:
            self.config = original

    def predict(self, loader):
        """Probabilités CPU, dans l'ordre du loader ; labels non nécessaires."""
        self.model.eval()
        predictions = []
        with torch.inference_mode():
            for batch in loader:
                batch = move_batch_to_device(batch, self.device)
                inputs = (
                    self.input_adapter(batch)
                    if self.input_adapter
                    else _inputs(batch, getattr(self.config, "mode", "raw"), self.model)
                )
                logits = forward_model(self.model, inputs)
                if getattr(self.config, "task", "de_nde") in BINARY_TASKS:
                    probabilities = logits.softmax(dim=1)
                elif getattr(self.config, "task", "de_nde") == "rr_rh":
                    probabilities = logits.sigmoid()
                else:
                    raise ValueError(f"Tâche inconnue : {self.config.task}")
                predictions.append(probabilities.cpu())
        if not predictions:
            raise ValueError("Aucun exemple dans le DataLoader")
        return torch.cat(predictions)


def _cohort(
    predictions,
    class_names,
    sources,
    task="de_nde",
    thresholds=None,
    candidate_policy=None,
):
    if not predictions:
        return {
            "cohort_id": None,
            "metrics": None,
        }
    ordered = sorted(
        predictions,
        key=lambda p: p["key"],
    )
    targets = [p["label"] for p in ordered]
    probabilities = [p["probabilities"] for p in ordered]
    if task in BINARY_TASKS:
        metrics = classification_metrics(
            targets,
            probabilities,
            class_names,
        )
    elif task == "rr_rh":
        metrics = multilabel_metrics(
            targets,
            probabilities,
            label_names=class_names,
            mask=[p.get("label_mask", [1, 1]) for p in ordered],
            thresholds=thresholds,
        )
    else:
        raise ValueError(f"Tâche inconnue : {task}")
    if task == "rr_rh":
        known = [sum(p.get("label_mask", [1, 1])) for p in ordered]
        metrics["loss"] = (
            float(np.average([p["loss"] for p in ordered], weights=known))
            if sum(known)
            else None
        )
    else:
        metrics["loss"] = float(np.mean([p["loss"] for p in ordered]))
    identity = {
        "task": task,
        "classes": list(class_names),
        **({"candidate_policy": candidate_policy} if task != "de_nde" else {}),
        "samples": [
            (
                p["key"],
                p["cluster_id"],
                p["label"],
                p.get("label_mask"),
                sources[p["key"]],
            )
            for p in ordered
        ],
    }
    return {
        "cohort_id": _fingerprint(identity),
        "metrics": metrics,
    }


def _source_signature(item):
    signature = {}
    for name in ("raw_path", "chandra_path"):
        if item.get(name):
            path = Path(item[name]).resolve()
            stat = path.stat()
            signature[name] = {
                "path": str(path),
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "ctime_ns": stat.st_ctime_ns,
            }
        else:
            signature[name] = None
    return signature


def _write_predictions(
    path,
    predictions,
    class_names,
    task="de_nde",
):
    base_fields = [
        "key",
        "cluster_id",
        "has_chandra",
        "loss",
    ]
    if task in SUBTYPE_TASKS:
        base_fields.append("annotations")
    probability_fields = [f"probability_{name}" for name in class_names]
    if task in BINARY_TASKS:
        fields = base_fields + ["label", "prediction"] + probability_fields
    elif task == "rr_rh":
        label_fields = [f"label_{name}" for name in class_names]
        prediction_fields = [f"prediction_{name}" for name in class_names]
        fields = (
            base_fields
            + label_fields
            + prediction_fields
            + probability_fields
            + [f"known_{name}" for name in class_names]
        )
    else:
        raise ValueError(f"Tâche inconnue : {task}")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
        )
        writer.writeheader()
        for prediction in predictions:
            row = {key: prediction[key] for key in base_fields}
            if task in BINARY_TASKS:
                row["label"] = prediction["label"]
                row["prediction"] = prediction["prediction"]
            elif task == "rr_rh":
                for i, name in enumerate(class_names):
                    row[f"label_{name}"] = prediction["label"][i]
                    row[f"known_{name}"] = prediction.get("label_mask", [1, 1])[i]
                    row[f"prediction_{name}"] = prediction["prediction"][i]
            for i, name in enumerate(class_names):
                row[f"probability_{name}"] = prediction["probabilities"][i]
            writer.writerow(row)


def _unique_cluster_splits(info, splits):
    """Choose one observation per cluster in automatically generated splits."""
    result = []
    for keys in splits:
        chosen = {}
        for key in keys:
            cid = info[key]["cluster_id"]
            if cid not in chosen or (
                info[key].get("chandra_path")
                and not info[chosen[cid]].get("chandra_path")
            ):
                chosen[cid] = key
        result.append(list(chosen.values()))
    return tuple(result)


def run_experiment(
    data_info,
    config,
    output_dir="results/experiments",
    *,
    class_names=CLASS_NAMES,
    splits=None,
    model_factory=None,
    input_adapter=None,
    split_metadata=None,
    use_val=True,
    _cv_execution=None,
):
    """Entraîne un modèle neuf, restaure son meilleur état, puis évalue le test une fois.

    model_factory(config, num_classes) doit renvoyer un nn.Module prenant
    un tenseur [B, 1 ou 3, H, W] et retournant des logits [B, num_classes].
    input_adapter(batch) peut remplacer cette entrée par un tenseur, tuple ou dict.
    Chaque appel crée un répertoire unique et ne remplace aucune expérience.
    """
    from .paths import relocate_tree, resolve_path, resolve_config, project_root

    data_info = relocate_tree(data_info)
    config = type(config)(
        **resolve_config(asdict(config), config_path=project_root() / "runtime.json")
    )
    output_dir = resolve_path(output_dir, role="outputs")
    if not isinstance(use_val, bool):
        raise ValueError("use_val doit être booléen")
    from .io import select_radio_source

    data_info = select_radio_source(
        merge_cluster_labels(data_info),
        config.radio_source,
        config.missing_radio_policy,
    )
    message(f"Produit radio : {config.radio_source}", config.verbose)
    if config.modalities is not None:
        from .io import discover_legacy

        data_info = discover_legacy(
            data_info,
            config.legacy.get("raw_root"),
            config.legacy.get("filename_pattern", "{cluster_id}_legacy.fits"),
        )
    class_names = ("RR", "RH") if config.task == "rr_rh" else tuple(class_names)
    if config.task == "de_nde" and set(class_names) != {"DE", "NDE"}:
        class_names = CLASS_NAMES
    if config.task in SUBTYPE_TASKS:
        positive = "RR" if config.task == "rr_binary" else "RH"
        class_names = ("non_" + positive, positive)
    transfer_splits_report = None
    if (
        _cv_execution is None
        and isinstance(config.transfer, TransferConfig)
        and config.transfer.reuse_splits
    ):
        resolved, transfer_splits_report = resolve_transfer_splits(
            config.transfer.source_experiment,
            data_info,
            task=config.task,
            mode=config.mode,
            candidate_policy=config.candidate_policy,
            allow_subset=config.transfer.allow_subset,
            add_new_clusters=config.transfer.add_new_clusters,
            seed=config.transfer.seed,
        )
        if splits is not None and tuple(map(set, splits)) != tuple(map(set, resolved)):
            raise ValueError("Explicit splits conflict with source transfer splits")
        splits = resolved
    if splits is None:
        splits = split_data_keys(
            data_info,
            mode=(
                config.mode
                if config.task == "rr_rh" and "planck" not in (config.modalities or [])
                else "raw"
            ),
            task=config.task,
            candidate_policy=config.candidate_policy,
            seed=config.seed,
            use_val=use_val,
        )
        splits = _unique_cluster_splits(data_info, splits)
    splits = tuple(list(keys) for keys in splits)
    _validate_splits(
        data_info,
        splits,
        class_names,
        config.task,
        config.candidate_policy,
        allow_empty_validation=True,
        allow_empty_test=_cv_execution is not None and _cv_execution["stage"] == "fold",
    )
    if (
        config.cross_validation is not None
        and config.cross_validation.enabled
        and _cv_execution is None
    ):
        from .cross_validation import run_cross_validation

        return run_cross_validation(
            data_info,
            config,
            output_dir,
            splits=splits,
            class_names=class_names,
            model_factory=model_factory,
            input_adapter=input_adapter,
            split_metadata=split_metadata,
        )
    if not use_val:
        splits = (splits[0] + splits[1], [], splits[2])
    has_validation = bool(splits[1])
    if not has_validation:
        if config.threshold_selection != "fixed":
            raise ValueError("Sans validation, threshold_selection doit être fixed")
        config = replace(config, use_early_stopping=False)
    if _cv_execution is None and isinstance(config.transfer, TransferConfig):
        audit = audit_transfer_splits(
            config.transfer.source_experiment, data_info, splits
        )
        transfer_splits_report = transfer_splits_report or {
            "split_policy": "explicit_or_generated"
        }
        transfer_splits_report["leakage_audit"] = audit
        for warning in audit["warnings"]:
            warnings.warn(warning, UserWarning)
    if (
        config.task in SUBTYPE_TASKS
        and isinstance(config.transfer, ModularTransferConfig)
        and config.transfer.enabled
    ):
        audits = {}
        for name, source in config.transfer.sources.items():
            source_dir = Path(source["checkpoint"]).resolve().parent
            if (source_dir / "splits.json").exists():
                audit = audit_transfer_splits(source_dir, data_info, splits)
                audit["independent_evaluation"] = not audit["warnings"]
            else:
                audit = {
                    "independent_evaluation": False,
                    "warnings": [
                        f"Source {name}: splits.json absent, indépendance de l'évaluation non vérifiable"
                    ],
                }
            for warning in audit["warnings"]:
                warnings.warn(warning, UserWarning)
            audits[name] = audit
        transfer_splits_report = {
            "sources": audits,
            "independent_evaluation": all(
                a["independent_evaluation"] for a in audits.values()
            ),
        }
    base_splits = splits
    if config.modalities is not None and config.missing_modality_policy == "required":
        from .modalities import PATHS, required_modalities

        required = required_modalities(config.modalities, config.mode)
        splits = tuple(
            [k for k in keys if all(data_info[k].get(PATHS[m]) for m in required)]
            for keys in splits
        )
    if config.mode == "pair":
        from .modalities import mode_keys

        splits = tuple(
            mode_keys(data_info, keys, config.mode, config.modalities)
            for keys in splits
        )
    _validate_splits(
        data_info,
        splits,
        class_names,
        config.task,
        config.candidate_policy,
        allow_empty_validation=not has_validation,
        allow_empty_test=_cv_execution is not None and _cv_execution["stage"] == "fold",
    )
    class_counts = compute_task_counts(
        data_info,
        splits[0],
        config.task,
        config.candidate_policy,
    )
    if config.task == "de_nde" and tuple(class_names) == ("NDE", "DE"):
        class_counts.reverse()
    if min(class_counts) == 0:
        raise ValueError(
            "Chaque classe doit être présente dans l'entraînement après filtrage"
        )
    if getattr(config, "task", "de_nde") == "rr_rh":
        n_train = np.asarray(
            [
                task_target(data_info[k], config.task, config.candidate_policy)[1]
                for k in splits[0]
            ]
        ).sum(0)
        if any(count >= total for count, total in zip(class_counts, n_train)):
            raise ValueError(
                "Chaque label doit également avoir " "au moins un exemple négatif"
            )
    run_id = f"{config.name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}"
    run_dir = (
        Path(_cv_execution["run_dir"]) if _cv_execution else Path(output_dir) / run_id
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    _json(run_dir / "status.json", {"status": "running"})
    try:
        if config.model in _list_models_with_scattering() and config.use_mixup:
            print("⚠️  Modèle avec scattering : MixUp désactivé pour cette expérience.")
            config = replace(config, use_mixup=False)
        return _run(
            data_info,
            config,
            run_dir,
            class_names,
            splits,
            base_splits,
            class_counts,
            model_factory or build_model,
            input_adapter,
            split_metadata,
            transfer_splits_report,
            _cv_execution,
        )
    except Exception as error:
        _json(run_dir / "status.json", {"status": "failed", "error": str(error)})
        raise


def _run(
    info,
    config,
    run_dir,
    class_names,
    splits,
    base_splits,
    class_counts,
    factory,
    input_adapter=None,
    split_metadata=None,
    transfer_splits_report=None,
    cv_execution=None,
):
    # Exclude reserved test observations from every data preparation operation.
    reserved_test = list(splits[2]) if not config.evaluate_test else []
    if not config.evaluate_test:
        splits = (splits[0], splits[1], [])
        base_splits = (base_splits[0], base_splits[1], [])
        active = set(splits[0] + splits[1])
        info = {k: v for k, v in info.items() if k in active}
    dataset_options = dict(
        planck=config.planck,
        radio_preprocessing=config.radio_preprocessing,
        matched_resolution=config.matched_resolution,
        matched_records=config.matched_records,
        matched_cache_dir=config.matched_cache_dir,
    )
    from .io import radio_coverage

    _json(
        run_dir / "radio_coverage.json",
        {
            "radio_source": config.radio_source,
            "products": radio_coverage(info),
            "excluded": [],
        },
    )
    started = time.perf_counter()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    from .devices import resolve_device

    device = resolve_device(config.device)
    config = replace(config, device=str(device))

    if config.modalities is not None:
        from .modalities import fit_normalization

        fitting = ClusterDataset(
            info,
            splits[0],
            class_names,
            mode=config.mode,
            size=config.size,
            task=config.task,
            candidate_policy=config.candidate_policy,
            processed_dir=config.processed_dir,
            modalities=config.modalities,
            legacy=config.legacy,
            include_masks=config.include_masks,
            normalization=config.normalization,
            missing_modality_policy=config.missing_modality_policy,
            **dataset_options,
        )
        # Refit per fold; never reuse another fold's bounds during training.
        bounds = fit_normalization(fitting)
        config = replace(config, normalization_bounds=bounds)
        _json(
            run_dir / "normalization.json",
            {
                "train_keys": list(splits[0]),
                "bounds": bounds,
                "radio_source": config.radio_source,
                "normalization": config.normalization,
                "legacy": config.legacy.get("normalization", {}),
            },
        )
        _json(
            run_dir / "modality_exclusions.json",
            {
                name: [k for k in base if k not in set(used)]
                for name, base, used in zip(
                    ("train", "validation", "test"), base_splits, splits
                )
            },
        )
    output_names = tuple(class_names)
    model = factory(
        config,
        len(output_names),
    ).to(device)
    transfer_report = None
    if isinstance(config.transfer, ModularTransferConfig) and config.transfer.enabled:
        try:
            transfer_report = initialize_transfer(model, config.transfer, factory)
            transfer_report["target_radio_source"] = config.radio_source
        except TransferError as error:
            _json(run_dir / "transfer.json", error.report)
            raise
        if transfer_splits_report is not None:
            transfer_report["split_provenance"] = transfer_splits_report
            _json(run_dir / "transfer_splits_report.json", transfer_splits_report)
        _json(run_dir / "transfer.json", transfer_report)
        for entry in transfer_report["mappings"]:
            message(
                f"Transfer {entry['source']}:{entry['from']} -> {entry['to']}: "
                f"{entry['status']} ({entry['reason']})",
                config.verbose,
            )
    elif isinstance(config.transfer, TransferConfig):
        transfer_report = prepare_transfer_source(model, config, factory)
        transfer_report["split_provenance"] = transfer_splits_report
        _json(run_dir / "transfer.json", transfer_report)
        _json(run_dir / "transfer_splits_report.json", transfer_splits_report)

    needs_multiple = any(
        isinstance(layer, nn.modules.batchnorm._BatchNorm) for layer in model.modules()
    )
    zoom = config.augmentation.get("zoom")
    n_variants = variant_count(zoom) if config.augment else 1
    train_count = len(splits[0]) * n_variants
    if needs_multiple and (config.batch_size < 2 or train_count < 2):
        raise ValueError(
            "Un modèle avec BatchNorm requiert batch_size >= 2 et au moins deux exemples train"
        )
    epoch_budget = (
        sum(p.epochs for p in _training_phases(config))
        if _training_phases(config)
        else config.epochs
    )
    message(
        f"\n{config.name} | mode={config.mode}, modèle={config.model}, device={device}, "
        f"seed={config.seed}\n"
        f"Train/validation/test : {'/'.join(str(len(k)) for k in splits)} amas ; "
        f"augmentation={str(n_variants) + ' variantes' if config.augment else 'non'} ; "
        f"{epoch_budget} époques maximum, early stopping={config.monitor} "
        f"(patience={config.patience}, actif={config.use_early_stopping}).\nRésultats : {run_dir}",
        config.verbose,
    )
    preparation = None
    if config.processed_dir is not None and config.modalities is None:
        preparation = prepare_processed(
            info,
            [k for keys in splits for k in keys],
            config.mode,
            config.size,
            config.processed_dir,
            config.verbose,
            warning_log=run_dir / "fits_warnings.log",
        )
        _json(run_dir / "preprocessing.json", preparation)
    scattering_dir = None
    scattering_params = None
    if getattr(model, "uses_precomputed_scattering", False):
        if config.augmentation.get("radio_noise", {}).get("enabled", False):
            raise ValueError("radio_noise incompatible avec le scattering précalculé")
        if config.use_mixup:
            raise ValueError(
                "Le scattering précalculé n'est pas compatible "
                "exactement avec le MixUp d'entrée. "
                "Utiliser use_mixup=False pour DualSSN."
            )
        from .scattering import prepare_scattering

        scattering_params = model.scattering_config
        scattering_dir = Path(config.processed_dir or "processed") / "scattering"
        # Evaluation always reads historical, unzoomed variant zero, even
        # when the training factors omit 1.0 or place it at another index.
        scattering_preparation = {"created": 0, "reused": 0}
        groups = [
            (splits[0], zoom if config.augment else None),
            ([k for keys in splits[1:] for k in keys], None),
        ]
        for keys, split_zoom in groups:
            if not keys:
                continue
            counts = prepare_scattering(
                info,
                keys,
                class_names,
                mode=config.mode,
                size=config.size,
                processed_dir=config.processed_dir,
                scattering_dir=scattering_dir,
                device=device,
                verbose=config.verbose,
                task=config.task,
                candidate_policy=config.candidate_policy,
                zoom=split_zoom,
                **scattering_params,
            )
            for name in scattering_preparation:
                scattering_preparation[name] += counts[name]
        _json(run_dir / "scattering.json", scattering_preparation)

    with _profile_scope("datasets"):
        datasets = [
            ClusterDataset(
                info,
                keys,
                class_names,
                mode=config.mode,
                modalities=config.modalities,
                missing_modality_policy=config.missing_modality_policy,
                legacy=config.legacy,
                include_masks=config.include_masks,
                normalization=config.normalization,
                normalization_bounds=config.normalization_bounds,
                size=config.size,
                augment=config.augment and i == 0,
                zoom=zoom,
                radio_noise=config.augmentation.get("radio_noise"),
                training=i == 0,
                cache=config.cache,
                processed_dir=config.processed_dir,
                scattering_dir=scattering_dir,
                scattering_params=scattering_params,
                task=config.task,
                candidate_policy=config.candidate_policy,
                **dataset_options,
            )
            for i, keys in enumerate(splits)
        ]
    message(f"Exemples par split : {[len(ds) for ds in datasets]}", config.verbose)
    from .training_core import loader_options

    from .samplers import BalancedRRSampler

    loaders = []

    for i, ds in enumerate(datasets):
        generator = torch.Generator().manual_seed(config.seed + i)

        sampler = None

        if i == 0 and config.balanced_rr_sampling:
            if config.task != "rr_binary":
                raise ValueError("Balanced RR sampling requires rr_binary")

            labels = [
                task_target(
                    info[key],
                    config.task,
                    config.candidate_policy,
                    class_names,
                )[0]
                for key in ds.keys
            ]

            sampler = BalancedRRSampler(
                labels,
                n_variants=ds.N_VARIANTS if ds.augment else 1,
                seed=config.seed,
            )
            ## TO BE DELETED
            from collections import Counter

            indices = list(iter(sampler))

            source_indices = [idx // sampler.n_variants for idx in indices]

            counts = Counter(int(labels[idx]) for idx in source_indices)

            print("\n--- Balanced sampler diagnostics ---")
            print("Original class counts:", Counter(labels))
            print("Sampled class counts:", counts)
            print("Samples per epoch:", len(indices))

            assert counts[0] == counts[1]
            assert counts[1] == sum(int(y) == 1 for y in labels)
            ##

        batching = {
            "batch_size": config.batch_size,
            "shuffle": i == 0 and sampler is None,
            "drop_last": (i == 0 and config.drop_last_train and sampler is None),
        }

        if sampler is not None:
            batching["sampler"] = sampler

        if (
            i == 0
            and needs_multiple
            and (not config.drop_last_train or sampler is not None)
        ):
            batching = {
                "batch_sampler": _MergeSingletonBatchSampler(
                    (
                        sampler
                        if sampler is not None
                        else RandomSampler(ds, generator=generator)
                    ),
                    config.batch_size,
                    drop_last=False,
                )
            }

        loaders.append(
            DataLoader(
                ds,
                **batching,
                **loader_options(config, device),
                worker_init_fn=_seed_worker,
                generator=generator,
            )
        )

    trainer = Trainer(
        model,
        config,
        output_names,
        class_counts,
        device=device,
        steps_per_epoch=len(loaders[0]),
        input_adapter=input_adapter,
        n_train=(
            np.asarray(
                [
                    task_target(info[k], config.task, config.candidate_policy)[1]
                    for k in splits[0]
                ]
            ).sum(0)
            if config.task == "rr_rh"
            else len(splits[0])
        ),
    )
    metadata = {
        "schema_version": 2,
        "config": asdict(config),
        "class_names": list(class_names),
        "train_class_counts": dict(zip(class_names, class_counts)),
        "augmentation_summary": {
            "train_variants_per_cluster": n_variants,
            "examples_per_split": dict(
                zip(("train", "validation", "test"), (len(ds) for ds in datasets))
            ),
            "train_batches_per_epoch": len(loaders[0]),
        },
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "model_repr": repr(model),
        "scattering_config": getattr(model, "scattering_config", None),
        "library_source_sha256": _fingerprint(
            {p.name: p.read_text() for p in sorted(Path(__file__).parent.glob("*.py"))}
        ),
        "parameters": sum(p.numel() for p in model.parameters()),
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "torchvision",
                "numpy",
                "astropy",
                "reproject",
                "scikit-learn",
            )
        },
        "normalization": {"percentile_lo": 30, "percentile_hi": 99, "alpha": 10.0},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _json(run_dir / "config.json", metadata)
    split_manifest = {
        name: keys for name, keys in zip(("train", "validation", "test"), splits)
    }
    if not config.evaluate_test:
        split_manifest["reserved_external_test"] = reserved_test
        split_manifest["test_evaluated"] = False
    if split_metadata is not None:
        split_manifest["split_config"] = split_metadata
    split_manifest["base_splits"] = dict(
        zip(("train", "validation", "test"), base_splits)
    )
    split_manifest["samples"] = {
        k: {
            **info[k],
            "labels": sorted(labels_for(info[k])),
            "raw_path": str(Path(info[k]["raw_path"]).resolve()),
            "chandra_path": (
                str(Path(info[k]["chandra_path"]).resolve())
                if info[k].get("chandra_path")
                else None
            ),
        }
        for keys in base_splits
        for k in keys
    }
    sources = {k: _source_signature(info[k]) for keys in base_splits for k in keys}
    split_manifest["source_signatures"] = sources
    from .processed import _identity

    split_manifest["radio_source"] = config.radio_source
    split_manifest["active_radio_signatures"] = {
        k: _identity(info[k], "raw", config.size) for keys in base_splits for k in keys
    }
    if config.modalities is not None:
        split_manifest["optical_source_signatures"] = {
            k: (
                {
                    "path": str(Path(info[k]["legacy_path"]).resolve()),
                    "bytes": Path(info[k]["legacy_path"]).stat().st_size,
                    "mtime_ns": Path(info[k]["legacy_path"]).stat().st_mtime_ns,
                }
                if info[k].get("legacy_path")
                else None
            )
            for keys in base_splits
            for k in keys
        }
    _json(run_dir / "splits.json", split_manifest)
    _json(
        run_dir / "split_distribution.json",
        split_distribution(info, splits, config.task, config.candidate_policy),
    )
    trainer.initialization_report = transfer_report
    profile = _profile_current()
    if profile is not None and profile.benchmark is not None:
        from .benchmark import measure_trainer

        measure_trainer(trainer, loaders, run_dir, profile)
        return run_dir
    fit_options = {}
    if cv_execution:
        fit_options["selection"] = "last_epoch"
        if cv_execution["stage"] == "fold":
            predictions_dir = run_dir / "validation_epochs"
            predictions_dir.mkdir()
            fit_options["epoch_callback"] = lambda record, predictions: _json(
                predictions_dir / f"epoch_{record['epoch']}.json", predictions
            )
    if _training_phases(config):
        history = trainer.fit_transfer(
            loaders[0], loaders[1], run_dir=run_dir, **fit_options
        )
        _json(run_dir / "training_phases.json", trainer.transfer_report)
        if isinstance(config.transfer, TransferConfig):
            transfer_report.update(trainer.transfer_report)
            _json(run_dir / "transfer.json", transfer_report)
    else:
        history = trainer.fit(loaders[0], loaders[1], run_dir=run_dir, **fit_options)
    if cv_execution:
        metadata["execution"] = cv_execution
        _json(run_dir / "config.json", metadata)
        if cv_execution["stage"] == "final":
            checkpoint = torch.load(
                run_dir / "best.pt", map_location="cpu", weights_only=True
            )
            checkpoint["cross_validation"] = cv_execution["cross_validation"]
            checkpoint["split_provenance"] = split_manifest
            with _profile_scope("checkpoint"):
                torch.save(checkpoint, run_dir / "best.pt")
        if not cv_execution["evaluate_test"]:
            _json(
                run_dir / "metrics.json",
                {
                    "schema_version": 2,
                    "run_id": run_dir.name,
                    "config": asdict(config),
                    "class_names": list(class_names),
                    "epochs_ran": len(history),
                    "best_epoch": trainer.best_epoch,
                    "stopped_early": False,
                    "selection": "last_epoch",
                    "monitor_best": None,
                    "validation": history[-1]["validation"],
                    "test": None,
                    "split_counts": dict(
                        zip(("train", "validation", "test"), map(len, splits))
                    ),
                },
            )
            _json(
                run_dir / "status.json",
                {"status": "completed", "test_evaluated": False},
            )
            return run_dir
    stopping = trainer.stopping
    best_epoch, stopped = trainer.best_epoch, trainer.stopped_early
    val_metrics, val_predictions = (
        trainer.evaluate(loaders[1], description="Validation finale")
        if splits[1]
        else (None, [])
    )
    threshold_selection = None
    if config.task == "rr_rh" and splits[1]:
        threshold_selection = select_multilabel_thresholds(
            [p["label"] for p in val_predictions],
            [p["probabilities"] for p in val_predictions],
            target_mask=[p["label_mask"] for p in val_predictions],
            method=config.threshold_selection,
            grid=config.threshold_grid,
            min_precision=config.threshold_min_precision,
            fallback=config.thresholds,
        )
        chosen = threshold_selection["thresholds"]
        config = replace(config, thresholds=chosen)
        trainer.config = config
        validation_loss = val_metrics["loss"]
        val_metrics = multilabel_metrics(
            [p["label"] for p in val_predictions],
            [p["probabilities"] for p in val_predictions],
            target_mask=[p["label_mask"] for p in val_predictions],
            thresholds=chosen,
        )
        val_metrics["loss"] = validation_loss
        for prediction in val_predictions:
            prediction["prediction"] = (
                (
                    np.asarray(prediction["probabilities"])
                    >= np.array(list(chosen.values()))
                )
                .astype(int)
                .tolist()
            )
        _json(run_dir / "thresholds.json", threshold_selection)
        metadata["evaluation"] = threshold_selection
        _json(run_dir / "config.json", metadata)
        checkpoint = torch.load(
            run_dir / "best.pt", map_location="cpu", weights_only=True
        )
        checkpoint["evaluation"] = threshold_selection
        with _profile_scope("checkpoint"):
            torch.save(checkpoint, run_dir / "best.pt")
    if config.task == "rr_rh" and not splits[1]:
        threshold_selection = {
            "method": "fixed",
            "selection_split": None,
            "thresholds": resolve_thresholds(config.thresholds),
            "grid": [],
            "min_precision": None,
            "per_label": {},
        }
        _json(run_dir / "thresholds.json", threshold_selection)
        metadata["evaluation"] = threshold_selection
        _json(run_dir / "config.json", metadata)
        checkpoint = torch.load(
            run_dir / "best.pt", map_location="cpu", weights_only=True
        )
        checkpoint["evaluation"] = threshold_selection
        with _profile_scope("checkpoint"):
            torch.save(checkpoint, run_dir / "best.pt")
    if cv_execution and cv_execution.get("cross_validation", {}).get(
        "threshold_selection"
    ):
        threshold_selection = cv_execution["cross_validation"]["threshold_selection"]
        _json(run_dir / "thresholds.json", threshold_selection)
        metadata["evaluation"] = threshold_selection
        _json(run_dir / "config.json", metadata)
        checkpoint = torch.load(
            run_dir / "best.pt", map_location="cpu", weights_only=True
        )
        checkpoint["evaluation"] = threshold_selection
        with _profile_scope("checkpoint"):
            torch.save(checkpoint, run_dir / "best.pt")
    if cv_execution and cv_execution["stage"] == "final":
        # Reload only after all metadata and selected thresholds have been saved.
        # Keep optimizer tensors on CPU; only model weights need the accelerator.
        checkpoint = torch.load(
            run_dir / "best.pt", map_location="cpu", weights_only=True
        )
        trainer.model.load_state_dict(checkpoint["model_state_dict"])
        del checkpoint
    if not config.evaluate_test:
        _write_predictions(
            run_dir / "validation_predictions.csv",
            val_predictions,
            output_names,
            task=config.task,
        )
        _json(run_dir / "validation_predictions.json", val_predictions)
        _json(run_dir / "validation_metrics.json", val_metrics)
        _json(
            run_dir / "metrics.json",
            dict(
                schema_version=2,
                run_id=run_dir.name,
                config=asdict(config),
                class_names=list(class_names),
                best_epoch=best_epoch,
                epochs_ran=len(history),
                stopped_early=stopped,
                seconds=time.perf_counter() - started,
                validation=val_metrics,
                test=None,
                test_cohorts={},
                test_evaluated=False,
                threshold_selection=threshold_selection,
                annotation_convention="rr_rh_known_mask_when_present",
                split_counts=dict(
                    train=len(splits[0]),
                    validation=len(splits[1]),
                    test=0,
                    reserved_test=len(reserved_test),
                ),
            ),
        )
        _json(run_dir / "status.json", {"status": "completed", "test_evaluated": False})
        return run_dir
    test_metrics, test_predictions = trainer.evaluate(
        loaders[2], description="Test final"
    )
    _write_predictions(
        run_dir / "validation_predictions.csv",
        val_predictions,
        output_names,
        task=config.task,
    )
    _write_predictions(
        run_dir / "test_predictions.csv",
        test_predictions,
        output_names,
        task=config.task,
    )
    _json(run_dir / "validation_predictions.json", val_predictions)
    _json(run_dir / "test_predictions.json", test_predictions)
    results = {
        "schema_version": 2,
        "run_id": run_dir.name,
        "config": asdict(config),
        "class_names": list(class_names),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "stopped_early": stopped,
        "monitor_best": stopping.best,
        "selection": "validation" if splits[1] else "last_epoch",
        "seconds": time.perf_counter() - started,
        "preprocessing": preparation,
        "split_counts": dict(zip(("train", "validation", "test"), map(len, splits))),
        "validation": val_metrics,
        "test": test_metrics,
        **(
            {
                "threshold_selection": threshold_selection,
                "annotation_convention": "unannotated_negative",
            }
            if config.task == "rr_rh"
            else {}
        ),
        "test_cohorts": {
            "all": _cohort(
                test_predictions,
                output_names,
                sources,
                task=config.task,
                thresholds=config.thresholds,
                candidate_policy=config.candidate_policy,
            ),
            "paired": _cohort(
                [p for p in test_predictions if p["has_chandra"]],
                output_names,
                sources,
                task=config.task,
                thresholds=config.thresholds,
                candidate_policy=config.candidate_policy,
            ),
            "raw_only": _cohort(
                [p for p in test_predictions if not p["has_chandra"]],
                output_names,
                sources,
                task=config.task,
                thresholds=config.thresholds,
                candidate_policy=config.candidate_policy,
            ),
        },
    }
    if isinstance(config.transfer, TransferConfig) and cv_execution is None:
        audit = transfer_splits_report["leakage_audit"]
        historical = set().union(*map(set, audit["source_cluster_ids"].values()))
        cohorts = {
            "historical": [
                p for p in test_predictions if str(p["cluster_id"]) in historical
            ],
            "new_candidates": [
                p
                for p in test_predictions
                if str(p["cluster_id"]) not in historical
                and labels_for(info[p["key"]]) & {"cRR", "cRH"}
            ],
            "diffuse_emission": [
                p
                for p in test_predictions
                if labels_for(info[p["key"]]) & {"DE", "RR", "RH", "cRR", "cRH"}
            ],
        }
        for name, predictions in cohorts.items():
            results["test_cohorts"][name] = _cohort(
                predictions,
                output_names,
                sources,
                task=config.task,
                thresholds=config.thresholds,
                candidate_policy=config.candidate_policy,
            )
    if transfer_report is not None:
        results["transfer"] = transfer_report
    if config.task in SUBTYPE_TASKS and transfer_splits_report is not None:
        results["independent_evaluation"] = transfer_splits_report[
            "independent_evaluation"
        ]
    _json(run_dir / "metrics.json", results)
    _json(run_dir / "status.json", {"status": "completed"})
    message(
        f"Terminé : test loss={test_metrics['loss']:.4f}, "
        f"F1 macro={test_metrics['macro_f1']:.3f}, accuracy={test_metrics['accuracy']} "
        f"| {results['seconds']:.1f} s\nFichiers : {run_dir}",
        config.verbose,
    )
    return run_dir


def run_experiments(
    data_info,
    configs,
    output_dir="results/experiments",
    *,
    class_names=CLASS_NAMES,
    splits=None,
    split_seed=42,
    test_size=0.2,
    val_size=0.2,
    use_val=True,
    n_folds=None,
    fold_index=0,
    model_factory=None,
    input_adapter=None,
):
    """Suite séquentielle partageant les splits, indépendamment des graines modèle."""
    if not isinstance(use_val, bool):
        raise ValueError("use_val doit être booléen")
    if not 0 <= val_size < 1:
        raise ValueError("val_size doit être dans [0, 1[")
    use_val = use_val and val_size > 0
    configs = list(configs)
    if not configs:
        raise ValueError("Au moins une configuration d'expérience requise")
    supplied_splits = splits
    split_cache = {}
    runs = []
    for index, config in enumerate(configs, 1):
        if isinstance(config.transfer, TransferConfig) and config.transfer.reuse_splits:
            message(f"\nExpérience {index}/{len(configs)}", config.verbose)
            runs.append(
                run_experiment(
                    data_info,
                    config,
                    output_dir,
                    class_names=class_names,
                    splits=supplied_splits,
                    use_val=use_val,
                    model_factory=model_factory,
                    input_adapter=input_adapter,
                )
            )
            continue
        split_mode = (
            "pair" if config.task == "rr_rh" and config.mode == "pair" else "raw"
        )
        split_key = (config.task, config.candidate_policy, split_mode)
        if supplied_splits is None and split_key not in split_cache:
            split_cache[split_key] = split_data_keys(
                data_info,
                mode=split_mode,
                seed=split_seed,
                task=config.task,
                candidate_policy=config.candidate_policy,
                test_size=test_size,
                val_size=val_size,
                use_val=use_val,
                n_folds=n_folds,
                fold_index=fold_index,
            )
            split_cache[split_key] = _unique_cluster_splits(
                data_info, split_cache[split_key]
            )
        splits = (
            supplied_splits if supplied_splits is not None else split_cache[split_key]
        )
        message(f"\nExpérience {index}/{len(configs)}", config.verbose)
        runs.append(
            run_experiment(
                data_info,
                config,
                output_dir,
                class_names=class_names,
                splits=splits,
                use_val=use_val,
                model_factory=model_factory,
                input_adapter=input_adapter,
                split_metadata=(
                    {
                        "split_seed": split_seed,
                        "n_folds": n_folds,
                        "fold_index": fold_index,
                        "val_size": val_size if use_val else 0,
                        "use_val": use_val,
                        "test_size": test_size,
                    }
                    if supplied_splits is None
                    else None
                ),
            )
        )
    return runs


def compare_experiments(run_dirs, output_path=None, cohort="paired"):
    """Table de comparaison ; refuse les cohortes ou classes de test différentes."""
    if cohort not in {"all", "paired", "raw_only"}:
        raise ValueError("Cohorte attendue : all, paired ou raw_only")
    rows, cohort_id = [], None
    run_dirs = list(run_dirs)
    tasks = [
        json.loads((Path(d) / "metrics.json").read_text())
        .get("config", {})
        .get("task", "de_nde")
        for d in run_dirs
    ]
    canonical_cohort_id = None
    if tasks and all(task == "rr_rh" for task in tasks):
        from .multilabel_analysis import load_run, assert_comparable

        canonical_cohort_id = assert_comparable(
            [load_run(d) for d in run_dirs], cohort=cohort
        )
    for directory in run_dirs:
        result = json.loads((Path(directory) / "metrics.json").read_text())
        selected = result["test_cohorts"][cohort]
        if canonical_cohort_id is not None:
            selected = {**selected, "cohort_id": canonical_cohort_id}
        if selected["cohort_id"] is None:
            raise ValueError(f"Cohorte vide pour {directory}")
        if cohort_id is not None and cohort_id != selected["cohort_id"]:
            raise ValueError(
                "Cohortes de test différentes : comparaison directe refusée"
            )
        cohort_id = selected["cohort_id"]
        row = {
            "run_id": result["run_id"],
            "name": result["config"]["name"],
            "mode": result["config"]["mode"],
            "radio_source": result["config"].get("radio_source", "RAW"),
            "model": result["config"]["model"],
            "modalities": "+".join(result["config"].get("modalities") or []),
            "seed": result["config"]["seed"],
            "best_epoch": result["best_epoch"],
            "seconds": result["seconds"],
            "cohort": cohort,
            "cohort_id": cohort_id,
        }
        row.update(
            {
                k: v
                for k, v in selected["metrics"].items()
                if not isinstance(v, (dict, list))
            }
        )
        if result["config"].get("task", "de_nde") == "rr_rh":
            per_label = selected["metrics"]["per_label"]
            for label_name, label_metrics in per_label.items():
                for metric_name, value in label_metrics.items():
                    if not isinstance(value, (dict, list)):
                        row[f"{label_name}_{metric_name}"] = value
        if result["config"].get("task", "de_nde") == "rr_rh":
            row["candidate_policy"] = result["config"].get(
                "candidate_policy", "unknown"
            )
            row["threshold_selection"] = result.get("threshold_selection", {}).get(
                "method", "fixed"
            )
            for name, cutoff in resolve_thresholds(
                result["config"].get("thresholds")
            ).items():
                row[f"threshold_{name}"] = cutoff
        rows.append(row)
    if not rows:
        raise ValueError("Au moins une expérience requise")
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
            )
            writer.writeheader()
            writer.writerows(rows)
    return rows
