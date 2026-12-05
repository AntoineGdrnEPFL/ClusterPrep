"""Integrate visible simulated RR with the existing real nRR development protocol."""

import argparse
from pathlib import Path

from .rr_simulated import (
    read_json,
    write_json,
    digest,
    checksum,
    load_config,
    audit_fold,
)
from .generate_simulated_rr import generate

PARTITIONS = ("train", "validation", "test")


def load_settings(path):
    from .paths import resolve_path

    path = resolve_path(path)
    settings = read_json(path)
    from .paths import resolve_config

    return resolve_config(settings, config_path=path, relative="config")


def audit_mixed(outer, fold):
    real_groups, halo_groups = [], []
    for partition in PARTITIONS:
        keys = fold[partition]
        groups = fold["halo_" + partition]
        if (
            not keys
            or len(keys) != len(set(keys))
            or (
                not groups
                and not (
                    partition == "test"
                    and outer.get("simulation_selection") == "random_weak_positive"
                )
            )
            or len(groups) != len(set(groups))
        ):
            raise ValueError("Empty or duplicated mixed partition")
        real_groups.append({outer["real_samples"][k]["cluster_id"] for k in keys})
        if len(real_groups[-1]) != len(keys):
            raise ValueError("Real aliases duplicated")
        halo_groups.append(set(groups))
    for groups in (real_groups, halo_groups):
        if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Mixed split leakage")
    if set.union(*halo_groups) != {h["group_id"] for h in outer["halos"]}:
        raise ValueError("Incomplete simulation groups")
    hybrid = outer.get("development_policy") == "real_and_simulated_rr"
    permitted = {k for k in fold["train"] if outer["real_samples"][k]["rr_target"] == 0}
    if not permitted or set(fold["reference_pool"]) != permitted:
        raise ValueError(
            "Instrumental references must be exactly the real nRR training pool"
        )
    if hybrid:
        if fold["halo_test"]:
            raise ValueError("Hybrid protocol requires a real-only test")
        for partition in PARTITIONS:
            if {outer["real_samples"][k]["rr_target"] for k in fold[partition]} != {
                0,
                1,
            }:
                raise ValueError(
                    "Hybrid protocol requires real RR and nRR in every partition"
                )
    elif any(
        outer["real_samples"][k]["rr_target"] != 0
        for p in ("train", "validation")
        for k in fold[p]
    ):
        raise ValueError("Historical protocol reserves real RR for test")


def prepare(settings):
    from .paths import resolve_path

    random_selection = "random_selection" in settings
    if random_selection:
        from .random_rr_selection import select

        settings["visible_registry"] = str(
            Path(settings["output_dir"]) / "random_registry.json"
        )
        registry = select(
            load_config(settings["base_config"]),
            settings["random_selection"],
            settings["visible_registry"],
        )
    else:
        registry = read_json(settings["visible_registry"])
    if (
        digest({k: v for k, v in registry.items() if k != "fingerprint"})
        != registry["fingerprint"]
    ):
        raise ValueError("Visible registry fingerprint changed")
    index = settings["fold"]
    simulated = registry["folds"][index]
    if simulated["fold"] != index:
        raise ValueError("Wrong simulation fold")
    config = load_config(settings["base_config"])
    if settings.get("real_registry"):
        real = read_json(settings["real_registry"])
        if (
            digest({k: v for k, v in real.items() if k != "fingerprint"})
            != real["fingerprint"]
            or real.get("protocol") != "real_rr_nrr_only"
        ):
            raise ValueError("Invalid frozen real RR/nRR registry")
        if real["preprocessing"] != config["cnn_preprocessing"]:
            raise ValueError("Hybrid and real-only preprocessing must agree")
        if len(registry["folds"]) != real["n_folds"]:
            raise ValueError("Real and simulated fold counts differ")
        if simulated["test"] or simulated["groups"]["test"]:
            raise ValueError("Hybrid protocol cannot include simulated test samples")
        real_fold = dict(real["folds"][index])
        real_fold["reference_pool"] = [
            k for k in real_fold["train"] if real["samples"][k]["rr_target"] == 0
        ]
        original = dict(
            version=1,
            seed=real["seed"],
            n_folds=real["n_folds"],
            real_samples=real["samples"],
            real_registry_fingerprint=real["fingerprint"],
            development_policy="real_and_simulated_rr",
        )
    else:
        real_root = Path(settings["real_split_dir"])
        original = read_json(real_root / "outer_split.json")
        real_fold = read_json(real_root / f"fold_{index}.json")
        audit_fold(original, real_fold)
    if config["seed"] != original["seed"]:
        raise ValueError("Seed differs from saved real split configuration")
    rows = registry["samples"]
    expected_ids = {r["sample_id"] for r in rows}
    sets = [set(simulated[p]) for p in PARTITIONS]
    if set.union(*sets) != expected_ids or any(
        sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))
    ):
        raise ValueError("Visible registry projections overlap or are incomplete")
    halos = {}
    snapshots = {s["id"]: s for s in config["snapshots"]}
    hashes = {s: checksum(info["path"]) for s, info in snapshots.items()}
    for row in rows:
        snap = snapshots[row["snapshot"]]
        if (
            row["label"] != 1
            or row["annotation"]
            != ("Assumed RR positive" if random_selection else "Visible RR")
            or resolve_path(row["hdf5_path"]) != resolve_path(snap["path"])
            or row["source_sha256"] != hashes[row["snapshot"]]
            or row["redshift"] != snap["redshift"]
        ):
            raise ValueError(
                "Selected projection provenance differs from observation config"
            )
        partition = next(p for p in PARTITIONS if row["sample_id"] in simulated[p])
        if row["group_id"] not in simulated["groups"][partition]:
            raise ValueError("Projection assigned outside its halo group")
        halos[(row["snapshot"], row["halo_id"])] = dict(
            snapshot=row["snapshot"],
            halo_id=row["halo_id"],
            group_id=row["group_id"],
            source_sha256=row["source_sha256"],
        )
    outer = {
        **original,
        "snapshots": config["snapshots"],
        "halos": list(halos.values()),
        "halo_identity": "shared_halo_id",
        "visible_registry_fingerprint": registry["fingerprint"],
    }
    if random_selection:
        outer["simulation_selection"] = "random_weak_positive"
    fold = {**real_fold, **{"halo_" + p: simulated["groups"][p] for p in PARTITIONS}}
    audit_mixed(outer, fold)
    config.update(
        output_dir=settings["output_dir"],
        visible_only=True,
        projection_visibility={
            f"{r['snapshot']}/{r['halo_id']}/{r['projection']}": "visible" for r in rows
        },
        training=settings["training"],
    )
    if random_selection:
        config["label_assumption"] = (
            "All randomly selected simulated projections are assumed RR positives; visibility is not verified"
        )
    from .generate_simulated_rr import EXECUTION_KEYS
    execution = {k: v for k, v in settings.get("generation", {}).items() if k in EXECUTION_KEYS}
    config["generation"] = {
        **config["generation"],
        **execution,
        "realizations": 1,
        "galleries": False,
    }
    config["experiments"] = {"A": dict(threshold=0.3, amplitude=1.0)}
    root = Path(settings["output_dir"]) / "A" / f"fold_{index}"
    write_json(
        root / "mixed_splits.json",
        dict(outer=outer, fold=fold, selected_ids=sorted(expected_ids)),
        immutable=True,
    )
    return config, outer, fold


def load_dataset(config, outer, fold):
    """Adapt verified FITS to ClusterDataset without a second data/training stack."""
    audit_mixed(outer, fold)
    root = Path(config["output_dir"]) / "A" / f"fold_{fold['fold']}"
    manifest = read_json(root / "manifest.json")
    generation = read_json(root / "generation.json")
    if (
        generation["outer"] != outer
        or generation["fold"] != fold
        or manifest["fingerprint"] != generation["fingerprint"]
        or digest({k: v for k, v in generation.items() if k != "fingerprint"})
        != generation["fingerprint"]
    ):
        raise ValueError("Generated manifest disagrees with mixed splits")
    info = {
        k: {
            **v,
            "chandra_path": None,
            "radio_full_field": True,
            "rr_study": config["cnn_preprocessing"],
        }
        for k, v in outer["real_samples"].items()
    }
    splits = [list(fold[p]) for p in PARTITIONS]
    # Preserve test isolation: check real test pixels only on explicit evaluation.
    for key in splits[0] + splits[1]:
        if checksum(info[key]["raw_path"]) != info[key]["hash"]:
            raise ValueError("Real development input changed")
    expected = {
        key.replace("/", "_") + "_aug000"
        for key, value in config["projection_visibility"].items()
        if value == "visible"
    }
    seen = set()
    halo_groups = {(h["snapshot"], h["halo_id"]): h["group_id"] for h in outer["halos"]}
    for row in manifest["samples"]:
        key, partition = row["sample_id"], row["split"]
        if (
            key in seen
            or key in info
            or key not in expected
            or partition not in PARTITIONS
        ):
            raise ValueError("Unexpected/duplicate simulation")
        reference = row["reference_lotss_id"]
        if (
            row["label"] != 1
            or row["fold"] != fold["fold"]
            or row["fingerprint"] != manifest["fingerprint"]
            or halo_groups.get((row["snapshot"], row["halo_id"])) != row["group_id"]
            or row["group_id"] not in fold["halo_" + partition]
            or reference not in fold["reference_pool"]
            or row["reference_lotss_path"]
            != outer["real_samples"][reference]["raw_path"]
        ):
            raise ValueError("Simulation group, reference or label leakage")
        if checksum(row["output_fits_path"]) != row["output_sha256"]:
            raise ValueError("Generated FITS changed")
        seen.add(key)
        info[key] = dict(
            cluster_id=key,
            raw_path=row["output_fits_path"],
            hash=row["output_sha256"],
            labels=["RR"],
            simulation_group_id=row["group_id"],
            chandra_path=None,
            radio_full_field=True,
            rr_study=config["cnn_preprocessing"],
        )
        splits[PARTITIONS.index(partition)].append(key)
    if seen != expected:
        raise ValueError("Missing selected visible simulations")
    return info, splits, manifest


def run(settings, *, prepare_only=False, generate_only=False, evaluate_test=False):
    config, outer, fold = prepare(settings)
    if prepare_only:
        return {
            p: dict(real=len(fold[p]), simulated_groups=len(fold["halo_" + p]))
            for p in PARTITIONS
        }
    generate(config, settings["fold"], split_bundle=(outer, fold))
    if generate_only:
        return config["output_dir"]
    from .training import ExperimentConfig, run_experiment

    info, splits, manifest = load_dataset(config, outer, fold)
    options = dict(settings["training"])
    if (
        options.get("modalities") != ["radio"]
        or options.get("mode") != "raw"
        or options.get("model") != "dual_encoder_cnn"
    ):
        raise ValueError("This adapter requires radio-only DualEncoderCNN")
    if (
        options.get("processed_dir") is not None
        or options.get("normalization")
        or options.get("normalization_bounds")
    ):
        raise ValueError(
            "Use shared RR study normalization without external processed cache"
        )
    if options.get("cross_validation") or options.get("transfer"):
        raise ValueError(
            "Explicit mixed folds cannot be replaced by internal CV/transfer"
        )
    cfg = ExperimentConfig(
        **{
            **options,
            "task": "rr_binary",
            "candidate_policy": "ignore",
            "evaluate_test": evaluate_test,
        }
    )
    if evaluate_test:
        for key in splits[2]:
            if checksum(info[key]["raw_path"]) != info[key]["hash"]:
                raise ValueError("Test input changed")
    root = Path(config["output_dir"]) / "A" / f"fold_{fold['fold']}" / "training"
    result = run_experiment(
        info,
        cfg,
        root,
        splits=splits,
        split_metadata=dict(
            visible_registry=settings["visible_registry"],
            manifest_fingerprint=manifest["fingerprint"],
            protocol=(
                "real RR + simulated RR + real nRR development; real-only test"
                if settings.get("real_registry")
                else (
                    "random simulated RR + real nRR development; real-only test"
                    if "random_selection" in settings
                    else "simulated visible RR + real nRR development; mixed real/simulated test"
                )
            ),
            test_domains="Report real and simulated test domains separately for scientific interpretation",
        ),
    )
    from .train_simulated_rr import aggregate_predictions, metrics

    for partition in ("validation", "test") if evaluate_test else ("validation",):
        predictions = read_json(result / f"{partition}_predictions.json")
        report = {}
        for domain in ("real", "simulated"):
            selected = [
                p
                for p in predictions
                if ("simulation_group_id" in info[p["key"]]) == (domain == "simulated")
            ]
            if selected:
                report[domain] = metrics(aggregate_predictions(selected, info), 0.5)
        write_json(
            result / f"{partition}_domain_metrics.json",
            dict(
                threshold=0.5,
                aggregation="Mean probability per real cluster or conservative simulated halo group",
                domains=report,
            ),
        )
    if settings.get("cleanup_simulated_fits", False):
        fits_dir = root.parent / "fits"

        if fits_dir.is_dir():
            files = list(fits_dir.glob("*.fits"))
            total_bytes = sum(p.stat().st_size for p in files)

            for path in files:
                path.unlink()

            print(
                f"Deleted {len(files)} simulated FITS. "
                f"Freed {total_bytes / 1e9:.2f} GB.",
                flush=True,
            )
    return result


def evaluate_real(run_directory, *, device="cpu", output=None):
    """Evaluate the frozen checkpoint on its saved, held-out real observations only."""
    import torch
    from torch.utils.data import DataLoader
    from .training import ExperimentConfig, Trainer
    from .models import build_model
    from .dataset import ClusterDataset
    from .train_simulated_rr import aggregate_predictions, metrics
    from .paths import resolve_path

    root = resolve_path(run_directory)
    saved = read_json(root / "splits.json")
    metadata = read_json(root / "config.json")
    info = dict(saved["samples"])
    reserved = saved.get("reserved_external_test", saved["test"])
    # The trainer deliberately omits reserved test samples from its active registry.
    split_config = saved.get("split_config", {})
    if split_config.get("real_registry"):
        from .train_real_rr import saved_fold

        registry, fold = saved_fold(split_config)
        keys = fold["test"]
        info.update({k: registry["samples"][k] for k in keys})
    else:
        generation = read_json(root.parent.parent / "generation.json")
        if digest(
            {k: v for k, v in generation.items() if k != "fingerprint"}
        ) != generation["fingerprint"] or generation["fingerprint"] != saved.get(
            "split_config", {}
        ).get(
            "manifest_fingerprint"
        ):
            raise ValueError("Saved run and generation provenance disagree")
        keys = generation["fold"]["test"]
    if not set(keys) <= set(reserved):
        raise ValueError("Real test differs from the run reserved partition")
    if not split_config.get("real_registry"):
        for key in keys:
            info[key] = {
                **generation["outer"]["real_samples"][key],
                "chandra_path": None,
                "radio_full_field": True,
                "rr_study": generation["cnn_preprocessing"],
            }
    if not keys or not (
        split_config.get("visible_registry") or split_config.get("real_registry")
    ):
        raise ValueError("Expected an RR training run with a held-out real test")
    development = {
        info[k]["cluster_id"] for p in ("train", "validation") for k in saved[p]
    }
    if any(info[k]["cluster_id"] in development for k in keys):
        raise ValueError("Real test overlaps development clusters")
    for key in keys:
        if checksum(info[key]["raw_path"]) != info[key]["hash"]:
            raise ValueError(f"Real test input changed: {key}")
    checkpoint = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["config"] != metadata["config"]:
        raise ValueError("Checkpoint and saved training configuration disagree")
    from .devices import resolve_device

    device = str(resolve_device(device))
    options = {
        **checkpoint["config"],
        "use_compile": False,
        "use_scheduler": False,
        "device": device,
    }
    cfg = ExperimentConfig(**options)
    names = metadata["class_names"]
    if cfg.task != "rr_binary" or cfg.modalities != ["radio"] or names[-1] != "RR":
        raise ValueError("Expected a radio-only binary RR checkpoint")
    model = build_model(cfg, len(names))
    model.load_state_dict(checkpoint["model_state_dict"])
    trainer = Trainer(
        model,
        cfg,
        names,
        [metadata["train_class_counts"][n] for n in names],
        device=device,
        steps_per_epoch=1,
        n_train=len(saved["train"]),
    )
    dataset = ClusterDataset(
        info,
        keys,
        names,
        size=cfg.size,
        mode="raw",
        task=cfg.task,
        candidate_policy=cfg.candidate_policy,
        processed_dir=None,
        augment=False,
        modalities=["radio"],
        missing_modality_policy="required",
        include_masks=False,
    )
    _, predictions = trainer.evaluate(DataLoader(dataset, batch_size=cfg.batch_size))
    grouped = aggregate_predictions(predictions, info)
    report = dict(
        domain="held-out real observations only",
        checkpoint_sha256=checksum(root / "best.pt"),
        splits_sha256=checksum(root / "splits.json"),
        threshold=0.5,
        threshold_source="Fixed before test; no fitting on test observations",
        metrics=metrics(grouped, 0.5),
        predictions=predictions,
        grouped_predictions=grouped,
    )
    destination = (
        resolve_path(output)
        if output is not None
        else root / "real_test_evaluation.json"
    )
    write_json(destination, report)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--generate-only", action="store_true")
    modes.add_argument(
        "--evaluate-real",
        metavar="RUN_DIRECTORY",
        help="Evaluate saved best.pt on held-out real data only; no training",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Also evaluate test after training; default keeps test unused",
    )
    parser.add_argument("--device")
    parser.add_argument("--evaluation-output")
    args = parser.parse_args()
    if args.evaluate_real:
        if args.evaluate_test or args.config:
            parser.error(
                "--evaluate-real uses the saved run; omit --config and --evaluate-test"
            )
        print(
            evaluate_real(
                args.evaluate_real,
                device=args.device or "cpu",
                output=args.evaluation_output,
            )
        )
        return
    if not args.config:
        parser.error("--config is required for training/preparation")
    settings = load_settings(args.config)
    if args.device:
        settings["training"]["device"] = args.device
    print(
        run(
            settings,
            prepare_only=args.prepare_only,
            generate_only=args.generate_only,
            evaluate_test=args.evaluate_test,
        )
    )


if __name__ == "__main__":
    main()
