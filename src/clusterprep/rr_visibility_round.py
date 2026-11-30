"""Create a separate, reproducible visibility review round excluding prior inventories."""
import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path

from .rr_simulated import checksum, load_config, read_json, write_json
from .rr_visibility import inventory, read_csv, run


def select_new(candidates, excluded, count):
    """Balance snapshot-qualified records without changing within-snapshot random order."""
    pools = defaultdict(deque)
    seen = set()
    for row in candidates:
        key = (row['snapshot'], row['halo_id'])
        if key not in excluded and key not in seen:
            pools[row['snapshot']].append(row)
            seen.add(key)
    result = []
    while pools and len(result) < count:
        for snapshot in sorted(list(pools)):
            result.append(pools[snapshot].popleft())
            if not pools[snapshot]:
                del pools[snapshot]
            if len(result) == count:
                break
    return result


def prepare(config_path, source, output, excluded_inventories, count=100, seed=42):
    if count < 1:
        raise ValueError('Positive halo count required')
    root = Path(output).resolve()
    excluded = set()
    references = []
    for path in excluded_inventories:
        path = Path(path).resolve()
        rows = read_csv(path)
        excluded.update((r['snapshot'], r['halo_id']) for r in rows)
        references.append(dict(path=str(path), sha256=checksum(path)))
    if not references:
        raise ValueError('At least one previous inventory is required')
    config = load_config(config_path)
    policy = dict(version=1, source=str(Path(source).resolve()), base_config_sha256=checksum(config_path),
                  excluded_inventories=references, excluded_records=[list(k) for k in sorted(excluded)],
                  count=count, seed=seed, sampling_code_sha256=checksum(__file__),
                  identity_policy='snapshot-qualified records; physical cross-snapshot identity unverified')
    if (root/'round_selection.json').exists():
        saved = read_json(root/'round_selection.json')
        if saved['policy'] != policy or checksum(root/'inventory.json') != saved['inventory_sha256']:
            raise ValueError('Round inputs or saved inventory changed; use a new output directory')
        selected = read_json(root/'inventory.json')['selected']
    else:
        if (root/'config.json').exists() or (root/'inventory.json').exists():
            raise ValueError('Output already belongs to another run')
        # The original sampler gives equal prefixes of per-snapshot permutations.
        # Oversampling by the largest exclusion count per snapshot ensures enough
        # unseen records in every snapshot, subject to actual available maps.
        excluded_counts = Counter(s for s, _ in excluded)
        n_snapshots = len(config['snapshots'])
        prefix_count = count + n_snapshots * (max(excluded_counts.values(), default=0) + 1)
        candidates, discovered, invalid = inventory(source, config, prefix_count, seed)
        selected = select_new(candidates, excluded, count)
        if len(selected) != count:
            raise ValueError(f'Only {len(selected)} eligible unseen records for requested {count}')
        write_json(root/'inventory.json', dict(selected=selected, discovered=discovered, exclusions=invalid), immutable=True)
        write_json(root/'round_selection.json', dict(policy=policy, inventory_sha256=checksum(root/'inventory.json')), immutable=True)
    if len({(r['snapshot'], r['halo_id']) for r in selected}) != count:
        raise ValueError('Saved inventory has duplicate or missing records')
    if {(r['snapshot'], r['halo_id']) for r in selected} & excluded:
        raise ValueError('Saved inventory overlaps a previous round')
    config['visibility_round'] = read_json(root/'round_selection.json')
    config['output_dir'] = str(root)
    write_json(root/'input_config.json', config, immutable=True)
    return root/'input_config.json'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--exclude-inventory', action='append', required=True)
    p.add_argument('--count', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    prepared = prepare(args.config, args.source, args.output, args.exclude_inventory, args.count, args.seed)
    summary = run(prepared, args.source, args.output, args.count, args.seed, args.fold, args.limit)
    print(f"Processed {summary['processed']} projections; complete={summary['complete']}")


if __name__ == '__main__':
    main()
