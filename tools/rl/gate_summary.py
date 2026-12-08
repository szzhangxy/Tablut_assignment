"""Merge the stage-0 referee cross-check shards into one gate report.

Every shard must exist, contain the expected number of games and report
``all_consistent``.  The gate passes only if the totals add up to the requested
game count and no shard recorded an exception (a shard that crashes writes no
JSON, which is exactly how a divergence surfaces here).
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter

from .paths import OUT_ROOT

DEFAULT_GLOB = str(OUT_ROOT / 'gate' / 'gate-shard-*.json')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--glob', default=DEFAULT_GLOB)
    ap.add_argument('--expect-games', type=int, default=2000)
    ap.add_argument('--report', default=str(OUT_ROOT / 'gate' / 'gate-report.json'))
    args = ap.parse_args(argv)

    paths = sorted(glob.glob(args.glob))
    if not paths:
        print('no shard reports found for %s' % args.glob)
        return 2

    games = []
    errors = []
    per_shard = []
    for path in paths:
        with open(path, encoding='utf-8') as fh:
            payload = json.load(fh)
        summary = payload.get('summary', {})
        rows = payload.get('games', [])
        per_shard.append({
            'file': os.path.basename(path),
            'games': summary.get('games'),
            'half_moves': summary.get('half_moves_checked'),
            'elapsed_sec': summary.get('elapsed_sec'),
            'all_consistent': summary.get('all_consistent'),
            'results': summary.get('results'),
        })
        if not summary.get('all_consistent'):
            errors.append(os.path.basename(path))
        if summary.get('games') != len(rows):
            errors.append(os.path.basename(path) + ': game count mismatch')
        games.extend(rows)

    plies = sum(g['plies'] for g in games)
    results = Counter(str(g['result']) for g in games)
    reasons = Counter(str(g['reason']) for g in games)
    ok = (not errors) and len(games) == args.expect_games

    report = {
        'gate': 'stage-0 referee cross-check',
        'passed': bool(ok),
        'games': len(games),
        'expected_games': args.expect_games,
        'half_moves_checked': plies,
        'avg_plies': round(plies / float(len(games)), 2) if games else 0,
        'results': dict(results),
        'end_reasons': dict(reasons),
        'consistent': not errors,
        'errors': errors,
        'shards': per_shard,
        'engine_id': per_shard and None,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print('report -> %s' % args.report)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
