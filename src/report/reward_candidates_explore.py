"""Train-only descriptive exploration; not a production reward or a training experiment."""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.config import ROOT, load_config
from ..data.temporal import load_sequences
from ..data.temporal_split import temporal_split_dir
from .final_metrics import _table

CANDIDATES = ('relative_clipped', 'symmetric_ratio')
GROUPS = ('niche', 'middle', 'mainstream')


def penalty(popularity, median, kind):
    """Costs in [0,1]; invalid user reference falls back to B and is counted separately."""
    p, m = np.broadcast_arrays(np.asarray(popularity, float), np.asarray(median, float))
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('item popularity must be finite and nonnegative')
    valid = np.isfinite(m) & (m > 0)
    out = np.zeros(p.shape, dtype=float)
    if kind == 'relative_clipped':
        out[valid] = np.minimum(np.abs(p[valid] / m[valid] - 1), 1)
    elif kind == 'symmetric_ratio':
        out[valid] = np.abs(p[valid] - m[valid]) / (p[valid] + m[valid])
    else:
        raise ValueError(kind)
    return out, valid


def immediate_reward(base, cost, alpha):
    b, c = np.broadcast_arrays(np.asarray(base, float), np.asarray(cost, float))
    if not np.isfinite(alpha) or alpha < 0 or not np.isfinite(b).all() or not np.isfinite(c).all():
        raise ValueError('nonfinite input or invalid alpha')
    if ((c < 0) | (c > 1)).any():
        raise ValueError('cost outside [0,1]')
    return b - alpha * c


def matched_alpha(base, cost, relative_attenuation):
    """Match E[(B-r)/B] on train; no clipping or silent positivity adjustment."""
    b, c = np.broadcast_arrays(np.asarray(base, float), np.asarray(cost, float))
    if not np.isfinite(b).all() or (b <= 0).any() or not np.isfinite(c).all() or ((c < 0) | (c > 1)).any():
        raise ValueError('invalid calibration data')
    if not np.isfinite(relative_attenuation) or not 0 <= relative_attenuation < 1:
        raise ValueError('invalid attenuation')
    if b.size == 0:
        raise ValueError('empty calibration sample')
    scale = float(np.mean(c / b))
    if scale == 0:
        if relative_attenuation == 0:
            return 0.
        raise ValueError('no penalty signal to calibrate')
    return relative_attenuation / scale


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_sample(cfg, per_group, seed):
    """Read existing train artifacts; raw sequences used only for each user's first train item."""
    d = temporal_split_dir(cfg)
    required = [d / (n + '.parquet') for n in ('train', 'boundaries', 'item_popularity', 'user_profiles')]
    if not all(p.exists() for p in required):
        raise FileNotFoundError('existing temporal train artifacts required; no rebuild is performed')
    pop = pd.read_parquet(d / 'item_popularity.parquet')
    profiles = pd.read_parquet(d / 'user_profiles.parquet')
    bnd = pd.read_parquet(d / 'boundaries.parquet', columns=['user_idx', 'train_end', 'n_train'])
    profiles = profiles[profiles.user_idx.isin(bnd.user_idx)].sort_values('user_idx')
    rng = np.random.default_rng(seed)
    users = np.sort(np.concatenate([rng.choice(profiles.loc[profiles.user_group.eq(g), 'user_idx'].to_numpy(),
                                                per_group, replace=False) for g in GROUPS]))
    pairs = pd.read_parquet(d / 'train.parquet', columns=['user_idx', 'item_idx', 'play_count'],
                            filters=[('user_idx', 'in', users.tolist())])
    # The first item has no previous context and is not a decision point (ADR-002).
    events = load_sequences(cfg, users=users, columns=['user_idx', 'item_idx'])
    initial = events.groupby('user_idx', sort=False).head(1)[['user_idx', 'item_idx']].assign(initial=True)
    del events
    pairs = pairs.merge(initial, on=['user_idx', 'item_idx'], how='left', validate='one_to_one')
    assert int(pairs.initial.eq(True).sum()) == len(users)
    pairs = pairs.loc[~pairs.initial.eq(True)].drop(columns='initial')
    expected = int(bnd.loc[bnd.user_idx.isin(users), 'n_train'].sum()) - len(users)
    assert len(pairs) == expected
    pairs = pairs.merge(pop[['item_idx', 'popularity']], on='item_idx', validate='many_to_one')
    pairs = pairs.merge(profiles[['user_idx', 'median_pop', 'user_group']], on='user_idx', validate='many_to_one')
    assert pairs[['popularity', 'median_pop']].notna().all().all()
    pairs['base'] = np.where(pairs.play_count.to_numpy() > 1, 2., 1.)
    manifest = {'cut_used': 'train', 'seed': seed, 'users_per_group': per_group,
                'users': users.tolist(), 'users_md5': hashlib.md5(users.astype(np.int64).tobytes()).hexdigest(),
                'train_decisions': len(pairs), 'initial_items_excluded': len(initial),
                'profile_sha256': _sha(d / 'user_profiles.parquet'),
                'popularity_sha256': _sha(d / 'item_popularity.parquet'),
                'data_meta': json.loads((d / 'meta.json').read_text()),
                'code_sha256': _sha(__file__), 'config_sha256': _sha(ROOT / 'config/data.yaml'),
                'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'sampling': 'equal random users per fixed train group; all train discovery decisions with context',
                'no_validation_or_test_metrics': True}
    return pairs, manifest


def explore(output, per_group=None, seed=None, study_path=None):
    study_path = Path(study_path) if study_path else ROOT / 'config/reward_candidates_exploration.yaml'
    study = load_config(study_path)
    per_group = int(study['users_per_group'] if per_group is None else per_group)
    seed = int(study['seed'] if seed is None else seed)
    etas = tuple(float(x) for x in study['illustrative_relative_attenuation'])
    if per_group < 1 or not etas or any(not 0 < e < 1 for e in etas):
        raise ValueError('invalid descriptive study configuration')
    cfg = load_config()
    f, manifest = train_sample(cfg, per_group, seed)
    p, m, base = [f[k].to_numpy(float) for k in ('popularity', 'median_pop', 'base')]
    costs = {k: penalty(p, m, k)[0] for k in CANDIDATES}
    valid = np.isfinite(m) & (m > 0)
    manifest['invalid_profiles_fallback_decisions'] = int((~valid).sum())
    assert np.all(costs['relative_clipped'] >= costs['symmetric_ratio'] - 1e-12)
    stats, calibration, by_group = [], [], []
    for kind, cost in costs.items():
        for scope in ('all', *GROUPS):
            sel = valid if scope == 'all' else valid & f.user_group.eq(scope).to_numpy()
            part = f.loc[sel, ['user_idx']].assign(cost=cost[sel])
            stats.append({'candidate': kind, 'group': scope, 'users': part.user_idx.nunique(), 'decisions': int(sel.sum()),
                          'mean_cost_per_decision': float(cost[sel].mean()),
                          'mean_cost_user_balanced': float(part.groupby('user_idx').cost.mean().mean()),
                          'p50': float(np.quantile(cost[sel], .5)), 'p95': float(np.quantile(cost[sel], .95)),
                          'cost_at_ceiling_fraction': float((cost[sel] >= 1 - 1e-12).mean()),
                          'mean_cost_over_B': float((cost[sel] / base[sel]).mean())})
        for eta in etas:
            alpha = matched_alpha(base[valid], cost[valid], eta)
            reward = immediate_reward(base, cost, alpha)
            row = {'candidate': kind, 'target_mean_relative_attenuation': eta, 'illustrative_alpha': alpha,
                   'positive_envelope_alpha_lt_1': bool(alpha < 1),
                   'theoretical_min_B_minus_alpha': 1 - alpha,
                   'observed_min_reward': float(reward.min()), 'observed_mean_reward': float(reward.mean()),
                   'observed_p05_reward': float(np.quantile(reward, .05)),
                   'nonpositive_reward_fraction': float((reward <= 0).mean()),
                   'actual_mean_relative_attenuation': float(((base[valid] - reward[valid]) / base[valid]).mean())}
            calibration.append(row)
            for group in GROUPS:
                for relevance in (1., 2.):
                    ix = valid & f.user_group.eq(group).to_numpy() & (base == relevance)
                    by_group.append({'candidate': kind, 'target_attenuation': eta, 'group': group,
                                     'B': relevance, 'decisions': int(ix.sum()),
                                     'actual_relative_attenuation': float(((base[ix] - reward[ix]) / base[ix]).mean()),
                                     'mean_reward': float(reward[ix].mean())})
    stats, calibration, by_group = map(pd.DataFrame, (stats, calibration, by_group))
    ratios = np.asarray([0., .25, .5, 1., 1.5, 2., 4., 10.])
    examples = pd.DataFrame({'P_over_m': ratios, 'P_example_m100': 100 * ratios,
                             **{k: penalty(100 * ratios, 100., k)[0] for k in CANDIDATES}})
    lists = {'centered': [100.] * 10,
             'balanced_extremes': [10.] * 4 + [100.] * 2 + [1000.] * 4,
             'near_center': [90.] * 5 + [110.] * 5}
    mismatch = pd.DataFrame([{'example': name, 'list_popularities': str(values),
                             'absolute_list_delta_percent': 100 * abs(np.median(values) - 100) / 100,
                             **{k + '_mean_cost': float(penalty(values, 100., k)[0].mean()) for k in CANDIDATES}}
                            for name, values in lists.items()])
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, data in [('costs', stats), ('calibration', calibration), ('groups', by_group),
                         ('examples', examples), ('median_counterexamples', mismatch)]:
        data.to_csv(output.with_name(output.stem + '_' + suffix + '.csv'), index=False)
    manifest.update(created_at=datetime.now(timezone.utc).isoformat(),
                    evidence_kind='descriptive feasibility; no training, Q estimation, or validation selection',
                    attenuation_targets_illustrative=list(etas), study_config=study, study_sha256=_sha(study_path))
    output.with_suffix('.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    x = np.geomspace(.02, 50, 500)
    for k in CANDIDATES:
        axes[0].plot(x, penalty(x, 1., k)[0], label=k)
    axes[0].set(xscale='log', xlabel='Item popularity / user train median', ylabel='Penalty',
                title='Proposed penalty shapes')
    axes[0].axvline(1, color='gray', lw=.8); axes[0].legend(fontsize=8)
    c = stats[stats.group.ne('all')]
    for j, k in enumerate(CANDIDATES):
        axes[1].bar(np.arange(3) + (j - .5) * .35, c[c.candidate.eq(k)].mean_cost_per_decision,
                    width=.35, label=k)
    axes[1].set(xticks=range(3), xticklabels=GROUPS, ylim=(0, .85), ylabel='Mean penalty per train decision',
                title='Same alpha would apply different strengths')
    axes[1].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.15)
    figpath = output.parent / 'figures' / (output.stem + '.png'); figpath.parent.mkdir(exist_ok=True)
    fig.savefig(figpath, dpi=150); plt.close(fig)
    lines = ['# Exploración preliminar de dos recompensas', '',
             'Generado por src.report.reward_candidates_explore. Solo diagnóstico descriptivo con train; sin entrenamientos ni selección con validation/test.', '',
             '## Definiciones propuestas', '',
             'P es popularidad por reproducciones de train; m es mediana individual existente de train. B=1/2 según re-escucha dentro de train.', '',
             '    c1 = min(abs(P/m - 1), 1)',
             '    c2 = abs(P-m)/(P+m)',
             '    r = B - alpha*c', '',
             'Ambas usan m>0. Perfil inválido: c=0, recuperar B y contabilizar el caso aparte. P=0 con m>0 produce c=1. No se usan epsilon, recortes de reward o cambios de B implícitos.', '',
             '## Casos sintéticos (m=100)', '', _table(examples), '',
             'Son popularidades de ejemplo; no son resultados de recomendación. c1 interpreta porcentajes respecto al historial y satura al duplicarlo. c2 es simétrica al intercambiar P y m y trata igual un factor 2 o 1/2; cambia la prioridad relativa de ejemplos, no es un reescalamiento constante de c1.', '',
             '## Diagnóstico de train', '',
             f'Muestra de {per_group} usuarios por grupo fijo, {len(manifest["users"])} usuarios y {len(f)} decisiones de descubrimiento con contexto; seed={seed}. Se excluyó exactamente el primer ítem sin contexto por usuario. No se recalcularon popularidad, perfiles ni grupos.', '',
             'Las distribuciones por decisión reflejan el muestreo de descubrimientos; la columna por usuario equilibrado da el mismo peso a cada usuario. La muestra sirve para revisar escala y no es una réplica ni una evaluación de mejora.', '',
             _table(stats), '',
             '## Calibración ilustrativa, no alphas seleccionados', '',
             'Para comparar forma con una atenuación media relativa común eta, usar alpha_j=eta/mean_train(c_j/B). Los valores eta de config/reward_candidates_exploration.yaml son ejemplos de factibilidad, no una configuración aprobada para el piloto. Debe repetirse/fijarse #56/#57 sobre la muestra de entrenamiento que se vaya a usar.', '',
             _table(calibration), '',
             'c1>=c2 para todas las popularidades válidas; usar el mismo alpha penaliza sistemáticamente más con c1. Igualar la atenuación media no iguala varianza, grupos ni clases B; esas diferencias se conservan en el CSV groups. La penalización aditiva supone una mayor atenuación relativa para B=1 que para B=2 a igual costo.', '',
             'Si alpha<1, el reward teórico queda en [1-alpha,2]. La columna de factibilidad informa si se cumple; no se fuerza con clipping. Rewards positivos no garantizan Q estimados positivos en SAC.', '',
             '## Contraejemplo: señal por ítem frente a objetivo de lista', '',
             _table(mismatch), '',
             'Cada lista representa diez canciones distintas con esas popularidades. Las tres tienen la misma mediana y delta de lista cero, pero costos distintos. Ambas señales favorecen cercanía individual al centro y pueden reducir variedad legítima; no optimizan exactamente la mediana. El re-ranking acordado sí evalúa el desajuste de la lista dentro de su pool.', '',
             f'![Diagnóstico](figures/{figpath.name})', '',
             '## Alcance', '',
             'Las fórmulas son propuestas de adaptación para el proyecto, no resultados demostrados ni fórmulas atribuidas a los papers. Recomendaciones, fuentes, alternativas y contrato de integración: [investigación](../docs/research/recompensas_preliminar.md). #49/#50 siguen pendientes de integración productiva; #54 no se ejecutó.', '',
             'Reproducción: .venv/bin/python -m src.report.reward_candidates_explore', '']
    output.write_text('\n'.join(lines))
    print(output)
    print(calibration.to_string(index=False))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/reward_candidates_exploration.md')
    parser.add_argument('--study-config', type=Path)
    parser.add_argument('--users-per-group', type=int)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    if args.users_per_group is not None and args.users_per_group < 1:
        parser.error('users-per-group must be positive')
    explore(args.output, args.users_per_group, args.seed, args.study_config)
