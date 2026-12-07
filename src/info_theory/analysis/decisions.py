"""Decision metrics and replicate summaries for sensor comparisons."""

import numpy as np
from scipy.stats import spearmanr



def decisions(rows):
    groups = {}
    for row in rows:
        if row['rankable']:
            groups.setdefault(row['panel'], []).append(row)
    groups['Single sensors'] = [r for r in groups.get('Whole surveys from the prior', [])
                                if r['label'] in ('Surface', 'Winch', 'Camera')]
    results = {}
    for panel, candidates in groups.items():
        if len(candidates) < 2:
            continue
        eig = np.array([r['eig'] for r in candidates])
        gains = np.array([r['rmse_gain'] for r in candidates])
        mc_se = np.array([r['mc_se'] for r in candidates])
        top = np.argmax(eig)
        predicted = np.flatnonzero(eig[top] - eig <= 1e-9 + 1.96 * np.hypot(mc_se[top], mc_se))
        observed = np.flatnonzero(np.isclose(gains, gains.max()))
        rho = None
        if np.ptp(eig) > 0 and np.ptp(gains) > 0:
            rho = float(spearmanr(eig, gains).statistic)
        predicted_mse = np.array([r['mse'] for r in candidates])
        observed_mse = np.array([r['observed_mse_gain'] for r in candidates])
        mse_top = int(np.argmax(predicted_mse))
        mse_rho = (float(spearmanr(predicted_mse, observed_mse).statistic)
                   if np.ptp(predicted_mse) > 0 and np.ptp(observed_mse) > 0 else None)
        density = np.array([r['joint_log_density_gain'] for r in candidates])
        def density_rho(score):
            return float(spearmanr(score, density).statistic) if np.ptp(score) and np.ptp(density) else None
        results[panel] = dict(
            eig_choice=candidates[top]['label'],
            realized_mse_choice=candidates[int(np.argmax(observed_mse))]['label'],
            realized_density_choice=candidates[int(np.argmax(density))]['label'],
            eig_mse_regret=float(observed_mse.max() - observed_mse[top]),
            eig_density_regret=float(density.max() - density[top]),
            mpv_density_regret=float(density.max() - density[mse_top]),
            eig_mse_spearman=(float(spearmanr(eig, observed_mse).statistic)
                              if np.ptp(eig) and np.ptp(observed_mse) else None),
            eig_density_spearman=density_rho(eig),
            mpv_density_spearman=density_rho(predicted_mse),
            eig_mpv_disagree=int(top) != mse_top,
            predicted_mse_choice=candidates[mse_top]['label'],
            mse_choice_regret=float(observed_mse.max() - observed_mse[mse_top]),
            mse_spearman=mse_rho,
            predicted=[candidates[i]['label'] for i in predicted],
            observed=[candidates[i]['label'] for i in observed],
            top_choice_agreement=bool(np.intersect1d(predicted, observed).size),
            regret=float(gains.max() - gains[top]), spearman=rho,
        )
    return results


