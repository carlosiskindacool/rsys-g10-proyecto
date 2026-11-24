"""Generate the SQN reference audit from current configuration and checkpoint metadata."""
import hashlib,json
from pathlib import Path
from ..data.config import ROOT,load_config

def run():
    cfg=load_config();s=cfg['sequential']['sqn'];base=ROOT/'data/processed/runs/temporal/val/SQN'
    trained=json.loads((base/'config.json').read_text()) if (base/'config.json').exists() else None
    reward=trained['train']['reward'] if trained else s['reward']
    lines=['# Auditoría del SQN de referencia (#119)\n',
      'Fuente primaria: [Xin et al. (2020)](https://arxiv.org/pdf/2006.05779), sección 3.1, algoritmo 1 y sección 4.1.4.\n',
      '## Método y adaptaciones\n',
      '| Elemento | Paper | Proyecto |','|---|---|---|',
      '| Cabezas | Supervisada y Q | Codificador compartido, salida supervisada y Q lineal |',
      '| Objetivo | CE y error TD | L = L_s + L_Q; peso de L_Q igual a uno |',
      '| Escala TD del código | Scripts oficiales llaman TRFL (contrato publicado: medio error cuadrático) | MSE completa, conservada para comparaciones internas |',
      '| Double Q | Dos redes alternadas | SwapStep alterna redes aprendibles; no las sincroniza |',
      '| Inferencia | Cabeza supervisada | Recomienda red a, cabeza supervisada; Q no puntúa directamente |',
      '| Descuento | Valor habitual 0.5 | Configuración actual 0.5 |',
      '| Recompensa | Compra/click con razón 5 | Reescucha/descubrimiento; base B con razón 2 |',
      '| Evaluación | Sesiones de comercio y siguiente evento | Descubrimientos musicales, corte temporal por usuario, listas Top-10 |',
      '\nEl protocolo musical es una adaptación declarada, no una réplica exacta del experimento de comercio. Exclusiones y terminales siguen ADR-002/007.\n',
      '## Recompensa por casos\n',
      'Para el ítem descubierto a_t: r_t=d si no se vuelve a escuchar en la ventana de train; r_t=l si tiene al menos una reescucha en esa ventana. Los valores de reescucha no usan val/test.\n',
      '| Candidata | d | l | Razón l/d | Cota positiva l/(1-gamma) |','|---|---|---|---|---|']
    for name,r in s['reward_study']['candidates'].items():
        ratio=r['relisten']/r['discover'] if r['discover'] else 'sin razón finita'
        lines.append(f"| {name} | {r['discover']} | {r['relisten']} | {ratio} | {r['relisten']/(1-s['gamma'])} |")
    lines += ['\nA conserva razón 5 a mayor escala; B conserva la señal elegida por estabilidad/calidad; C conserva razón 5 con máximo uno elegido por el proyecto; D cambia la escala de una razón 2; E elimina el premio de descubrimiento sin reescucha. Son recompensas de relevancia/estabilidad, no anti-sesgo.\n',
      'La sección consultada del paper establece la razón. La inspección posterior del código oficial confirma defaults 0.2/1 en SASRec_AC/TH de ambos datasets y 1/5 en RC15/GRU_AC: los scripts no usan una única escala universal. B sigue siendo una adaptación declarada; este hallazgo no reabre C. Igual razón no implica igual entrenamiento al combinar CE y TD cuadrático.\n',
      '## Decisión y alcance\n',
      'Se conserva B como adaptación de la familia de señal de relevancia, con parametrización ajustada por decisiones de investigación y validation. No se afirma igualdad numérica con el paper. C es una transformación afín de B (C=0.8*B-0.6); no una escala pura. Por decisión de Elias no se ejecuta la corrida adicional C (#129, not planned). La comparación central mantiene B fija y añade el término anti-sesgo; no requiere variar la referencia de relevancia.\n',
      'No se repite B por la corrección de recarga: los pesos de inferencia ya se reconstruían con la clase correcta; se corrigió restaurar reward/gamma/next_topk/target_every desde config.json para preservar metadatos y futuras comparaciones.\n',
      'Actualización 2026-11-24: se accedió al ZIP oficial mediante descarga pública selectiva. Se inspeccionaron seis archivos SASRec_AC/TH y GRU_AC; la procedencia, hashes y hallazgos están en [la investigación SAC](../docs/research/sac_xin_investigacion.md) y su JSON de fuentes. Esto amplía la auditoría de pérdidas/recompensas, sin afirmar equivalencia completa línea por línea. El [contrato de TRFL](https://github.com/google-deepmind/trfl/blob/master/docs/trfl.md) y la diferencia de normalización TD quedan declarados.\n',
      '## Evidencia reproducible\n']
    if trained:
        lines += [f"Referencia persistida: reward={reward}, gamma={trained['train'].get('gamma')}, double_q={trained['train'].get('double_q')}.\n"]
    for path in ['config/data.yaml','src/models/sqn/model.py','src/models/sqn/loss.py','src/models/sqn/data.py','src/models/sqn/recommender.py']:
        lines.append(f"- `{path}` SHA256 `{hashlib.sha256((ROOT/path).read_bytes()).hexdigest()}`")
    lines += ['\nPruebas: tests/test_sqn.py, tests/test_sqn_td_variants.py, tests/test_sqn_reference.py. Resultados históricos: reports/sqn_eval.md y reports/sqn_stability_paper.md. Regenerar con python -m src.report.sqn_reference_audit.\n', '## Próximo experimento\n', 'Mantener B sin penalización como control e incorporar la señal de mitigación en #49/#50, con escala/piloto #56/#57/#54. C no forma parte del alcance activo. Handoffs: handoff/carlos.md y handoff/diego.md.\n']
    out=ROOT/'reports/sqn_reference_audit.md';out.write_text('\n'.join(lines).replace('\\n','\n').rstrip()+'\n');print(out);return out

if __name__=='__main__':run()
