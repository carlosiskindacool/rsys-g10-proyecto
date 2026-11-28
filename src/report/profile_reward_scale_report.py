"""Render the paired scale diagnostics saved by profile_reward_calibration."""
import json
import sys
from pathlib import Path

import pandas as pd

from .final_metrics import _table


def render(directory):
    directory = Path(directory)
    meta = json.loads((directory / "manifest.json").read_text())
    dist = pd.read_csv(directory / "distributions.csv")
    traces = pd.read_csv(directory / "updates.csv")
    protocol = meta["protocol"]
    table = dist[dist.scope.eq("all")][["name","alpha","mean","sd","min","max","nonpositive","attenuation"]]
    by_class = dist.pivot(index="name", columns="scope", values="attenuation").reset_index()
    summary = traces.groupby("name",sort=False).agg(
        updates=("update","count"), CE_media=("supervised","mean"), TD_media=("td","mean"),
        grad_total_max=("grad_total","max"), grad_CE_enc_media=("encoder_grad_sup","mean"),
        grad_TD_enc_media=("encoder_grad_td","mean"), Q_media=("q_mean","mean")).reset_index()
    lines = [
        "# Calibración de recompensas SQN · F9.1/F9.2", "",
        f"Train: {meta['protocol']['train_users']} usuarios, semilla {meta['protocol']['seed']}, "
        f"{meta['decisions']} exposiciones a transiciones ({meta['unique_decisions']} distintas). "
        f"Perfiles inválidos en esas exposiciones: {meta['invalid_profiles']}. "
        "Se usa el orden de los lotes del piloto en sus seis épocas. Cada aparición tiene el peso que tendrá durante el entrenamiento.",
        "", "## Intensidades congeladas", "",
        "Se fijaron de antemano reducciones relativas medias de B del 5% y 15%. La primera deja una perturbación pequeña y la segunda triplica su fuerza para distinguir una respuesta a la intensidad. "
        "Usamos α = η / media(c/B), redondeado a seis decimales. Para un perfil inválido c=0. "
        "Cada costo conserva su escala original [0,1]. En la tabla, attenuation es una fracción, y sd es la desviación estándar de la recompensa.",
        "", _table(table.assign(alpha=table.alpha.map("{:.6f}".format))), "",
        "Todas las α son menores que uno. Con B en {1,2}, la recompensa permanece entre 1−α y 2 y las reescuchas siguen por encima de todos los descubrimientos sin repetición. "
        "Los pesos supervisados inmediatos pueden usar esta escala positiva; el signo de Q estimado en SAC debe medirse por separado.",
        "", "## Diferencias que conserva la calibración", "",
        "Atenuación media por grupo de usuario y por clase B. Los porcentajes objetivo se igualan globalmente por transición.", "",
        _table(by_class), "", "[Distribuciones, extremos y saturación de cada costo](distributions.csv).",
        "", "## Sondeo de entrenamiento", "",
        "Mismo Double SQN, inicialización, orden de ejemplos, alternancia A/B y Adam. En cada variante se comprobó la identidad de targets y recompensas contra el loader en cada paso. "
        "CE y TD son medias de todos los pasos; las dos normas por pérdida corresponden al cuerpo compartido del encoder y se muestrearon en pasos 1, 8, 16, 24 y 32. "
        "Son diagnósticos del inicio del entrenamiento. La mejora en calidad y desajuste se medirá en #54.",
        "", _table(summary), "", "![Curvas de estabilidad](curves.png)", "",
        "## Ejecución posterior de #54", "",
        "Una corrida por fila, con el Top-10 original y selección por nDCG@10 en validación. "
        f"Presupuesto por configuración: {meta['total_updates']} actualizaciones ({meta['updates_a']} en A y {meta['updates_b']} en B). "
        "Las corridas se inicializan desde cero, incluida la referencia compartida B. El checkpoint elegido puede ser de una época previa.",
        "", "Desde la raíz del repo, con directorios nuevos:", "", "```bash"]
    for case in meta["cases"]:
        command = (f".venv/bin/python -m src.models.sqn.train --n-users {protocol['train_users']} "
                   f"--n-val-users {protocol['validation_users']} --max-epochs {protocol['epochs']} "
                   f"--limit {protocol['decisions_per_epoch']} --gamma {protocol['gamma']} "
                   f"--double-q {protocol['double_q']} "
                   f"--run-dir data/processed/runs/f54/{case['name']}")
        if case["reward_file"]:
            command += f" --reward-config reports/f54_calibration/{case['reward_file']}"
        lines.append(command)
    lines += ["```","","Validar que cada directorio sea nuevo, especialmente el control B histórico. "
              "La identidad de los datos, usuarios y transiciones y los parámetros se publican en [el manifiesto](manifest.json). "
              "α multiplica el costo inmediato; γ=0,5 descuenta el valor futuro, el término TD tiene peso 1 y el re-ranking usa λ=0 en la comparación inicial.", ""]
    lines.extend(["## Reproducir la calibración", "",
                  "Con los artefactos temporales del mismo split, elegir un directorio nuevo:", "",
                  "```bash",
                  ".venv/bin/python -m src.report.profile_reward_calibration --device mps --output /tmp/f9-replica",
                  ".venv/bin/python -m src.report.profile_reward_scale_report /tmp/f9-replica",
                  "```", ""])
    (directory/"README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    render(sys.argv[1])
