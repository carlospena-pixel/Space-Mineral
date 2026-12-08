#!/usr/bin/env bash
# Modelos de la noche en el servidor UCN: Prithvi-EO-2.0 y autoencoder EMIT.
#
# Uso (desde la raiz del repo, con el entorno activado):
#     bash scripts/noche_modelos.sh
#
# Lanza dos trabajos independientes, cada uno con 1 GPU, y vuelve al prompt:
#   noche_prithvi : Prithvi                -> outputs/regional/noche_prithvi.log
#   noche_ae      : descarga EMIT (si falta) y autoencoder EMIT; si EMIT falla,
#                   corre el autoencoder con --fuente s2
#                   -> outputs/regional/noche_autoencoder.log
#                      outputs/regional/noche_emit_descarga.log
# Si un modelo falla, el otro sigue.
#
# Con Slurm (el servidor UCN entrega las GPU solo dentro de trabajos Slurm):
#   dos `sbatch --gres=gpu:1 --nice=10`; Slurm elige la GPU de cada uno y los
#   trabajos siguen aunque se cierre la sesion SSH. Revisar con `squeue -u $USER`.
# Sin Slurm: dos sesiones tmux con CUDA_VISIBLE_DEVICES=1 (Prithvi) y 0 (AE).
#
# La cuenta Earthdata se lee de ~/.netrc (permisos 600); nunca va en el codigo.
# Variables opcionales: MODO (auto|slurm|tmux), PY (python del entorno),
#   TIEMPO (tope por trabajo en Slurm, 20:00:00), GPU_PRITHVI (1), GPU_AE (0).

set -u
RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
cd "$RAIZ" || exit 1
LOGS="${LOGS:-outputs/regional}"
PY="${PY:-$(command -v python)}"
MODO="${MODO:-auto}"
TIEMPO="${TIEMPO:-20:00:00}"
GPU_PRITHVI="${GPU_PRITHVI:-1}"
GPU_AE="${GPU_AE:-0}"
export PYTHONUNBUFFERED=1

marca() { echo "$(date '+%F %T') $*"; }

mostrar_gpu() {
    marca "$1: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-sin definir}"
    "$PY" -c "import torch; ok = torch.cuda.is_available(); print('GPU visible:', torch.cuda.get_device_name(0) if ok else 'NINGUNA')" 2>&1
}

# ------------------------------------------------------------------ Prithvi
paso_prithvi() {
    mostrar_gpu "Prithvi"
    nice -n 10 "$PY" scripts/regional_prithvi.py --device cuda
    local rc=$?
    marca "Prithvi: fin con codigo $rc"
    return $rc
}

# ---------------------------------------------------------- descarga EMIT
paso_descarga_emit() {
    local n_emit n_cache
    n_emit=$(ls data/regional/ventanas/*_emit.npz 2>/dev/null | wc -l)
    n_cache=$(ls data/regional/cache_ae/*_rfl.npy 2>/dev/null | wc -l)
    if [ "$n_emit" -gt 0 ] && [ "$n_cache" -ge "$n_emit" ]; then
        marca "EMIT: las $n_cache ventanas ya estan en la grilla, no se descarga"
        return 0
    fi
    if [ ! -f "$HOME/.netrc" ]; then
        marca "EMIT: falta ~/.netrc, no se puede descargar"
        return 1
    fi
    if [ ! -f data/regional/emit/links_emit.csv ]; then
        marca "EMIT: buscando granulos (regional_emit.py buscar)"
        nice -n 10 "$PY" scripts/regional_emit.py buscar || return 1
    fi
    marca "EMIT: descargando lo que falta (regional_emit.py descargar)"
    nice -n 10 "$PY" scripts/regional_emit.py descargar
}

# -------------------------------------------------------------- autoencoder
paso_autoencoder() {
    mostrar_gpu "Autoencoder"
    paso_descarga_emit 2>&1 | tee -a "$LOGS/noche_emit_descarga.log"
    marca "Autoencoder EMIT"
    nice -n 10 "$PY" scripts/regional_autoencoder.py --fuente emit --device cuda
    local rc=$?
    if [ $rc -ne 0 ]; then
        marca "Autoencoder EMIT fallo (codigo $rc): respaldo con Sentinel-2 + DEM"
        nice -n 10 "$PY" scripts/regional_autoencoder.py --fuente s2 --device cuda
        rc=$?
    fi
    marca "Autoencoder: fin con codigo $rc"
    return $rc
}

# ------------------------------------------------------------------- lanzar
revisar_entorno() {
    [ -n "$PY" ] || { echo "no encuentro python: activa el entorno"; exit 1; }
    "$PY" -c "import torch, terratorch" 2>/dev/null \
        || { echo "faltan torch o terratorch en $PY (pip install -r requirements-noche.txt)"; exit 1; }
    [ -f "$HOME/.netrc" ] || echo "AVISO: no hay ~/.netrc; el autoencoder usara EMIT solo si ya esta en disco"
    mkdir -p "$LOGS"
}

lanzar_slurm() {
    local yo="$RAIZ/scripts/noche_modelos.sh" j
    for j in noche_prithvi noche_ae; do
        if [ -n "$(squeue -h -u "$USER" -n "$j" -o %i)" ]; then
            echo "el trabajo $j ya esta en la cola (squeue -u $USER); cancelalo antes con scancel"
            exit 1
        fi
    done
    local comunes=(--gres=gpu:1 --nice=10 --time="$TIEMPO" --chdir="$RAIZ"
        --open-mode=append --export="ALL,PY=$PY")
    local id_p id_a
    id_p=$(sbatch --parsable "${comunes[@]}" --job-name=noche_prithvi \
        --cpus-per-task=8 --mem=64G --output="$LOGS/noche_prithvi.log" \
        --wrap="bash '$yo' prithvi") || { echo "sbatch de Prithvi fallo"; }
    id_a=$(sbatch --parsable "${comunes[@]}" --job-name=noche_ae \
        --cpus-per-task=16 --mem=128G --output="$LOGS/noche_autoencoder.log" \
        --wrap="bash '$yo' autoencoder") || { echo "sbatch del autoencoder fallo"; }
    sleep 3
    squeue -u "$USER" -o "%.8i %.15j %.2t %.10M %.12l %b %R"
    echo "Prithvi: trabajo ${id_p:-NO LANZADO}; autoencoder: trabajo ${id_a:-NO LANZADO}."
    echo "Ver en vivo: tail -f $LOGS/noche_prithvi.log   (salir: Ctrl+c, el trabajo sigue)"
}

lanzar_tmux() {
    command -v tmux >/dev/null || { echo "falta tmux"; exit 1; }
    local s
    for s in noche_prithvi noche_ae; do
        if tmux has-session -t "$s" 2>/dev/null; then
            echo "la sesion $s ya existe: revisala con 'tmux attach -t $s' o cierrala antes"
            exit 1
        fi
    done
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
            --format=csv,noheader
    fi
    local yo="$RAIZ/scripts/noche_modelos.sh"
    tmux new-session -d -s noche_prithvi -c "$RAIZ" \
        "CUDA_VISIBLE_DEVICES=$GPU_PRITHVI PY='$PY' bash '$yo' prithvi 2>&1 | tee -a '$LOGS/noche_prithvi.log'; echo; echo 'Prithvi termino. Log: $LOGS/noche_prithvi.log'; exec bash"
    tmux new-session -d -s noche_ae -c "$RAIZ" \
        "CUDA_VISIBLE_DEVICES=$GPU_AE PY='$PY' bash '$yo' autoencoder 2>&1 | tee -a '$LOGS/noche_autoencoder.log'; echo; echo 'Autoencoder termino. Log: $LOGS/noche_autoencoder.log'; exec bash"
    sleep 2
    tmux ls
    echo "Listo: Prithvi en la GPU $GPU_PRITHVI (noche_prithvi), autoencoder en la GPU $GPU_AE (noche_ae)."
    echo "Ver en vivo: tmux attach -t noche_prithvi   (salir sin cortar: Ctrl+b y luego d)"
}

lanzar() {
    revisar_entorno
    if [ "$MODO" = "slurm" ] || { [ "$MODO" = "auto" ] && command -v sbatch >/dev/null; }; then
        lanzar_slurm
    else
        lanzar_tmux
    fi
}

case "${1:-lanzar}" in
    prithvi) paso_prithvi ;;
    autoencoder) paso_autoencoder ;;
    lanzar) lanzar ;;
    *) echo "uso: bash scripts/noche_modelos.sh [lanzar|prithvi|autoencoder]"; exit 2 ;;
esac
