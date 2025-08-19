#!/usr/bin/env bash
# RunZeroCount.command — lance le GUI Batch ou Single-file sous macOS

set -euo pipefail

# Emplacement du script (racine du repo)
DIR="$(cd "$(dirname "$0")" && pwd)"

# Choix utilisateur : argument [batch|single] ou boîte de dialogue macOS
CHOICE="${1:-}"
if [[ -z "${CHOICE}" ]]; then
  if command -v osascript >/dev/null 2>&1; then
    CHOICE=$(osascript <<'APPLESCRIPT'
set theList to {"Batch (multi-files)", "Single file"}
set theChoice to choose from list theList with prompt "Quelle interface ZeroCount lancer ?" default items {"Batch (multi-files)"} OK button name "Démarrer" cancel button name "Quitter"
if theChoice is false then
  return "CANCEL"
else if item 1 of theChoice is "Single file" then
  return "single"
else
  return "batch"
end if
APPLESCRIPT
)
  else
    echo "Usage: $0 [batch|single]"
    read -r -p "Entrer 'batch' ou 'single' : " CHOICE
  fi
fi

[[ "${CHOICE}" == "CANCEL" ]] && exit 0

# Résolution du point d'entrée en fonction du choix, avec fallback
ENTRY=""
case "${CHOICE}" in
  batch|Batch*)
    if [[ -f "${DIR}/main_gui.py" ]]; then
      ENTRY="${DIR}/main_gui.py"
    elif [[ -f "${DIR}/gui.py" ]]; then
      ENTRY="${DIR}/gui.py"
    else
      echo "Aucun fichier trouvé: main_gui.py ou gui.py"; exit 1
    fi
    ;;
  single|Single*)
    if [[ -f "${DIR}/main_gui1file.py" ]]; then
      ENTRY="${DIR}/main_gui1file.py"
    elif [[ -f "${DIR}/gui_single.py" ]]; then
      ENTRY="${DIR}/gui_single.py"
    else
      echo "Aucun fichier trouvé: main_gui1file.py ou gui_single.py"; exit 1
    fi
    ;;
  *)
    echo "Choix inconnu: ${CHOICE} (attendu: batch|single)"; exit 1
    ;;
esac

# Activation conda (miniconda/anaconda) puis env accel-env
CONDA_SH=""
for p in "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh"; do
  [[ -f "$p" ]] && { CONDA_SH="$p"; break; }
done

if [[ -n "${CONDA_SH}" ]]; then
  # shellcheck disable=SC1090
  source "${CONDA_SH}"
  conda activate accel-env || { echo "Échec activation env conda 'accel-env'"; exit 1; }
else
  echo "conda.sh introuvable — on utilisera 'python' du PATH courant."
fi

# Assure l'import local du package
export PYTHONPATH="${DIR}${PYTHONPATH+:$PYTHONPATH}"

# Sur macOS, pythonw évite certains soucis GUI ; sinon python standard
PYEXE="python"
command -v pythonw >/dev/null 2>&1 && PYEXE="pythonw"

exec "${PYEXE}" "${ENTRY}"