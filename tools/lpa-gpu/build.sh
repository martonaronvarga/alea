#!/usr/bin/env bash
set -euo pipefail

if [[ $# < 2 || $# > 3 ]]; then
    printf 'usage: bash %s {cuda|cuda-source|c|multicore|cuda-server|c-server|multicore-server} OUTPUT [diagonal|full|full-grouped|full-estep]\n' "$0" >&2
    exit 2
fi

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p -- "$(dirname -- "$2")"
compiler=${FUTHARK:-futhark}
case "${3:-diagonal}" in
    diagonal) source_file="$source_dir/lpa_diagonal.fut" ;;
    full) source_file="$source_dir/lpa_full.fut" ;;
    full-grouped) source_file="$source_dir/lpa_full_grouped.fut" ;;
    full-estep) source_file="$source_dir/lpa_full_estep.fut" ;;
    *)
        printf 'unknown kernel %s\n' "$3" >&2
        exit 2
        ;;
esac
case "$1" in
    cuda-source) exec "$compiler" cuda --library --Werror -o "$2" "$source_file" ;;
    cuda-server | c-server | multicore-server) exec "$compiler" "${1%-server}" --server --Werror -o "$2" "$source_file" ;;
    cuda | c | multicore) exec "$compiler" "$1" --Werror -o "$2" "$source_file" ;;
    *)
        printf 'unknown backend %s\n' "$1" >&2
        exit 2
        ;;
esac
