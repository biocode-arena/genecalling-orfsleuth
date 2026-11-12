#!/bin/sh
# OrfSleuth entry point:  run.sh <genome.fna> <out.gff3> <threads>
set -e
d=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 -I "$d/genecaller.py" "$1" "$2" "${3:-1}"
