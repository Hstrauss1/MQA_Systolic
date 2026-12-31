#!/usr/bin/env bash
# Run in the pinned Jammy userland under the same settings for each top.
set -euo pipefail
case "$ASIC_CASE" in kvphy|kvbase|kvfast|kvfastbase) ;; *) exit 2 ;; esac
for mirror in archive.ubuntu.com us.archive.ubuntu.com mirrors.edge.kernel.org; do
    for suite in jammy jammy-updates jammy-security; do
        echo "deb http://$mirror/ubuntu $suite main universe"
    done >/etc/apt/sources.list
    if apt-get -o Acquire::Retries=3 -o APT::Update::Error-Mode=any -qq update &&
       apt-get -o Acquire::Retries=3 -qq install -y --no-install-recommends ./results/asic/openroad.deb; then
        break
    fi
done
command -v openroad
export LD_LIBRARY_PATH=/opt/or-tools/lib
export ASIC_STOP=power ASIC_SKIP_EARLY_POWER=1 ASIC_PHYSICAL_INPUT=1
export ASIC_TOP="$ASIC_CASE" ASIC_LABEL=primary ASIC_PERIOD_NS=12.0
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
openroad -version
if [[ "$1" == settled ]]; then
    labels=(settled)
    if [[ "$ASIC_CASE" == kvfast* ]]; then labels+=(dense decode); fi
    for label in "${labels[@]}"; do
        export ASIC_LABEL="$label"
        prefix=""
        if [[ "$label" != settled ]]; then prefix="$label-"; fi
        for view in standard sensitivity; do
            export ASIC_RAM_BRIDGE=0
            if [[ "$view" == sensitivity ]]; then export ASIC_RAM_BRIDGE=1; fi
            openroad -threads 3 -no_init -no_splash -exit experimental/asic/page_annotate.tcl \
                2>&1 | tee "results/asic/runs/$ASIC_CASE/$prefix$view.log"
        done
    done
    exit 0
fi
openroad -threads 3 -no_init -no_splash -exit experimental/asic/flow.tcl 2>&1 | tee "results/asic/$ASIC_CASE-native.log"
# Fresh OpenSTA session, original SRAM tables, actual primary signals only.
openroad -threads 3 -no_init -no_splash -exit experimental/asic/page_annotate.tcl \
    2>&1 | tee "results/asic/$ASIC_CASE-ports.log"
