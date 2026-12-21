#!/usr/bin/env bash
# Run only in a fresh directory made by new_run.py. All children are awaited.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
k=final_event_k4
a=$k/reuse
s=$k/paper/reuse
b=$a/build
if [[ ! -f replication.json || -e "$a/run_events.jsonl" ]]; then
    echo 'Use new_run.py to prepare a separate input-only directory.' >&2
    exit 2
fi
mkdir -p "$b" "$k/tmp"
exec 8>"$b/replication.lock"
flock -n 8 || exit 75
unset PYTHONOPTIMIZE PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/$k/tmp"
if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python; else python_bin=$(command -v python3); fi
run_python() { taskset -c 0-3 "$python_bin" -u "$@"; }
launch_stage() {
    local tag="$1_$BASHPID"
    shift
    run_python "$a/dispatch.py" "$tag" "$@"
}
models=qwen,dasheng
run_python - <<'PY'
import hashlib,json
from pathlib import Path
for p,h in json.loads(Path('replication.json').read_text())['files'].items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
PY
for phase in "$@"; do
    case "$phase" in
        preflight)
            bash "$s/build.sh" preflight
            ;;
        retrieve)
            run_python -c "import json; assert not json.load(open('replication.json'))['links'], 'Inputs are already linked'"
            run_python "$a/recordings.py" download domestic create verify
            run_python "$a/reserve_audio.py" download
            run_python "$a/crowd_data.py"
            run_python "$a/open_data.py"
            run_python "$a/reserve_audio.py" restore verify
            ;;
        verify)
            run_python "$a/recordings.py" verify
            run_python "$a/reserve_audio.py" verify
            ;;
        primary)
            run_python "$a/design.py"
            launch_stage write score "$models" encode
            launch_stage read score "$models" decode
            run_python "$a/analyze.py" --packets
            launch_stage paired_device device_run dasheng
            run_python "$a/device_report.py" --cache
            run_python "$a/integrity.py" --cache
            run_python "$a/robustness.py"
            run_python "$a/bounds.py" --old --fresh
            run_python "$a/calibration.py"
            ;;
        controls)
            run_python "$a/rates.py"
            launch_stage rates controls "$models" rates
            if [[ ! -d "$k/cache/reuse/streams" ]]; then run_python "$a/streams.py"; fi
            launch_stage opus controls "$models" opus
            run_python "$a/controls_report.py"
            run_python "$a/retention_report.py" --test
            run_python "$a/orientation.py"
            run_python "$a/integrity.py" --cache --rates
            launch_stage time latency "$models"
            run_python "$a/latency_report.py"
            ;;
        compact)
            if [[ ! -f "$b/opus/opus-1.6.1/.libs/libopus.so" ]]; then bash "$a/prepare_opus.sh"; fi
            run_python "$a/test_packet.py"
            if [[ ! -d "$k/cache/reuse/packet_opus" ]]; then run_python "$a/compact_data.py"; fi
            run_python "$a/compact_data.py" --audit
            launch_stage packets compact_score "$models"
            run_python "$a/compact_report.py"
            ;;
        factor)
            run_python "$a/factor_report.py" --dev
            launch_stage factor factor_score "$models" test
            run_python "$a/factor_report.py" --test --packets
            launch_stage smalltime small_time "$models"
            run_python "$a/small_time_report.py"
            ;;
        aggregate)
            run_python "$a/collection_report.py" --make
            run_python "$a/total_design.py" --make --freeze
            run_python "$a/total_design.py" --audit
            launch_stage all_read total_run "$models" read
            launch_stage all_time total_run "$models" time
            run_python "$a/collection_report.py" --cache
            run_python "$a/total_report.py"
            ;;
        adaptive)
            if [[ ! -f "$b/opus/opus-1.6.1/.libs/libopus.so" ]]; then bash "$a/prepare_opus.sh"; fi
            launch_stage adaptive_screen adaptive_pilot "$models"
            run_python "$a/adaptive_report.py" --cache
            ;;
        background)
            if [[ ! -f "$k/cache/reuse/features/qwen/dev/complete.json" ]]; then
                launch_stage reference_features extract qwen dev
            fi
            run_python "$a/ordering.py"
            launch_stage context background_run qwen dev
            run_python "$a/background_check.py" --cache
            run_python "$a/rank_cost.py" frame
            ;;
        reference)
            run_python "$a/background_confirm.py"
            launch_stage new_context background_run qwen novel
            run_python "$a/background_report.py" --cache
            run_python "$a/rank_cost.py" test
            run_python "$a/pair_recovery.py" --test
            ;;
        followup)
            if [[ ! -f "$b/opus/opus-1.6.1/.libs/libopus.so" ]]; then bash "$a/prepare_opus.sh"; fi
            run_python "$a/test_followup.py"
            run_python "$a/followup_design.py"
            if [[ ! -L "$k/cache/reuse/reserve/streams" ]]; then run_python "$a/reserve_streams.py" --make; fi
            run_python "$a/reserve_streams.py" --audit
            for stage in write read opus; do
                launch_stage "reserve_$stage" reserve_entry "$models" followup_run "$stage"
            done
            launch_stage reserve_times reserve_entry "$models" followup_time
            if [[ ! -f "$a/digest_readings.json" ]]; then run_python "$a/digest_time.py" --measure; fi
            run_python "$a/digest_time.py" --reference
            run_python "$a/followup_report.py" --cache
            run_python "$a/name_shift.py"
            if [[ ! -f "$a/background_confirm.json" ]]; then run_python "$a/pair_recovery.py" --test; fi
            ;;
        prefixes)
            run_python "$a/plane_pilot.py" --write
            launch_stage prefix_early reserve_entry "$models" plane_read
            run_python "$a/plane_pilot.py" --cache --report
            run_python "$a/prefix_new.py"
            if [[ -f "$a/prefix_confirm.json" ]]; then
                run_python "$a/prefix_new.py" --write
                for part in prefix wave; do
                    launch_stage "prefix_$part" reserve_entry "$models" prefix_score "$part"
                done
                run_python "$a/prefix_results.py"
                run_python "$a/suffix_report.py" --pilot --test
                run_python "$a/aggregate_report.py"
                run_python "$a/key_volume.py"
                if [[ -f "$a/field_decision.json" ]]; then
                    run_python "$a/correctness.py"
                    run_python "$a/sessions.py"
                fi
            fi
            ;;
        anchors)
            for m in qwen dasheng; do
                for kind in dev train; do
                    if [[ ! -f "$k/cache/reuse/features/$m/$kind/complete.json" ]]; then
                        launch_stage prep_reference extract "$m" "$kind"
                    fi
                done
            done
            run_python "$a/test_anchors.py"
            launch_stage reference_offset anchor_fit "$models"
            run_python "$a/anchor_audit.py" --cache
            run_python "$a/test_paired_read.py"
            run_python "$a/paired_read.py"
            run_python "$a/rank_cost.py" slots
            ;;
        response)
            run_python "$a/test_response.py"
            for m in qwen dasheng; do
                if [[ "$m" == dasheng ]]; then
                    proceed=$(run_python -c "import json;print(int(json.load(open('$a/qwen/trace/response/results.json'))['gate']['passed']))")
                    if [[ $proceed == 0 ]]; then break; fi
                fi
                if [[ ! -f "$k/cache/reuse/features/$m/dev/complete.json" ]]; then
                    launch_stage features extract "$m" dev
                fi
                launch_stage response response_run "$m"
                if [[ "$m" == qwen ]]; then run_python "$a/response_report.py" --report --cache --first
                else run_python "$a/response_report.py" --report --cache; fi
            done
            ;;
        positions)
            for m in qwen dasheng; do
                if [[ ! -f "$k/cache/reuse/features/$m/dev/complete.json" ]]; then
                    launch_stage features extract "$m" dev
                fi
            done
            run_python "$a/position_report.py" --dev
            launch_stage positions position_score "$models" test
            for m in qwen dasheng; do
                run_python "$a/same_encoder.py" "shorttime_${m}_$BASHPID" "$m" positions
            done
            run_python "$a/position_report.py" --test --packets
            ;;
        human)
            launch_stage humanwrite crowd_score "$models" encode
            launch_stage humanread crowd_score "$models" decode
            run_python "$a/crowd_report.py" --packets
            launch_stage words open_score "$models" read
            for m in qwen dasheng; do
                run_python "$a/same_encoder.py" "baselines_${m}_$BASHPID" "$m"
            done
            run_python "$a/open_report.py" --packets
            ;;
        natural)
            if [[ ! -f "$b/opus/opus-1.6.1/.libs/libopus.so" ]]; then bash "$a/prepare_opus.sh"; fi
            run_python "$a/nat_audio.py" --make
            run_python "$a/nat_protocol.py"
            for stage in write read opus; do
                launch_stage "natural_$stage" nat_score "$models" "$stage"
            done
            run_python "$a/nat_report.py" --cache
            ;;
        field)
            if [[ ! -f "$b/opus/opus-1.6.1/.libs/libopus.so" ]]; then bash "$a/prepare_opus.sh"; fi
            if [[ ! -d "$k/cache/reuse/field/qwen/opus" || ! -d "$k/cache/reuse/field/dasheng/opus" ]]; then
                run_python "$a/field_data.py" --make
            fi
            run_python "$a/field_data.py" --cache
            run_python "$a/field_design.py"
            for stage in write read opus; do
                launch_stage "field_$stage" field_score "$models" "$stage"
            done
            run_python "$a/field_report.py" --cache
            if [[ -f "$a/suffix_checks.json" ]]; then
                run_python "$a/correctness.py"
                run_python "$a/sessions.py"
            fi
            ;;
        reply)
            if [[ ! -f "$b/opus/opus-1.6.1/.libs/libopus.so" ]]; then bash "$a/prepare_opus.sh"; fi
            if [[ ! -d "$k/cache/reuse/reply/qwen/opus" || ! -d "$k/cache/reuse/reply/dasheng/opus" ]]; then
                run_python "$a/reply_data.py" --make
            fi
            run_python "$a/reply_data.py" --cache
            run_python "$a/reply_design.py"
            run_python "$a/launch_reply.py" --check
            for stage in write read opus; do
                for m in qwen dasheng; do
                    run_python "$a/launch_reply.py" "answers_${stage}_$BASHPID" "$m" "$stage"
                done
            done
            run_python "$a/reply_report.py" --cache
            run_python "$a/word_agreement.py"
            run_python "$a/reference_keys.py"
            ;;
        family)
            for m in meralion voxtral; do
                for step in train encode decode; do
                    run_python "$a/family_dispatch.py" "family_${step}_$BASHPID" "$m" "$step"
                    if [[ "$step" == train ]]; then run_python "$a/fit.py" "$m"; fi
                done
            done
            run_python "$a/family_report.py" --packets
            ;;
        compare)
            run_python "$a/calibration.py" --extra
            run_python "$a/overlap.py" --test
            run_python "$a/audit_report.py" --dev
            run_python "$a/audit_report.py" --test
            run_python "$a/verdict_report.py" fsd human
            run_python "$a/binding_effects.py"
            run_python "$a/scorecard.py"
            ;;
        *) echo "Use preflight, retrieve, verify, primary, controls, compact, factor, aggregate, adaptive, background, followup, reference, prefixes, anchors, response, positions, human, natural, field, reply, family or compare." >&2
           exit 2 ;;
    esac
done
