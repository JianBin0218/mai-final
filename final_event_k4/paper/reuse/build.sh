#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p build
exec 9>build/.lock
flock -n 9 || { printf 'Another build is running.\n' >&2; exit 75; }
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/build" TEXMFVAR="$PWD/build/texmf" TZ=UTC PYTHONDONTWRITEBYTECODE=1
export SOURCE_DATE_EPOCH=1797206400 FORCE_SOURCE_DATE=1
export TEXINPUTS=".:build:..:" BIBINPUTS=".:..:" BSTINPUTS=".:..:"
unset PYTHONPATH PYTHONOPTIMIZE
here=$PWD
root=$(cd ../../.. && pwd)
python_bin="$root/.venv/bin/python"
if [ ! -x "$python_bin" ]; then python_bin=$(command -v python3); fi
log="$TMPDIR/run.log"
: >"$log"
run_cpu() {
    local name=$1 result=0 owner
    shift
    taskset -c 0-3 "$@" >"$TMPDIR/$name.log" 2>&1 &
    owner=$!
    printf '%s pid=%d cpu=0-3 gpu=none ' "$name" "$owner" >>"$log"
    wait "$owner" || result=$?
    printf 'exit=%d\n' "$result" >>"$log"
    if ((result)); then tail -32 "$TMPDIR/$name.log"; exit "$result"; fi
}
mode=${1:-print}
case "$mode" in
    print|paper|poster|tables|replay|cpu|source|preflight) ;;
    *) echo "Use print, paper, poster, tables, replay, cpu, source or preflight." >&2; exit 2 ;;
esac
cd "$root"
d=final_event_k4/coupling
a=final_event_k4/reuse
s=final_event_k4/paper/reuse
if [[ "$mode" == preflight || "$mode" == source || "$mode" == replay || "$mode" == cpu ]]; then
    for step in verify_plan test_metrics test_word_agreement test_name_shift test_binding_effects test_natural nat_protocol test_field field_design test_reply reply_design test_aggregate_bound test_correctness test_sessions test_byte_session response_report test_bounds test_crowd test_retention test_capacity test_robustness test_open crowd_design family_design open_design compact_design test_positions position_design test_selector test_audit_choice test_verdict verdict_report test_factor factor_design test_collection test_progressive test_suffix suffix_report test_plane_pilot test_prefix_new test_paired_read test_adaptive test_followup test_pair_recovery background test_background test_bank_resample test_rank_cost rank_check; do
        run_cpu "$step" "$python_bin" "$a/$step.py"
    done
    run_cpu reply_launcher "$python_bin" "$a/launch_reply.py" --check
    run_cpu volumes "$python_bin" "$a/key_volume.py" --test
    run_cpu signed_zero "$python_bin" "$a/anchor_audit.py" --self-test
    run_cpu prefix_cli "$python_bin" "$a/prefix_check.py"
    run_cpu entry "$python_bin" "$a/reserve_entry.py" --check
    run_cpu adaptive_cli "$python_bin" "$a/adaptive_check.py" --cpu
    run_cpu reserve_inputs "$python_bin" "$a/reserve_audio.py" check
    run_cpu offsets "$python_bin" "$a/calibration.py" --prepare
    run_cpu overlap_plan "$python_bin" "$a/overlap.py"
    if [[ "$mode" == preflight ]]; then cat "$log"; exit 0; fi
    for step in verify_inputs verify_reference test_metrics replay domestic_results recount source_change index_results precision; do
        run_cpu "prior_$step" "$python_bin" "$d/$step.py"
    done
    run_cpu design "$python_bin" "$a/design.py"
    run_cpu select_size "$python_bin" "$a/retention_report.py" --dev
    run_cpu select_length "$python_bin" "$a/position_report.py" --dev
    run_cpu choices "$python_bin" "$a/selector_evidence.py"
    run_cpu stability "$python_bin" "$a/stability.py"
    run_cpu storage "$python_bin" "$a/storage.py"
    run_cpu vocabulary "$python_bin" "$a/vocabulary.py"
    flags=()
    integrity=()
    verify_cache=()
    verify_inputs=()
    if [[ "$mode" == source ]]; then
        flags+=(--packets)
        integrity+=(--cache --rates)
        verify_cache+=(--cache)
        verify_inputs+=(--check)
        run_cpu reserve_streams "$python_bin" "$a/reserve_streams.py" --audit
        run_cpu reserve_source "$python_bin" "$a/reserve_audio.py" verify
        run_cpu collection_cli "$python_bin" "$a/collection_check.py" --cpu
        run_cpu aggregate_data "$python_bin" "$a/total_design.py" --audit
        run_cpu sources "$python_bin" "$a/recordings.py" verify
        run_cpu wavecheck "$python_bin" "$s/waveform.py" --audio
        run_cpu all_waves "$python_bin" "$s/envelopes.py" --audio
        run_cpu source_open "$python_bin" "$a/open_data.py"
        run_cpu compact_roundtrip "$python_bin" "$a/test_packet.py"
        run_cpu compact_data "$python_bin" "$a/compact_data.py" --audit
        run_cpu locally "$python_bin" "$a/source_audit.py"
        for step in test_record test_open_forward test_slots test_slot_code test_trace test_caption_fit test_window_fit test_position_decoder; do
            run_cpu "$step" "$python_bin" "$a/$step.py"
        done
    fi
    run_cpu select_factor "$python_bin" "$a/factor_report.py" --dev "${flags[@]}"
    run_cpu analysis "$python_bin" "$a/analyze.py" "${flags[@]}"
    run_cpu archive_examples "$python_bin" "$a/demo_check.py"
    run_cpu primary_receipt "$python_bin" "$a/primary_receipt.py" "${verify_cache[@]}"
    run_cpu bounds "$python_bin" "$a/bounds.py" --old --fresh
    run_cpu controls "$python_bin" "$a/controls_report.py"
    run_cpu clock_inputs "$python_bin" "$a/position_archive.py" "${verify_cache[@]}"
    run_cpu positions "$python_bin" "$a/position_report.py" --test "${flags[@]}"
    run_cpu compact_replay "$python_bin" "$a/compact_report.py"
    run_cpu factor "$python_bin" "$a/factor_report.py" --test "${flags[@]}"
    run_cpu device "$python_bin" "$a/device_report.py" "${verify_cache[@]}"
    run_cpu primary_devices "$python_bin" "$a/device_reconcile.py"
    run_cpu collection "$python_bin" "$a/collection_report.py" "${verify_cache[@]}"
    run_cpu aggregate "$python_bin" "$a/total_report.py"
    run_cpu dev_error "$python_bin" "$a/adaptive_error.py" "${verify_inputs[@]}"
    run_cpu dev_answers "$python_bin" "$a/adaptive_report.py" "${verify_cache[@]}"
    if [[ -f "$a/followup_plan.json" ]]; then
        run_cpu followup "$python_bin" "$a/followup_report.py" --original "${verify_cache[@]}"
        run_cpu digest_check "$python_bin" "$a/digest_time.py" --reference
    fi
    run_cpu retention "$python_bin" "$a/retention_report.py" --test
    run_cpu audit_dev "$python_bin" "$a/audit_report.py" --dev
    run_cpu audit_test "$python_bin" "$a/audit_report.py" --test
    run_cpu orientation "$python_bin" "$a/orientation.py"
    run_cpu robustness "$python_bin" "$a/robustness.py"
    run_cpu small_time "$python_bin" "$a/small_time_report.py"
    run_cpu latency "$python_bin" "$a/latency_report.py"
    run_cpu human "$python_bin" "$a/crowd_report.py" "${flags[@]}"
    run_cpu human_code "$python_bin" "$a/nat_report.py" "${verify_cache[@]}"
    run_cpu independent_human "$python_bin" "$a/field_report.py" "${verify_cache[@]}"
    run_cpu verdict "$python_bin" "$a/verdict_report.py" fsd human
    run_cpu open "$python_bin" "$a/open_report.py" "${flags[@]}"
    run_cpu answers "$python_bin" "$a/reply_report.py" "${verify_cache[@]}"
    run_cpu word_agreement "$python_bin" "$a/word_agreement.py"
    run_cpu test_reference_keys "$python_bin" "$a/test_reference_keys.py"
    run_cpu reference_keys "$python_bin" "$a/reference_keys.py"
    run_cpu calibration "$python_bin" "$a/calibration.py"
    run_cpu additional "$python_bin" "$a/calibration.py" --extra
    run_cpu overlap "$python_bin" "$a/overlap.py" --test
    run_cpu transfer "$python_bin" "$a/family_report.py" "${flags[@]}"
    run_cpu timing_effects "$python_bin" "$a/binding_effects.py"
    run_cpu integrity "$python_bin" "$a/integrity.py" "${integrity[@]}"
    run_cpu launches "$python_bin" "$a/audit_jobs.py"
    run_cpu short "$python_bin" "$a/slot_report.py"
    run_cpu native "$python_bin" "$a/trace_report.py" qwen,dasheng pool
    run_cpu captions "$python_bin" "$a/trace_report.py" qwen,dasheng caption
    run_cpu windows "$python_bin" "$a/window_report.py"
    run_cpu response "$python_bin" "$a/response_report.py" --report "${verify_cache[@]}"
    run_cpu development_checks "$python_bin" "$a/screen_audit.py"
    run_cpu ceilings "$python_bin" "$a/thresholds.py"
    run_cpu ordering "$python_bin" "$a/ordering.py"
    run_cpu background_dev "$python_bin" "$a/background_check.py" "${verify_cache[@]}"
    run_cpu prefix_cpu "$python_bin" "$a/progress_dev.py"
    run_cpu schedule "$python_bin" "$a/plane_cert.py"
    run_cpu prefix_screen "$python_bin" "$a/plane_pilot.py" --report --original "${verify_cache[@]}"
    if [[ -f "$a/prefix_confirm.json" ]]; then
        run_cpu prefix_inputs "$python_bin" "$a/prefix_new.py" --original "${verify_cache[@]}"
        run_cpu prefix_test "$python_bin" "$a/prefix_results.py"
        run_cpu selective "$python_bin" "$a/suffix_report.py" --original --pilot --test
        run_cpu accuracy_gain "$python_bin" "$a/correctness.py"
        run_cpu cached_sessions "$python_bin" "$a/sessions.py"
        run_cpu bound_aggregate "$python_bin" "$a/aggregate_report.py"
        run_cpu keys "$python_bin" "$a/key_volume.py"
        run_cpu selective_cli "$python_bin" "$a/suffix_check.py"
        run_cpu cached_cli "$python_bin" "$a/session_check.py"
    else
        run_cpu prefix_stopped "$python_bin" "$a/prefix_new.py" --original
    fi
    run_cpu activation "$python_bin" "$a/followup_design.py" --original
    if [[ -f "$a/background_confirm.json" ]]; then
        run_cpu background_confirm "$python_bin" "$a/background_report.py" --original "${verify_cache[@]}"
        run_cpu rank_cost_test "$python_bin" "$a/rank_cost.py" test
    fi
    if [[ -f "$a/followup_plan.json" ]]; then
        run_cpu names "$python_bin" "$a/name_shift.py"
        run_cpu pair_recovery "$python_bin" "$a/pair_recovery.py" --test --pilot
    fi
    run_cpu test_anchors "$python_bin" "$a/test_anchors.py"
    run_cpu anchors "$python_bin" "$a/anchor_audit.py" "${verify_cache[@]}"
    run_cpu paired_read "$python_bin" "$a/paired_read.py"
    run_cpu rank_cost "$python_bin" "$a/rank_cost.py" slots frame
    run_cpu integer_check "$python_bin" "$a/integer_check.py"
    run_cpu scorecard "$python_bin" "$a/scorecard.py"
fi
if [[ "$mode" == tables || "$mode" == replay || "$mode" == source || "$mode" == cpu ]]; then
    if [[ "$mode" == source ]]; then
        # Use the rebuilt primary and follow-up reports, even in an empty replay.
        run_cpu listening_demo "$python_bin" "$s/listen.py"
        run_cpu standalone "$python_bin" "$s/one_bit_package.py" --verify
    else
        run_cpu standalone "$python_bin" "$s/one_bit_package.py"
    fi
    for step in waveform envelopes tables explorer; do
        run_cpu "$step" "$python_bin" "$s/$step.py"
    done
    run_cpu tour_page "$python_bin" "$s/tour/build.py" --page
    run_cpu audit_distribution "$python_bin" "$s/tour/check_distribution.py"
fi
if [[ "$mode" == cpu ]]; then cat "$log"; exit 0; fi
cd "$here"
inspect_log() {
    if grep -E 'undefined (references|citations)|Rerun to get|LaTeX Warning:|multiply defined|Overfull|Missing character:|^!' "build/$1.log"; then exit 1; fi
    grep 'Output written' "build/$1.log"
}
if [[ "$mode" != poster ]]; then
    pdf=(pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build reuse.tex)
    run_cpu first_pass "${pdf[@]}"
    run_cpu references bibtex build/reuse
    run_cpu second_pass "${pdf[@]}"
    run_cpu third_pass "${pdf[@]}"
    if grep -qE 'Label\(s\) may have changed|Rerun to get' build/reuse.log; then
        run_cpu fourth_pass "${pdf[@]}"
    fi
    inspect_log reuse
    run_cpu companion "$python_bin" article.py
    article=(pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build article.tex)
    run_cpu article_first "${article[@]}"
    run_cpu article_second "${article[@]}"
    run_cpu article_third "${article[@]}"
    inspect_log article
    if grep -E 'Warning--|error message' build/references.log; then exit 1; fi
fi
if [[ "$mode" != paper ]]; then
    poster=(xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build poster.tex)
    run_cpu board1 "${poster[@]}"
    run_cpu board2 "${poster[@]}"
    inspect_log poster
fi
for stem in reuse article poster; do
    [[ "$stem" == poster && "$mode" == paper ]] && continue
    [[ "$stem" != poster && "$mode" == poster ]] && continue
    cp "build/$stem.pdf" "build/$stem.new"
    mv "build/$stem.new" "$stem.pdf"
done
cat "$log"
