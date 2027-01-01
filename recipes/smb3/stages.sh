#!/usr/bin/env bash
# Run from the learner's result/selfplay directory. Keep the historical ordering of fits and route additions.
set -euo pipefail

recipe=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python}
workers=${WORKERS:-32}

execute() {
    local program=$1
    shift
    "$python" -u "$recipe/$program.py" "$@"
}

search() {
    local cohort
    for cohort in "$@"; do
        execute curriculum "$cohort" --workers "$workers"
    done
}

evaluate() {
    local model=$1
    shift
    execute evaluate_frozen --fit "$model" --workers "$workers" --out "$model-eval" --splits "$@"
}

case "${1:?Supply a stage}" in
    routes)
        test -f front1m/episodes.json
        execute keeper --workers "$workers" --actors R5-fit/policy.pt R4-fit/policy.pt R3-fit/policy.pt R2-fit/policy.pt R1-polished/policy.pt ../beam300-extra/policy.pt
        search front1t front1o front2t front2o
        execute keeper rebuilt front1o front1t front1m front2t
        execute keeper front2o
        execute refit learn1
        execute refit learn2
        ;;
    rooms)
        search front3t front3o
        execute keeper front3t front3o
        execute refit learn3
        search front4t front4o tower4t
        execute partition front4t-clean front4o-clean
        execute keeper front4t-clean front4o-clean tower4t
        execute refit learn4
        ;;
    frontier)
        search front5t front5o
        execute partition feedback5a feedback5b
        execute keeper feedback5a
        execute refit learn5
        search front6t front6o
        execute keeper feedback5b front5o front6t front6o
        execute refit learn6
        ;;
    goals)
        search ch1t ch2t ch3t
        execute keeper ch1t ch2t ch3t
        execute refit learn7
        search ch4t ch4o ch5t ch6t
        execute keeper ch4t ch4o ch5t ch6t
        execute refit learn8
        ;;
    timing)
        for tag in learn8 learn4 learn2; do
            evaluate "$tag" familiar added
        done
        execute vary timing1 learn8 learn4 learn2
        execute refit phase3
        execute record_policy phase3
        execute calibrate phase3 complete105
        ;;
    campaign)
        evaluate complete105 zero familiar added
        execute campaign_data world1-teacher complete105 live-data
        execute live_fit complete105/policy.pt live-data live-a
        execute live_fit live-a/candidate.pt live-data live-b --steps 6300 --rounds 30 --rate 0.000035
        execute live_continue live-b/candidate.pt live-data live-replay
        execute live_merge live-b/candidate.pt live-replay live-merged
        execute live_fit live-b/candidate.pt live-merged live-e --steps 0 --rounds 25
        execute record_policy live-e --campaign
        execute calibrate live-e campaign105 world1-teacher
        ;;
    recovery)
        execute repair_rows paired-repair equal-t equal-o equal-m
        evaluate live-e zero familiar added
        execute campaign_data world1-teacher live-e real-standards
        execute live_continue live-e/policy.pt real-standards real-anchors
        execute recovery_set real-anchors paired-repair corrections-a 48 protected
        execute live_fit campaign105/policy.pt corrections-a repair-a --steps 12600 --rounds 25 --rate 0.00006
        execute live_fit repair-a/candidate.pt protected repair-b --steps 6300 --rounds 30 --rate 0.000035
        execute live_merge repair-b/candidate.pt real-anchors aligned-c
        execute recovery_set aligned-c paired-repair corrections-c 48 protected-c
        execute near_margin repair-b/candidate.pt protected-c repair-e --steps 35
        execute record_policy repair-e --campaign
        execute calibrate repair-e recovered105 world1-teacher paired-repair
        execute verify recovered105 recovered105/check "$workers" 0
        ;;
    *)
        echo "Unknown stage $1" >&2
        exit 2
        ;;
esac
