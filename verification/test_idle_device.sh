#!/usr/bin/env bash
# Exercise the guard in conditional shell contexts that suppress errexit.
set -euo pipefail
source "$(dirname "$0")/idle_device.sh"
function nvidia-smi() {
    case "$3" in
        --query-gpu=*) [[ $sample_result != error ]] && echo "$sample_result" ;;
        --query-compute-apps=pid) [[ $process_result != error ]] && echo "$process_result" ;;
        *) return 1 ;;
    esac
}
function sleep() {
    [[ $1 == 1 && $retries == 0 ]] || exit 2
    retries=1
    sample_result=$second
    process_result=$new_pid
}
function expect_idle() {
    local sample_result=$1 process_result=$2 second=$3 new_pid=$4 expected=$5 expected_retries=$6
    local retries=0 actual=busy
    if check_device 1 >/dev/null 2>&1; then actual=idle; fi
    [[ $actual == "$expected" && $retries == "$expected_retries" ]] || {
        echo "Unexpected result for $*: $actual after $retries retries" >&2
        return 1
    }
}
expect_idle '15, 0' '' '' '' idle 0
expect_idle '120, 5' '' '' '' idle 0
expect_idle '15, 6' '' '16, 2' '' idle 1
expect_idle '15, 6' '' '15, 9' '' busy 1
expect_idle '15, 6' '' '15, 0' '734' busy 1
expect_idle '15, 6' '' '121, 0' '' busy 1
expect_idle '121, 0' '' '' '' busy 0
expect_idle '15, 0' '532' '' '' busy 0
expect_idle '15, 0' error '' '' busy 0
expect_idle error '' '' '' busy 0
expect_idle '' '' '' '' busy 0
expect_idle 'N/A, 0' '' '' '' busy 0
expect_idle '15, N/A' '' '' '' busy 0
expect_idle '15, 45' '' error '' busy 1
echo "14 idle-device scenarios passed"
