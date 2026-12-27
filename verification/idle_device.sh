#!/usr/bin/env bash
# Check the physical device immediately before launching each job.
check_device() {
    local gpu=$1
    [[ $gpu =~ ^[0-9]+$ ]] || return 1
    local mem util apps attempt
    # Utilization is a trailing sample and can outlive the previous process.
    for attempt in 1 2; do
        IFS=, read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
        apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
        if [[ -n $apps ]] || (( mem > 120 || util <= 5 || attempt == 2 )); then break; fi
        sleep 1
    done
    printf '%s GPU %s used %s MiB util %s%%\n' "$(date -u +%FT%TZ)" "$gpu" "$mem" "$util"
    free -h | head -2
    cat /sys/fs/cgroup/memory.{current,max}
    if [[ -n $apps ]] || (( mem > 120 || util > 5 )); then
        echo "GPU $gpu is busy" >&2
        return 1
    fi
}
