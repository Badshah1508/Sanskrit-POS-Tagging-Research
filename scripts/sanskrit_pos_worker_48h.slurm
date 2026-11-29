#!/bin/bash

#SBATCH --job-name=sanskrit_pos_48h
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=shard:H100:14
#SBATCH --time=48:00:00
#SBATCH --output=/home/siba/P25DS023/Cross-Domain-23/pos_worker_queue/logs/pos_worker_%j.out
#SBATCH --error=/home/siba/P25DS023/Cross-Domain-23/pos_worker_queue/logs/pos_worker_%j.err

# ==========================================================
# DEDICATED 48-HOUR SANSKRIT POS COMMAND WORKER (P25DS023)
# ==========================================================

set -uo pipefail

PROJECT_DIR="/home/siba/P25DS023/Cross-Domain-23/pos_worker_queue"

mkdir -p "$PROJECT_DIR/logs" \
         "$PROJECT_DIR/failed_commands" \
         "$PROJECT_DIR/interrupted_commands"

cd "$PROJECT_DIR" || exit 1

COMMAND_FILE="$PROJECT_DIR/commands.txt"
PROCESSING_FILE="$PROJECT_DIR/processing.txt"
STATE_FILE="$PROJECT_DIR/worker_state.txt"
LOG_FILE="$PROJECT_DIR/logs/pos_worker_execution.log"

WORKER_LOCK="$PROJECT_DIR/pos_worker.lock"
QUEUE_LOCK="$PROJECT_DIR/pos_queue.lock"

POLL_INTERVAL=5
CURRENT_CMD=""
CHILD_PID=""

touch "$LOG_FILE"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

exec 9>"$WORKER_LOCK"
if ! flock -n 9; then
    log "Another POS worker instance is already running."
    exit 1
fi

write_state() {
    local STATUS="$1"
    local CMD="${2:-}"
    local EXIT_CODE="${3:-}"
    local TEMP_FILE
    TEMP_FILE=$(mktemp "${STATE_FILE}.XXXXXX") || return 1
    {
        printf 'STATUS=%s\n' "$STATUS"
        printf 'COMMAND=%s\n' "$CMD"
        printf 'EXIT_CODE=%s\n' "$EXIT_CODE"
        printf 'UPDATED_AT=%s\n' "$(date '+%Y-%m-%d %H:%M:%S')"
        printf 'JOB_ID=%s\n' "${SLURM_JOB_ID:-UNKNOWN}"
    } > "$TEMP_FILE"
    mv -f "$TEMP_FILE" "$STATE_FILE"
}

archive_interrupted() {
    local DEST
    DEST="$PROJECT_DIR/interrupted_commands/interrupted_$(date '+%Y%m%d_%H%M%S')_${SLURM_JOB_ID:-local}.txt"
    mv "$PROCESSING_FILE" "$DEST"
    log "Interrupted command archived: $DEST"
}

exec 8>"$QUEUE_LOCK"
flock 8
if [ -f "$PROCESSING_FILE" ]; then
    log "Found a command left in processing from a previous run."
    if [ ! -f "$COMMAND_FILE" ]; then
        mv "$PROCESSING_FILE" "$COMMAND_FILE"
        log "Previous command restored to the queue."
    else
        archive_interrupted
        log "Existing queued command preserved."
    fi
    write_state "INTERRUPTED" "Previous execution recovered"
fi
flock -u 8

handle_signal() {
    trap - TERM INT
    log "Termination signal received."
    if [ -n "$CHILD_PID" ]; then
        log "Stopping command process group: $CHILD_PID"
        kill -TERM -- "-$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
        CHILD_PID=""
    fi
    flock 8
    if [ -f "$PROCESSING_FILE" ]; then
        if [ ! -f "$COMMAND_FILE" ]; then
            mv "$PROCESSING_FILE" "$COMMAND_FILE"
            log "Interrupted command returned to queue."
        else
            archive_interrupted
        fi
    fi
    flock -u 8
    write_state "INTERRUPTED" "$CURRENT_CMD"
    log "Worker exiting after interruption."
    exit 143
}

trap handle_signal TERM INT

log "=========================================="
log "48H SANSKRIT POS WORKER STARTED (P25DS023)"
log "Job ID: ${SLURM_JOB_ID:-UNKNOWN} | Node: $(hostname)"
log "Command file: $COMMAND_FILE"
log "State file: $STATE_FILE"
log "=========================================="

while true
do
    flock 8
    if [ -f "$COMMAND_FILE" ] && [ ! -f "$PROCESSING_FILE" ]; then
        if mv "$COMMAND_FILE" "$PROCESSING_FILE"; then
            CLAIMED=1
        else
            CLAIMED=0
        fi
    else
        CLAIMED=0
    fi
    flock -u 8

    if [ "$CLAIMED" -ne 1 ]; then
        sleep "$POLL_INTERVAL"
        continue
    fi

    CMD=$(cat "$PROCESSING_FILE")
    if [ -z "${CMD//[[:space:]]/}" ]; then
        log "ERROR: Empty command submitted."
        rm -f "$PROCESSING_FILE"
        write_state "FAILED" "Empty command"
        continue
    fi

    CURRENT_CMD="$CMD"
    write_state "RUNNING" "$CURRENT_CMD"
    log "------------------------------------------"
    log "Executing command: $CURRENT_CMD"
    log "------------------------------------------"

    setsid bash -c "$CURRENT_CMD" >> "$LOG_FILE" 2>&1 &
    CHILD_PID=$!
    wait "$CHILD_PID"
    EXIT_CODE=$?
    CHILD_PID=""

    if [ "$EXIT_CODE" -eq 0 ]; then
        rm -f "$PROCESSING_FILE"
        write_state "DONE" "$CURRENT_CMD" 0
        log "SUCCESS: Command completed (Exit code: 0)."
    else
        FAILED_FILE="$PROJECT_DIR/failed_commands/failed_$(date '+%Y%m%d_%H%M%S')_${SLURM_JOB_ID:-local}.txt"
        mv "$PROCESSING_FILE" "$FAILED_FILE"
        write_state "FAILED" "$CURRENT_CMD" "$EXIT_CODE"
        log "FAILURE: Exit code $EXIT_CODE. Saved at: $FAILED_FILE"
    fi

    CURRENT_CMD=""
    sleep "$POLL_INTERVAL"
done
