#!/bin/bash
# Monitor kaggle-runner run #14 (db 49800110959) until it completes.
# Polls the GitHub Actions run status every 60s; resilient to transient gh failures.
RUN_DB=49800110959
LOG=/tmp/monitor_run.log
: > "$LOG"
echo "monitoring run db=$RUN_DB started $(date -u +%H:%M:%SZ)" | tee -a "$LOG"
while true; do
  STATUS=$(gh run view "$RUN_DB" --repo vigneswar1/Major_project --json status,conclusion --jq '.status + "/" + (.conclusion // "null")' 2>/dev/null)
  if [ -z "$STATUS" ]; then
    STATUS="(gh-fetch-failed)"
  fi
  NOW=$(date -u +%H:%M:%SZ)
  echo "$NOW status=$STATUS" | tee -a "$LOG"
  if echo "$STATUS" | grep -q '^completed/'; then
    echo "$NOW RUN COMPLETED: $STATUS" | tee -a "$LOG"
    break
  fi
  sleep 60
done
