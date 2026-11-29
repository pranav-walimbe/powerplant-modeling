#!/bin/bash

set -euo pipefail

if [[ "$#" -ne 3 ]]; then
    echo "Usage: $0 SUMMARY_PATH JOB_ID RECIPIENT" >&2
    exit 2
fi

summary_path="$1"
job_id="$2"
recipient="$3"
mail_host="${SLURM_SUBMIT_HOST:-ln002.brc}"
mail_log="/var/log/maillog"
results_path="$(dirname "${summary_path}")/transport_sweep_results.csv"

if [[ ! -s "${summary_path}" ]]; then
    echo "Expected transport sweep summary is missing or empty: ${summary_path}" >&2
    exit 1
fi
if [[ ! -s "${results_path}" ]]; then
    echo "Expected transport sweep results are missing or empty: ${results_path}" >&2
    exit 1
fi

echo "Emailing transport sweep summary to ${recipient} via ${mail_host}"
mail_log_offset=$(ssh -o BatchMode=yes -o ConnectTimeout=15 \
    "${mail_host}" stat -c %s "${mail_log}")
printf 'The attached figure summarizes the 315-configuration NO2 transport sweep over 10,000 pairwise-steady training pairs and an independent steady validation subset. The test split was not accessed. Full configuration metrics are available at %s.\n\nJob: %s\nArtifact: %s\n' \
    "${results_path}" \
    "${job_id}" \
    "${summary_path}" \
    | ssh -o BatchMode=yes -o ConnectTimeout=15 "${mail_host}" \
        "mailx -s 'NO2 transport parameter sweep (${job_id})' -a '${summary_path}' '${recipient}'"

delivery_confirmed=false
for _ in {1..30}; do
    if ssh -o BatchMode=yes -o ConnectTimeout=15 "${mail_host}" \
        tail -c "+$((mail_log_offset + 1))" "${mail_log}" \
        | grep -F "to=<${recipient}>" \
        | grep -Fq 'status=sent'; then
        delivery_confirmed=true
        break
    fi
    sleep 1
done
if [[ "${delivery_confirmed}" != true ]]; then
    echo "Could not confirm successful SMTP delivery in ${mail_log}" >&2
    exit 1
fi
echo "Confirmed SMTP delivery of transport sweep summary to ${recipient}"
