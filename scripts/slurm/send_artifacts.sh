#!/usr/bin/env bash

no2_mail_command() {
    if [[ -n "${NO2_MAIL_HOST:-}" ]]; then
        local remote_command
        printf -v remote_command '%q ' "$@"
        ssh -o BatchMode=yes -o ConnectTimeout=15 -- "${NO2_MAIL_HOST}" "${remote_command}"
    else
        "$@"
    fi
}

# Send the message on stdin. A mail log can optionally be used to verify delivery.
no2_send_artifacts() {
    local recipient="$1" subject="$2" artifact offset attempt
    shift 2
    local -a attachments=()
    for artifact in "$@"; do
        if [[ ! -s "${artifact}" ]]; then
            echo "Expected result artifact is missing or empty: ${artifact}" >&2
            return 1
        fi
        if [[ -n "${NO2_MAIL_HOST:-}" ]]; then
            for attempt in {1..60}; do
                if no2_mail_command test -s "${artifact}" </dev/null; then
                    break
                fi
                if ((attempt == 60)); then
                    echo "Artifact is unavailable from ${NO2_MAIL_HOST}: ${artifact}" >&2
                    return 1
                fi
                sleep 2
            done
        fi
        attachments+=(-a "${artifact}")
    done

    if [[ -n "${NO2_MAIL_LOG:-}" ]]; then
        offset=$(no2_mail_command stat -c %s "${NO2_MAIL_LOG}" </dev/null)
    fi
    no2_mail_command mailx -s "${subject}" "${attachments[@]}" "${recipient}" || return
    if [[ -z "${NO2_MAIL_LOG:-}" ]]; then
        echo "Submitted result email to ${recipient}"
        return
    fi

    for attempt in {1..30}; do
        if no2_mail_command tail -c "+$((offset + 1))" "${NO2_MAIL_LOG}" </dev/null \
            | grep -F "to=<${recipient}>" | grep -F 'status=sent' >/dev/null; then
            echo "Confirmed SMTP delivery of results to ${recipient}"
            return
        fi
        sleep 1
    done
    echo "Could not confirm SMTP delivery in ${NO2_MAIL_LOG}" >&2
    return 1
}
