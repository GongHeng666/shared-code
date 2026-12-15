#!/usr/bin/env bash
set -eu
exec "$(dirname "$0")/run.sh" train B "$@"
