#!/usr/bin/env bash
# Capture version and build inputs without serial numbers, hostnames or user paths.
set -euo pipefail
: "${PYTHON:=python3}"
: "${A7_IMAGE:=a7-build:local}"
date -u '+captured=%FT%TZ'
uname -srm
if [[ $(uname -s) == Darwin ]]; then sw_vers; fi
cc --version | sed -n '1,2p'
python3 --version
"$PYTHON" -c 'import platform, serial; print("serial_python="+platform.python_version()); print("pyserial="+serial.__version__)'
docker version --format 'client={{.Client.Version}} engine={{.Server.Version}}'
docker image inspect "$A7_IMAGE" --format 'image={{.Id}} os={{.Os}} arch={{.Architecture}}'
echo "runner_source_commit=$(git log -1 --format=%H -- run.c stream.c layout.c stream.h profile.h compact.c compact.h model.h kernel.h weights-check.h)"
shasum -a 256 Makefile run.c stream.c layout.c stream.h profile.h compact.c compact.h model.h kernel.h weights-check.h
