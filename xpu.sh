#!/usr/bin/env bash
set -e

VENV="$HOME/workspace/xpu/.venv"
ONEAPI="/opt/intel/oneapi"

# oneAPI 환경
# source "$ONEAPI/setvars.sh"

# 컴파일러를 icpx로 강제
export CC=icx
export CXX=icpx

# 라이브러리 경로 + libsycl, libur_loader 맞춰주기
export LD_LIBRARY_PATH="$ONEAPI/compiler/latest/lib:$LD_LIBRARY_PATH"

LD_PRELOAD="$ONEAPI/compiler/latest/lib/libsycl.so.8:$ONEAPI/compiler/latest/lib/libur_loader.so.0" \
  "$VENV/bin/python" "$@"
