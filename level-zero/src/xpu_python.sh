#!/usr/bin/env bash
set -e

# 1) 경로 설정 (필요하면 버전 번호만 바꿔줘)
VENV="$HOME/workspace/xpu/.venv"
ONEAPI="/opt/intel/oneapi"
COMP_VER="2025.3"   # ls /opt/intel/oneapi/compiler 로 실제 폴더 확인해서 맞춰줘

# 2) oneAPI 런타임 라이브러리 우선하도록 LD_LIBRARY_PATH 세팅
export LD_LIBRARY_PATH="$ONEAPI/compiler/${COMP_VER}/lib:$LD_LIBRARY_PATH"

# 3) (핵심) 같은 버전 쌍의 libsycl + libur_loader 를 미리 로드
LD_PRELOAD="$ONEAPI/compiler/${COMP_VER}/lib/libsycl.so.8:$ONEAPI/compiler/${COMP_VER}/lib/libur_loader.so.0" \
"$VENV/bin/python" "$@"
