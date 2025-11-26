# src/cpp/__init__.py
import os
from torch.utils.cpp_extension import load

# 현재 디렉토리 (src/cpp)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# C++ 소스 파일 경로
_SRC_CPP = os.path.join(_THIS_DIR, "local_mixer_ext.cpp")

print("[cpp] building/loading local_mixer_ext from", _SRC_CPP, flush=True)

# C++ 확장 모듈 빌드 및 로드
_ext = load(
    name="local_mixer_ext",        # 빌드될 모듈 이름
    sources=[_SRC_CPP],
    extra_cflags=["-O3"],
    verbose=True,                  # 처음 한 번 빌드 로그 보기 좋게
)

print("[cpp] local_mixer_ext loaded OK. Exporting local_mlp_forward", flush=True)

# 외부에서 바로 쓸 함수 export
local_mlp_forward = _ext.local_mlp_forward
# 새 CPU 전용 fused 커널
local_mixer_fused_cpu = _ext.local_mixer_fused_cpu

# 2) SYCL 기반 fused 확장 (local_mixer_sycl_forward)
try:
    _ext_sycl = load(
        name="local_mixer_sycl_ext",
        sources=[os.path.join(_THIS_DIR, "local_mixer_sycl.cpp")],
        extra_cflags=["-O3", "-fsycl"],
        extra_ldflags=["-fsycl"],
        verbose=True,
    )
    local_mixer_sycl_forward = _ext_sycl.local_mixer_sycl_forward
    HAS_SYCL_LOCAL_MIXER = True
except Exception as e:
    print("[cpp] WARNING: failed to build/load local_mixer_sycl_ext:", repr(e))
    HAS_SYCL_LOCAL_MIXER = False
    local_mixer_sycl_forward = None