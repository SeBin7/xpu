1단계 – 디바이스/메모리 구조 읽기 (이미 절반 완료)

목표: “L0로 내 Arc를 보고, VRAM 모듈/용량을 콘솔에 찍는다.”

API: zeInit, zeDriverGet, zeDeviceGet, zeDeviceGetProperties, zeDeviceGetMemoryProperties

산출물: ze_info.cpp + ./ze_info 실행 결과

2단계 – Context/Queue/CommandList + 메모리 복사만 해보기

목표: “Host→Device→Host memcpy를 Level Zero로 직접 해본다.”

API: zeContextCreate, zeCommandQueueCreate, zeCommandListCreate, zeMemAllocDevice, zeCommandListAppendMemoryCopy

산출물: ze_memcopy.cpp (H2D/D2H round-trip + 결과 검증)

3단계 – 이벤트/타임스탬프 붙여서 시간 측정

목표: “H2D / D2H 각각 걸리는 시간 숫자로 뽑기.”

API: zeEventPoolCreate, zeEventCreate, zeCommandListAppendSignalEvent, zeEventHostSynchronize, zeEventQueryKernelTimestamp

산출물: ze_memcopy_timed.cpp → N, bytes, h2d_ms, d2h_ms 같은 CSV 출력

4단계 – 간단 커널 하나 붙여서 H2D / Kernel / D2H 3분할 타이밍

목표: “dummy kernel(벡터 add 같은 거)을 L0로 실행해보고, compute 시간까지 분리한다.”

API: zeModuleCreate, zeKernelCreate, zeKernelSetGroupSize, zeKernelSetArgumentValue, zeCommandListAppendLaunchKernel

산출물: ze_vecadd_timed.cpp → tile_size / global_size 바꿔 돌려서 타이밍 비교

5단계 – 타일링 실험용 스캐너 + CSV 로거

목표: “타일 크기/배치 조합을 루프로 돌리고, 결과를 CSV로 뽑는다.”

기능:

input: --N, --tile, --repeats 같은 CLI 인자

여러 tile 설정을 돌려서 results.csv 생성

산출물: ze_tiling_scan.cpp + results.csv

6단계 – Python 포장 / TUI or 간단 웹 UI (나중에)

pybind11 또는 간단 subprocess로 C++ 결과 받아서

Python에서 pandas로 CSV 읽고 plot / curses TUI 만드는 쪽