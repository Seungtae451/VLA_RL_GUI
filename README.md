# VLA RL GUI

**Real_to_sim이 만든 장면(usdz)에서 Pi0.5로 추론을 시험하고, Pi0.5를 따라 배운 teacher가 강화학습으로 student를 가르치는 브라우저 GUI입니다.**

대상 작업: 초록 작업대 위의 물체를 **RB-Y1 + Tesollo DG-5F-M 손**이 잡아 **검은 상자** 안에 넣기.

![Linux x86_64](https://img.shields.io/badge/Linux-x86__64-333) ![Isaac Sim 5.1 | 6.2](https://img.shields.io/badge/Isaac_Sim-5.1_%7C_6.2-76b900) ![Pi0.5](https://img.shields.io/badge/VLA-Pi0.5_(openpi)-5b9dff) ![local only](https://img.shields.io/badge/GUI-127.0.0.1:7893-2ea44f)

## 폴더 배치

Real_to_sim과 **같은 위치에 나란히** 둡니다. 이 GUI가 옆 폴더의 `runs/*/output/scene.usdz`와 로봇 URDF, Isaac Sim 설치를 그대로 찾아 씁니다.

```
작업폴더/
├─ Real_to_sim/          ← 영상 → scene.usdz (runs/<작업>/output/scene.usdz)
└─ VLA_RL_GUI/           ← 이 저장소 (inference_rl_vla)
```

```bash
cd 작업폴더            # Real_to_sim이 있는 곳 (Real_to_sim의 setup.sh를 먼저 한 번 실행해 두세요)
git clone https://github.com/Seungtae451/VLA_RL_GUI.git
cd VLA_RL_GUI
bash scripts/setup.sh                  # 미러·인터넷 없이 설치 (필요한 것은 전부 GitHub clone으로 받음)
bash scripts/run_gui.sh                # http://127.0.0.1:7893/
```

**미러 주소가 필요 없습니다.** setup은 PyPI에 가지 않습니다:

| 필요한 것 | 어디서 |
|---|---|
| usd-core, Pillow, numpy (GUI용 `.venv`) | 이 저장소 `wheels/gui/` (SHA256 확인, `--offline --no-index`) |
| openpi-client, websockets, msgpack (Isaac Sim python이 Pi0.5 서버와 통신) | 이 저장소 `wheels/isaac/` (Python 3.11 / 3.12) → Real_to_sim의 `envs/isaac62`, 로컬 Isaac Lab, docker 안 모두 오프라인 설치 |
| uv, Python 3.12 | 옆의 Real_to_sim (`.tools/bin/uv`, `wheels/tools/uv-*.whl`, Real_to_sim이 만든 3.12) |
| Pi0.5 서버 환경 (openpi + JAX) | Pi0.5를 학습한 **기존 openpi 폴더**를 그대로 씀 (`uv run --no-sync`라 실행할 때 네트워크를 쓰지 않음). JAX/CUDA가 수 GB라 저장소에 담을 수 없습니다. |

Real_to_sim이 다른 곳에 있으면 `REAL_TO_SIM_DIR=/path/Real_to_sim bash scripts/setup.sh`, Isaac Lab을 직접 설치했다면 `ISAACLAB_ROOT=/path/IsaacLab bash scripts/setup.sh`.

원격 서버라면 내 PC에서 `ssh -N -L 7893:127.0.0.1:7893 <사용자>@<서버>` 후 `http://localhost:7893/`. 다른 폴더 이름이면 `REAL_TO_SIM_DIR=/path/Real_to_sim bash scripts/run_gui.sh`.

## 화면 순서

| 단계 | 하는 일 |
|---|---|
| **1. 장면** | Real_to_sim 결과 목록에서 usdz를 골라 **불러오기**. 로봇 위치, 물체 목록, 크기, 색을 보여 주고 **초록 작업대와 검은 상자를 자동으로 추천**합니다 (색, 크기, 이름 점수). 표에서 바꿀 수 있습니다. **장면 만들기**는 원본 usdz를 건드리지 않고 `data/projects/default/scene/scene_edit.usda`를 만듭니다. **Isaac Sim에서 보기**는 Real_to_sim의 뷰어(창 또는 WebRTC)로 엽니다. |
| **2. 로봇** | **초기 좌표** x, y, z, roll, pitch, yaw를 넣고 고정(fixed base). usdz의 월드 고정 조인트도 같이 옮기므로 어떤 시뮬레이터에서도 그 자리에 섭니다. **초기 관절값**은 관절 표(URDF 범위 표시)에 직접 넣거나, 알고 있는 값을 `이름: 값` 줄 / JSON으로 한 번에 붙여 넣습니다 (rad 또는 도, 정규식 이름 가능). 범위를 넘는 값은 범위 끝으로 맞추고 알려 줍니다. |
| **3. 물체** | 기본으로 **10×10×10 cm 주황색 상자**가 있습니다. 크기, 색, 질량, 마찰, 위치(비우면 작업대 윗면 가운데), 회전, 학습용 무작위 범위를 정하고 더 추가할 수 있습니다. `role=target` 물체가 잡을 대상입니다. |
| **4. Pi0.5 추론** | openpi 폴더·train config·체크포인트를 고르고 **추론 테스트 시작**. RTC 서버를 이 PC에서 띄우고(1~5분) 장면에서 실시간 청킹으로 에피소드를 돌려 **성공률, 영상, 궤적**을 남깁니다. `실시간 보기`로 내 PC에서 WebRTC로 볼 수 있습니다. |
| **5. 강화학습** | **보상 함수**를 항목별 가중치·매개변수로 정하고(프리셋 있음), **teacher → student** 순서로 학습합니다. 곡선(성공률, 보상)과 체크포인트 재생(▶)이 있습니다. |
| **설정** | Isaac 실행 방식, Claude 키와 호출 한도. |

## Teacher-student 방식

```
Pi0.5 추론 기록 (4단계)                       teacher: 특권 정보(물체·상자 위치, 관절)를 보는 정책
  궤적 + 행동  ─────────────▶  ① 행동 복제 (Pi0.5 행동 따라하기)
                                ② PPO + 보상 함수
                                   · imitation 항목: Pi0.5 관절 궤적을 따라가면 보상
                                   · BC 손실: 매 반복 줄어들어 RL이 Pi0.5보다 나아질 여지
                                          │ teacher_best.pt
                                          ▼
                               student: 실제 로봇이 아는 것(관절 + 잡음 섞인 물체 위치)만 보는 정책
                                ① DAgger: student가 간 상태마다 teacher가 정답 행동을 붙임
                                ② PPO + 보상 함수 + teacher 따라하기 손실(점점 감소)
                                   critic은 특권 정보를 봄 (asymmetric actor-critic)
```

- 행동 공간: 오른팔 7관절 변화량 + 손 1값(펴기 0 ↔ 쥐기 1, `robot.hand_close` 자세 사이 보간). `hand_action: "full"`이면 손 20관절 각각.
- 보상 항목: `reach`, `grasp`, `lift`, `transport`, `above_bin`, `in_bin`, `release`, `success`(종료), `imitation`, `action_rate`, `joint_vel`, `drop`(종료). 성공 = 상자 안 + 정지 + 손 펴짐.
- 학습 중 **중지**를 누르면 체크포인트를 저장하고 끝냅니다.

## Claude 사용 (최소화)

Real_to_sim과 같은 방식(`claude` CLI, API 키 / 구독 토큰 / `claude auth login`)으로 부르지만, **시뮬레이션·학습 루프 안에서는 절대 부르지 않습니다.**

| 언제 | 횟수 |
|---|---|
| 장면에서 작업대/검은 상자를 **로컬 점수로 확신하지 못할 때만** (이름·크기·색 요약 JSON만 보냄, 이미지 없음) | 장면당 1회 |
| 학습 기록 옆 **Claude에게 분석 요청** 버튼을 눌렀을 때 (보상 가중치·하이퍼파라미터 제안) | 누를 때만 |

- 도구 없음(`--tools ""`), MCP 없음, 세션 저장 없음, JSON 답 한 번.
- 같은 질문은 `cache/claude/`에서 답해 **다시 돈을 쓰지 않습니다**. 하루 호출 상한(기본 5회), 호출 기록과 비용은 설정 화면에.
- 키는 Real_to_sim GUI에서 '기억'한 것(`~/.config/real2sim_gui/anthropic_key`)을 그대로 씁니다.

## Pi0.5 체크포인트 조건

- openpi 형식 학습 스텝 폴더 (`<checkpoints>/<config>/<exp>/<step>/`에 `params/` 또는 `model.safetensors`, 그리고 `assets/<asset_id>/norm_stats.json`).
- openpi 코드와 체크포인트는 [pi0.5_analyzer](https://github.com/Seungtae451/pi0.5_analyzer)와 같은 방식으로 부릅니다 (`irv/vla/openpi_load.py`):
  - **openpi 폴더**의 `.venv/bin/python`으로 실행 (cwd = openpi 폴더). 그래서 직접 고친 openpi(예: 60차원) 코드가 그대로 쓰입니다.
  - **train config**: 등록된 이름(`pi05_my_robot`, 화면의 **목록** 버튼) 또는 `path/to/file.py:변수이름`.
  - **norm stats**: 체크포인트 `assets/<asset_id>/` → `assets/` 안에 하나뿐인 것 → openpi `assets/<config>/<asset_id>/` 순서.
  - **오프라인**: PaliGemma 토크나이저는 `토크나이저 파일` 칸 → `~/.cache/openpi` → 옆 폴더의 `pi0.5_analyzer/third_party/paligemma/` 순서로 찾고, `gs://openpi-assets` norm stats는 받지 않습니다. norm stats가 체크포인트(`assets/`)에도 config의 assets 폴더에도 없으면, 4단계 `데이터셋 폴더`(비우면 config의 repo_id로 LeRobot 캐시)의 데이터로 openpi `compute_norm_stats.py`와 같은 방식(repack + data transforms, 최대 20000 프레임, `IRV_NORM_FRAMES`로 변경)으로 한 번 계산해 `computed_norm_stats/`에 저장하고 다음부터 다시 씁니다. 원격 모드에서는 학습 서버 쪽 경로입니다. 학습 서버(SSH) 모드에서는 이 서버에서 찾은 토크나이저 파일(약 4 MB)을 코드와 함께 학습 서버의 `~/.vla_rl_gui_remote/third_party/paligemma/`로 보내 그대로 씁니다 (학습 서버의 `~/.cache/openpi`에 있으면 그쪽이 먼저).
- **관절 순서 · 카메라 · fps는 학습 설정에서 자동으로 읽습니다** (`학습 설정에서 자동으로`, 기본 켜짐): openpi config의 repack transform(데이터셋 키 → 정책 입력 키)과 LeRobot 데이터셋 `meta/info.json`의 state/action `names`, 이미지 크기, fps, `meta/tasks.jsonl`의 task 문장을 읽어 URDF 관절 이름에 맞춥니다 (`.pos` 같은 접미사는 무시). 데이터셋은 `데이터셋 폴더` 칸 → `$HF_LEROBOT_HOME/<repo_id>` → `~/.cache/huggingface/lerobot/<repo_id>` 순서로 찾습니다. 추론을 시작할 때마다 다시 읽고, 결과는 작업 로그와 4단계 화면(**지금 읽기**)에 나옵니다.
- 데이터셋에 이름 목록이 없거나 URDF에 없는 이름이면 그 항목은 화면의 값을 씁니다. 직접 쓸 때 정규식(`^rj_dg_`)은 URDF 순서(rj_dg_1_1, 1_2, ...)로 펼칩니다. 예: `^torso_, ^right_arm_, ^left_arm_, ^rj_dg_, ^lj_dg_` = 60차원.

## Pi0.5 추론: 실시간 청킹(RTC)과 보기

- 서버는 `irv/vla/rtc_server.py`입니다. openpi의 `serve_policy.py`와 같은 websocket 프로토콜이고, 요청에 `rtc`가 있으면 **Real-Time Execution of Action Chunking Flow Policies**(Black et al. 2025, arXiv 2506.07339) Algorithm 1로 청크를 만듭니다: 추론하는 d 스텝 동안 실행될 앞부분은 이전 청크에 고정하고, 그 뒤는 이전 청크의 남은 부분 쪽으로 점점 약하게 당기는 guided inpainting(PiGDM, soft prefix mask `exp`, guidance 상한 β=5). JAX와 PyTorch 체크포인트 모두 됩니다. 이전 청크는 체크포인트의 입력 transform(정규화, delta action, 패딩)을 그대로 거쳐 모델 공간으로 바뀝니다.
- 시뮬레이터 쪽(`irv/vla/rtc.py`): 실행 지평 s = max(d, s_min). 시간 기준 `simulated`는 시뮬레이터가 서버를 기다린 뒤 d = (측정 지연 × 제어 Hz) 스텝만큼 이전 청크를 진행하고 새 청크로 바꿉니다 (GPU 속도와 상관없이 실제 로봇과 같은 상황). `realtime`은 추론을 별도 스레드에서 돌리며 시뮬레이터가 제어 Hz로 계속 돕니다.
- 기록: 에피소드마다 **옆에서 본 영상 + 로봇 카메라**(mp4), 성공 여부, 평균 지연, 청크 경계에서의 액션 튐 비율(1에 가까울수록 매끄러움, RTC 끔과 비교해 보세요).
- **실시간 보기**: 4단계에서 `실시간 보기`를 켜면 Isaac Lab을 `--livestream 2`(WebRTC)로 띄웁니다. Real_to_sim 원격 보기와 같게 내 PC의 **Isaac Sim WebRTC Streaming Client**에서 로그에 나온 서버 주소로 연결합니다 (TCP 49100, UDP 47998).
- **학습 서버에서 띄우기 (원격)**: 4단계 `Pi0.5 서버 위치`를 `학습 서버`로 두고 SSH 주소와 원격 openpi 폴더를 넣으면, 정책 서버(RTC 포함)는 학습 서버의 venv·코드·체크포인트로 돌고 Isaac Sim은 SSH 터널(`127.0.0.1:<포트>`)로 붙습니다. 이 서버에는 openpi 환경이 필요 없습니다. 필요한 파일 5개(`irv/vla/rtc.py, rtc_server.py, openpi_load.py`)는 접속할 때 `~/.vla_rl_gui_remote`로 복사될 뿐 설치하지 않습니다. config 목록, 학습 설정 읽기, 체크포인트 찾기도 원격에서 합니다. 비밀번호 없는 SSH가 필요합니다 (`ssh-keygen` 후 `ssh-copy-id <주소>`). 작업을 멈추면 SSH가 끊기며 원격 서버도 꺼집니다.
- 서버를 직접 띄우려면: `cd ~/openpi && .venv/bin/python <VLA_RL_GUI>/irv/vla/rtc_server.py --config <config> --checkpoint <step 폴더> --port 8000` 후 4단계에서 `떠 있는 서버에 연결`.

## Isaac 실행 방식

Real_to_sim이 설치한 것을 다시 씁니다 (설정 → 실행 방식 `auto`):

1. `Real_to_sim/envs/isaac62` (Isaac Sim 6.2 + Isaac Lab 3)
2. Real_to_sim 설정의 로컬 Isaac Lab (`isaaclab.sh -p`, Isaac Sim 5.1 + Isaac Lab 2.3)
3. docker `nvcr.io/nvidia/isaac-lab:2.3.0` (작업폴더를 같은 경로로 마운트, `--network host`로 Pi0.5 서버 연결)

Isaac Lab 2.x와 3.x의 차이(데이터 접근, 쿼터니언 순서, write API)는 `irv_isaac/labcompat.py`가 맞춥니다.

## 확인한 것 / 남은 것

- **확인함 (GPU 없는 클라우드 컨테이너)**: usdz 읽기·로봇 위치/고정 조인트/초기 관절/주황 상자 쓰기(usd-core), 작업대·상자 자동 판별, Claude 호출 조건·캐시·한도(가짜 claude), 보상 함수, PPO teacher → DAgger+PPO student 학습(장난감 환경에서 성공률 기준 통과), GUI 전체 흐름(브라우저).
- **RTC 확인함**: openpi의 작은(dummy) pi0.5 모델로 guided sampling, 가중치 0이면 기존 sampling과 완전히 같음, 앞 d 스텝이 이전 청크를 따라감, 입력 transform 경유 prefix, websocket 왕복.
- **아직 못 함**: Isaac Sim/Isaac Lab에서 실제 실행, 실제 Pi0.5 체크포인트 추론. 첫 실행에서 나오는 오류(관절/링크 prim 이름, 카메라 위치, 드라이브 게인 등)는 로그를 보여 주시면 맞추겠습니다.
- 손 쥐기 자세(`robot.hand_close`)와 카메라 위치(`cameras`)는 추정값입니다. 실제 값으로 바꾸면 정확해집니다.

`python -m unittest discover -s tests` 로 자체 테스트를 돌릴 수 있습니다 (torch 필요한 학습 테스트 포함).

## RB-Y1 + DG-5F 카메라 장착 위치

RB-Y1에는 카메라가 기본으로 없어서 URDF에 카메라 링크가 없습니다. 기본값은 아래와 같고 4단계 "카메라 위치"에서 바꿀 수 있습니다 (부모 링크 좌표계 기준 위치 m, roll pitch yaw °; 카메라는 자기 +X를 보고 +Z가 위, pitch +가 아래).

- head: `link_head_2`(머리 pan-tilt 링크, +X = 로봇 정면) 앞면 (0.06, 0, 0.03), 20° 아래를 봄. 초기 관절값의 `head_1`(고개 숙임)이 여기에 더해집니다.
- wrist / wrist_left: `rl_dg_palm` / `ll_dg_palm` 기준 (0.05, 0, -0.05), rpy (0, -70, 0). DG-5F 손바닥 좌표계는 손가락이 +Z, 손바닥이 +X(손가락이 +X로 굽고 엄지가 +X 쪽)라서, 손바닥 쪽 손목에서 손가락 방향을 손바닥 쪽으로 20° 기울여 봅니다.

정책이 실제로 받은 화면은 추론 기록의 👁 영상(`episode_XXX_vision.mp4`)에서 확인합니다.
