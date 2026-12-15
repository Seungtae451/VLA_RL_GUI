# VLA RL GUI

> [!TIP]
> **🤖 AI로 바로 설치하기: [AGENTS.md](AGENTS.md) 지원**
> Claude Code 같은 AI 코딩 도구에 아래 한 줄만 붙여 넣으세요. AI가 [AGENTS.md](AGENTS.md)를 읽고 Real_to_sim 위치와 Isaac Sim 설치를 확인해, 설치부터 실행 확인까지 스스로 합니다.
>
> ```
> https://github.com/Seungtae451/VLA_RL_GUI/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘
> ```

**학습한 Pi0.5 체크포인트를 Real_to_sim이 만든 시뮬레이션 장면에 넣어 바로 돌려 보고, 그 동작을 출발점으로 강화학습(teacher → student)까지 이어 가는 브라우저 GUI입니다.**
코드를 고치지 않고 화면에서 장면, 로봇, 물체, 체크포인트를 고르면 됩니다. 관절 순서, 카메라, fps는 학습 설정에서 알아서 읽습니다.

> "초록 작업대 위 주황 상자를 RB-Y1 + DG-5F 손이 잡아서 검은 상자에 넣게 하고 싶어. Pi0.5는 이미 학습해 뒀어."
>
> → 1단계에서 Real_to_sim 장면을 고르고 **장면 만들기**, 4단계에서 체크포인트를 고르고 **추론 테스트 시작**.
> 몇 분 뒤 에피소드 영상, 정책이 실제로 본 카메라 화면(👁), 관절별 움직임 표, 성공률이 기록에 남습니다.
> 성공한 궤적으로 5단계 **teacher 학습**을 걸어 두고, 끝나면 **student 학습**을 이어서 넣어 둡니다. 작업은 넣은 순서대로 하나씩 돕니다.

![Linux x86_64](https://img.shields.io/badge/Linux-x86__64-333) ![Isaac Sim 5.1 | 6.2](https://img.shields.io/badge/Isaac_Sim-5.1_%7C_6.2-76b900) ![Pi0.5](https://img.shields.io/badge/VLA-Pi0.5_(openpi)-5b9dff) ![RTC](https://img.shields.io/badge/chunking-RTC-c678dd) ![local only](https://img.shields.io/badge/GUI-127.0.0.1:7893-2ea44f)

---

## 이런 분께 필요합니다

- openpi로 **Pi0.5를 학습했는데, 실제 로봇에 올리기 전에 시뮬레이션에서 먼저** 확인하고 싶은 분
- 관절 수를 늘린 **직접 고친 openpi**(예: 60차원 wuji openpi)를 쓰고 있어서, 남이 만든 평가 코드가 맞지 않는 분
- 학습은 **다른 서버**에서 했고, Isaac Sim이 있는 GPU 서버에는 openpi 환경이 없는 분
- VLA가 70% 하는 일을 **강화학습으로 끝까지** 해내게 만들고 싶은 분

## 무엇을 해 주나요

| | |
|---|---|
| 🏗️ **Real_to_sim 장면을 그대로** | 옆 폴더 Real_to_sim의 `scene.usdz` 목록에서 고르면 로봇, 초록 작업대, 검은 상자를 색·크기·이름으로 찾아 줍니다. 원본은 건드리지 않고 로봇 위치·초기 관절값·물체(기본 10 cm 주황 상자)를 얹은 장면을 따로 만듭니다. |
| 🧠 **학습 그대로 불러오기** | [pi0.5_analyzer](https://github.com/Seungtae451/pi0.5_analyzer)와 같은 방식으로 openpi 폴더의 `.venv`, train config 이름, 체크포인트 `assets/`의 norm stats를 씁니다. norm stats가 없으면 데이터셋에서 한 번 계산해 둡니다. |
| 🔀 **관절 순서를 손으로 적지 않음** | openpi config의 repack transform과 데이터셋 `meta/info.json`에서 관절 이름·카메라·fps·task 문장을 읽습니다. 이름 규칙이 URDF와 달라도(`r_arm_1`, `rightHandJoint12` …) 부위와 번호로 맞춰 주고, 어떻게 맞췄는지 보여 줍니다. |
| ⏱️ **실시간 청킹(RTC)** | 논문 *Real-Time Execution of Action Chunking Flow Policies*의 방식으로, 추론하는 동안에도 로봇이 멈추거나 청크 경계에서 튀지 않게 이어 붙입니다. 지연 d와 경계 튐 정도를 기록합니다. |
| 🛰️ **학습 서버에서 정책 돌리기** | 체크포인트와 openpi 환경이 다른 서버에 있으면 SSH로 거기서 정책 서버를 띄우고 터널로 연결합니다. Isaac Sim 서버에는 아무것도 설치하지 않습니다. |
| 👁 **정책이 본 화면 확인** | 에피소드 영상 옆에, 모델에 실제로 들어간 헤드캠·손목캠 화면을 따로 저장합니다. 카메라 위치는 화면에서 바꿉니다. |
| 📋 **어느 관절이 안 움직이는지 한눈에** | 에피소드마다 관절 묶음(몸통, 팔, 손)별로 명령과 실제 움직임을 비교해 "정책이 거의 안 움직임 / 따라가지 못함 / 정상"을 표로 보여 줍니다. |
| 🎓 **teacher → student 강화학습** | Pi0.5 궤적을 따라 배운 teacher가 PPO로 더 나아지고, 실제 로봇이 아는 정보만 보는 student를 가르칩니다. 보상은 항목별 가중치로 화면에서 정합니다. |
| 🧾 **작업 대기열** | 장면 만들기, 추론, 학습을 여러 개 눌러 두면 넣은 순서대로 하나씩 돕니다. 대기 중인 작업은 취소할 수 있습니다. |
| 🔒 **설치에 미러·인터넷이 필요 없음** | 필요한 휠은 저장소에, uv와 Python은 Real_to_sim에 있습니다. GUI는 `127.0.0.1`에서만 열리고, Claude는 장면이 애매할 때와 버튼을 눌렀을 때만 부릅니다. |

## 작업 흐름

```
 1. 장면              2·3. 로봇·물체            4. Pi0.5 추론               5. 강화학습
 usdz 고르기   ──▶  초기 좌표·관절값    ──▶   체크포인트 고르기    ──▶   teacher 학습  ──▶  student 학습
 장면 만들기        주황 상자 위치            추론 테스트 시작            (Pi0.5 궤적 +     (teacher가
                    (기본값이면 건너뜀)       영상·👁·관절 표 확인         보상 함수)        가르침)
```

GUI 맨 위의 **다음 할 일** 칸이 지금 할 단계를 알려 주고, 왼쪽 단계 목록의 점이 진행 상태를 보여 줍니다 (회색 아직 · 노랑 하는 중 · 초록 됨 · 파랑 실행 중).
자세한 순서는 [매뉴얼 2장](docs/MANUAL.md#2-권장-작업-흐름)에 있습니다.

## 빠른 시작

필요한 것: Linux x86_64, NVIDIA GPU, 이미 설치해 둔 [Real_to_sim](https://github.com/Seungtae451/Real_to_sim)(Isaac Sim 포함), Pi0.5를 학습한 openpi 폴더와 체크포인트.

Real_to_sim과 **같은 위치에 나란히** 둡니다.

```
작업폴더/
├─ Real_to_sim/          ← 영상 → scene.usdz, Isaac Sim
└─ VLA_RL_GUI/           ← 이 저장소
```

```bash
cd 작업폴더                                      # Real_to_sim이 있는 곳
git clone https://github.com/Seungtae451/VLA_RL_GUI.git && cd VLA_RL_GUI
bash scripts/setup.sh                            # 미러·인터넷 없이 설치, 끝에 자체 테스트
bash scripts/run_gui.sh                          # http://127.0.0.1:7893/
```

GPU 서버에서 돌리고 내 PC 브라우저로 볼 때:

```bash
bash scripts/run_gui.sh --no-browser                       # 서버
ssh -N -L 7893:127.0.0.1:7893 <사용자>@<GPU서버>             # 내 PC, 그 다음 http://localhost:7893/
```

업데이트는 `git pull` 후 GUI를 다시 켜면 됩니다. 저장해 둔 설정은 `data/projects/default/`에 그대로 남습니다.

## 실행 옵션

| 옵션 / 환경 변수 | 설명 |
|---|---|
| `--port <번호>` | 포트 변경 (기본 7893) |
| `--no-browser` | 브라우저 자동 열기 끄기 (원격 서버) |
| `REAL_TO_SIM_DIR=/path/Real_to_sim` | Real_to_sim이 옆 폴더가 아닐 때 (setup.sh, run_gui.sh 둘 다) |
| `ISAACLAB_ROOT=/path/IsaacLab` | Isaac Lab을 직접 설치했을 때 (setup.sh) |
| `IRV_NORM_FRAMES=20000` | norm stats를 데이터셋에서 계산할 때 쓸 최대 프레임 수 |

## 원본은 안전합니다

- Real_to_sim의 `scene.usdz`는 읽기만 합니다. 장면 수정은 `data/projects/default/scene/scene_edit.usda`에 따로 씁니다.
- 학습 데이터셋과 체크포인트는 읽기만 합니다. 데이터셋에서 계산한 norm stats는 이 저장소의 `computed_norm_stats/`에 둡니다.
- 학습 서버(SSH) 모드는 `~/.vla_rl_gui_remote/`에 파일 몇 개를 복사할 뿐 설치하지 않습니다.
- 모든 결과(추론 기록, 학습 체크포인트, 로그)는 `data/projects/<프로젝트>/` 아래에 쌓입니다. 지우면 처음 상태가 됩니다.

## 문서

| 문서 | 내용 |
|---|---|
| 📘 [사용자 매뉴얼](docs/MANUAL.md) | 작업 흐름, 화면 단계별 사용법, 관절 순서 자동 읽기, RTC, 학습 서버 모드, 카메라, 강화학습, 결과 읽는 법, 문제 해결, FAQ |
| 🤖 [AGENTS.md](AGENTS.md) | AI 코딩 도구가 읽고 그대로 설치·실행하는 지침 |
| 🧩 [DESIGN.md](DESIGN.md) | 설계와 구현 결정, 코드 구조 (개발자용) |
