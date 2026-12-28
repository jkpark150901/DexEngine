# DexCanvas v0.1 → MuJoCo 단계 현황

기준 입력: `s02__cube1__09__003`, 오른손, DG5F-S, RB-Y1. 이 문서는 이 작업 공간에서 **실제로 실행해 확인한 범위**를 기록한다. 전체 DexEngine 단계 정의는 [pipeline.md](pipeline.md)를 따른다.

| 단계 | 원래 파이프라인의 목적 | 현재 상태 |
|---|---|---|
| 입력 준비 | 원본 Parquet와 object mesh를 MANO keypoints로 변환 | 첫 sequence 완료 |
| Stage 1 | 손 retarget, 접촉 추정, scene 생성, IK | 첫 sequence 완료, IK 품질 경고 있음 |
| Stage 2 | RB-Y1 scene placement, arm IK, retiming, gate | MuJoCo IK/retiming 및 형상 충돌 검사 완료; 접촉 gate와 정식 배치 탐색 미완료 |
| Stage 3 | task 기반 residual RL 학습과 judge | MuJoCo reset/step smoke 및 **실험용** PPO 실행만 완료 |
| Stage 4 | 정책 rollout, 렌더링, train-ready data 생성 | NPZ 저장/재로드 및 영상 렌더 smoke만 완료 |

## 입력과 Stage 1

- 원본: `data/dexcanvas_v01/raw/dexcanvas/data/mocap_ver0.1.parquet`
- 객체: `data/dexcanvas_v01/raw/dexcanvas/objects/` (공식 DexCanvas asset 저장소 연결)
- task: `s02__cube1__09__003`
- reader: `dexengine.data.readers.dexcanvas`; MANO 21 joints, root pose, object pose, STL을 읽는다. `mesh_vertices`는 이 reader의 retarget 입력에 쓰이지 않는다.
- 실행: `dexengine.data.read_raw.hoi`가 keypoints → convex decomposition → fingertip/object contact 추정 → scene → IK 순서로 처리한다. `scripts/stage1_retarget.py`는 TACO 전용이다.

재실행 명령 (`DexEngine` 루트에서):

```bash
LD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/mujoco${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  .venv/bin/python -m dexengine.data.read_raw.hoi \
  --robot-type dg5f_s --dataset-root data/dexcanvas_v01 \
  --datasets dexcanvas --task dexcanvas:s02__cube1__09__003 \
  --min-free-gb 1
```

주요 출력:

```text
data/dexcanvas_v01/processed/dexcanvas/mano/right/s02__cube1__09__003/0/trajectory_keypoints.npz
data/dexcanvas_v01/processed/dexcanvas/dg5f_s/right/s02__cube1__09__003/scene_eq.xml
data/dexcanvas_v01/processed/dexcanvas/dg5f_s/right/s02__cube1__09__003/0/trajectory_kinematic.npz
data/dexcanvas_v01/processed/MANIFEST.sha256
data/dexcanvas_v01/logs/retarget/dg5f_s_hoi.jsonl
```

검증 결과: 원본 604 resampled frames에서 접촉 후보 프레임을 탐지했고, IK 출력은 601행 × `nq=33`이다. `qpos`는 유한하고 `scene_eq.xml`이 MuJoCo 3.4에서 컴파일된다. IK 로그에는 **4프레임의 palm error > 5 cm** 경고가 있다. 다음 단계에 넣기 전 이 구간을 확인해야 한다. 여기의 접촉은 추정치이며 원본 parquet의 `cma_marks_position`을 확정 접촉점으로 사용한 것이 아니다.

## Stage 2: 로봇 scene

`scripts/build_mujoco_rby1_dg5f.py`가 공식 RB-Y1 MuJoCo 모델과 DG5F-S를 결합해 `assets/robots/rby1/mujoco/rby1_dg5f_s.xml`을 만든다. 손 mount는 원본 merged URDF의 `rpy=(π, 0, π)`를 따른다. 원본 Isaac/URDF merge와 마찬가지로 RB-Y1 기본 `EE_BODY`와 `ee_finger_*` 그리퍼 링크, 모터, equality를 제거한다. `scripts/build_dexcanvas_mjcf.py`는 cube1 mesh와 DexEngine `core.desk` 치수의 테이블(상판 z=0.76m, 네 다리)을 포함한 별도 scene을 만든다. RB-Y1 base는 canonical `(-0.70, 0, 0)`, cube1은 테이블 위의 **임시 후보** `(-0.12, 0, 0.80)`에 둔다. 이 후보는 reach map이나 arm IK로 승인된 배치가 아니다. `scripts/stage2_mujoco.py`로 두 scene의 load와 100-step rollout을 확인했다 (손 결합 scene `nq=71`, cube1 포함 scene `nq=78`, `nu=64`).

**아직 연결되지 않은 부분:** stage 1의 `nq=33` 손 scene trajectory를 RB-Y1 `nq=75` 전체 로봇 joint trajectory로 옮기는 arm IK/placement/retiming/gate. 따라서 stage 1 NPZ를 stage 2 robot scene에 그대로 `--qpos`로 전달할 수 없다. smoke 성공은 원래 Stage 2 완료를 뜻하지 않는다.

## Stage 3: 강화학습

2026-12-24 원본 `scripts/stage3_rl.py --mode smoke --dry-run`을 첫 DexCanvas
clip으로 실행했다. `ISAACLAB_DIR`을 현재 checkout으로 지정해도 preflight가
`ModuleNotFoundError: No module named 'isaaclab'`에서 중단됐다. 더 앞의 데이터
계약에도 `ADOPTED` Stage 2 tree와 `status_ledger.tsv`가 없다. 현재 grounded
NPZ/충돌 보고서는 원본 학습기가 읽는 bake tree 및 접촉 레이블을 대신하지 않는다.
따라서 원본 PPO 학습과 fresh-process judge는 시작되지 않았다. TensorBoard
포트 6006은 원본 SKRL 로그 위치 `logs/skrl/dexengine`을 감시하며, 실제 학습
이벤트가 생기기 전까지 run 목록은 비어 있다. 기존 실험용 PPO는 이번 요청에서
실행하지 않았다.

`scripts/stage3_4_mujoco_smoke.py`는 MuJoCo observation/action/reward의 형태만 검사한다. `scripts/train_mujoco_dexcanvas.py`의 PPO는 별도 실험용 코드이며 `qpos_wrist_right` 7개 값을 전체 로봇 `qpos` 폭으로 padding해 MSE 보상으로 쓴다. 손가락, 객체 pose, 접촉, task success를 학습 목표에 반영하지 않는다. 기존 DexEngine residual RL이나 Isaac Lab 학습과 동등한 결과로 간주하면 안 된다. 생성된 `runs/dexcanvas_v01_mujoco_ppo_playback/policy.pt`는 이 실험용 정책이다.

### MuJoCo-warp 기반 Stage 3 (2026-12-24, 새 경로)

`dexengine/rl/mjwarp/` + `scripts/stage3_mujoco_rl.py`는 위 실험용 PPO와 별도로,
Isaac Lab Stage 3 스택과 같은 "reference-base + residual" 설계 및 같은 PPO 구현·
하이퍼파라미터(`KLSafePPO`, `configs/rl/skrl_ppo.yaml`)로 **RB-Y1 전체 바디(팔+
DG5F-S 손, `assets/robots/rby1/mujoco/rby1_dg5f_s_dexcanvas.xml`, nq=78/nu=64)를
`mujoco-warp`로 GPU 배치 스텝**한다. 오른팔(7) + 오른손(20) = 27개 액추에이터만
정책이 제어하고, 나머지(몸통/머리/바퀴/왼팔/왼손)는 매 스텝 참조값에 고정한다.
참조 궤적은 이미 있는 `scripts/stage2_mujoco_ground.py` 산출물
(`runs/mujoco_stage_web/stage2_grounded.npz`, 661프레임)을 그대로 쓴다.

보상은 Isaac Lab의 `tracking.py`/`tracking_base.py`/`task.py`의 `exp(-k*error)` 식을
k값까지 그대로 옮겨 MuJoCo 상태(손목/손가락 5개/level1·level2 관절 바디 위치, 물체
pos/rot/vel/angvel)로 재구현했다 (`dexengine/rl/mjwarp/rewards.py`). 접촉 보상만은
예외: 원본 `contact_grasp`/`contact_match`/`contact_closure` 계열은 retargeting이
주는 손가락별 접촉 라벨이 있어야 하는데 이 DexCanvas clip에는 없으므로
(`contact_labels: false`), 대신 MuJoCo의 실제 접촉 버퍼(`d.contact`)에서 오른손-물체
geom 쌍이 2mm 이내로 닿은 개수를 직접 세는 단순화된 신호를 썼다 — 라벨 매칭 보상의
포팅이 아니다. 종료 조건(`terminations.py`)도 NaN/발산, 속도 상한, 손끝 추적 오차
10cm 초과를 단순화 이식했다(원본의 스케줄 anneal은 없음).

설치: 이 pin의 `mujoco-warp`(`dde89450`)는 `warp.context`를 쓰므로 `warp-lang==1.11.0`
이 필수다(1.19+는 해당 모듈을 제거함, `.venv`에 설치됨). `skrl==1.4.3`, `gymnasium`도
`.venv`에 추가 설치했다 — 둘 다 이전에는 어떤 venv에도 없었다.

실행:

```bash
.venv/bin/python scripts/stage3_mujoco_rl.py \
  --nworld 64 --max-iterations 60 --exp-name smoke_60iter
```

측정 결과(A100 x1, nworld=64, rollouts=32, 60 iteration = world당 1,920 스텝):
약 3분 22초 소요. TensorBoard(`logs/skrl/dexengine_mujoco/smoke_60iter`)의
"Instantaneous reward (mean)"은 policy가 아직 초기화 상태라 탐험 residual이 추적을
흐트러뜨리며 0.93 → 0.64까지 떨어졌다가 60 iteration 끝에 0.78~0.83으로 일부
회복했다 — 60 iteration은 수렴을 보기엔 짧고, reset/step/reward/관측/종료/PPO 갱신
전체 경로가 NaN 없이 끝까지 도는지 확인하는 용도다. 같은 reset 노이즈를 끈 채
`nworld=1`과 `nworld=8`로 10스텝 동일 행동(0) rollout을 비교하면 world 0의 qpos가
10 스텝 뒤 최대 0.003 차이— GPU 배치 솔버의 배치 크기별 부동소수 비결정성으로 보이며,
reset/step 로직 자체의 버그로 보이지는 않는다.

**다음에 더할 것(이번 범위 밖):** 중력/마찰 DR 커리큘럼, RSI, per-side-advantage PPO,
분산/MPS 학습, frozen-eval judge sidecar, async checkpoint, 그리고 더 긴 학습으로
실제 수렴 확인.

#### 리포 기본값(NE=4096, MI=1600) 학습 결과와 손-물체 충돌 수정 (2026-12-25)

`configs/rl/recipe.yaml`의 `uni` 컬럼이 제시하는 기본값(`nworld=4096`,
`max-iterations=1600`, 51,200 스텝/world)으로 A100 1장에서 4시간 26분 돌려
에러·OOM 없이 완주했다 (`exp-name=repo_default_1600`). 다만 TensorBoard 지표상
**실질적인 수렴은 없었다**: 에피소드 평균 길이가 학습 시작 후 3~5% 구간(약 iteration
40~70) 안에 229스텝 → 45~50스텝으로 급락한 뒤 나머지 95% 구간 내내 그 근처에
고정됐고, policy의 log-std는 전체 1600 iteration 동안 사실상 변화가 없었다
(`exp(-1.0)=0.368` → `0.366`). Reward(mean)는 0.8대에서 안정적이었지만 이는 "조기
종료 전 짧은 구간의 쉬운 보상" 평균일 뿐, 실제 과제 수행(660프레임 전체를 들어
올리는 것)과는 무관하다.

`scripts/stage3_mjwarp_rollout.py`(새 스크립트, skrl 체크포인트를 로드해 단일-world
롤아웃을 돌리고 qpos/qvel을 `scripts/view_stage1_mjviser.py`로 재생 가능한 npz로
저장)로 `best_agent.pt`를 재생해 원인을 확인했다: 228스텝째에 손끝-레퍼런스 오차가
서서히 커지다(220스텝 3.2cm → 227스텝 9.5cm) `terminations.py`의 고정 10cm 임계값을
넘겨 `FingertipTrackingExceeded`로 종료됐다. NaN/속도 이상은 없었다.

이 재생 과정에서 뷰어상 **손이 물체를 그대로 관통하는 문제**를 발견했다. 원인은
`terminations.py`가 아니라 MJCF 자체에 있었다: DG5F-S 손 메쉬(양손 42개 바디 전부,
`right_link_*_*`/`right_dg5f_s`/`left_*` 동일)가 `contype=0 conaffinity=0`으로
박혀 있어, 이 원본 scene으로는 **손이 애초에 그 무엇과도 물리적으로 충돌하지
않는다** (몸통/팔/바퀴 등 나머지 720/907 geom은 정상적으로 `1/1`). 이미
`scripts/check_stage2_mujoco_collisions.py`가 "손 proxy geom의 비활성 MuJoCo 접촉
마스크"라고 언급했던 바로 그 설정인데, 그건 Stage 2의 기하학적 거리 감사용이라
문제가 안 됐지만 Stage 3 동역학에서는 손이 물체를 밀거나 쥘 수 없다는 뜻이 되고,
이번 세션 범위인 "접촉·물체 보상"도 구조적으로 거의 항상 0을 관측하고 있었다는
뜻이다.

`dexengine/rl/mjwarp/env_mjwarp.py`의 `_load_mj_model`에 `_enable_right_hand_collision`을
추가해 수정했다: 오른손 geom에 전용 비트(`contype |= 4`)를, DexCanvas 큐브 geom에
짝이 되는 비트(`conaffinity |= 4`)를 추가했다. 기존 비트(0)는 손에서는 건드리지
않았으므로 손끼리의 자기충돌(손가락-손가락)은 그대로 비활성 상태로 남고, 오른손↔
물체 접촉만 새로 활성화된다 — 왼손/다른 바디와 물체의 충돌 범위는 바뀌지 않는다.
수정 후 같은 `best_agent.pt` 롤아웃에서 `nacon`(활성 접촉 수)이 전 구간에 걸쳐
10~57 사이로 관측되어 접촉이 실제로 생성됨을 확인했다. 이 수정은 아직 재학습에는
반영되지 않았다 — `repo_default_1600` 체크포인트는 접촉이 없는 상태로 학습된
것이므로, 접촉 보상이 의미 있어진 새 scene으로 재학습해야 한다.

## Stage 4: 기록과 시각화

`scripts/stage3_4_mujoco_smoke.py`는 rollout NPZ를 기록하고 재로드한다. `scripts/render_mujoco_playback.py`는 실험용 정책의 카메라 영상을 출력한다. 원래 Stage 4의 augmentation, judge 통과 rollout, train-ready episode 패키징은 아직 구현되지 않았다.

원본 MANO와 cube1 입력 시각화는 `scripts/mjviser_dexcanvas_playback.py`를 사용한다. MJCF 자체는 `/home/spatial/jkpark/mjviser_preview.sh <scene.xml> [port]`로 미리 볼 수 있다. `mjviser`는 별도 `.venv_mjviser`에 두어 stage 1의 MuJoCo 3.4와 충돌하지 않도록 했다.

## 다음 작업

1. Stage 1 IK 경고 4프레임을 평가하고 통과/제외 기준 결정.
2. 오른손 retarget trajectory를 RB-Y1 arm IK 및 `nq=75` scene에 배치하고 Stage 2 gate 구현.
3. Stage 2에서 승인된 trajectory와 object/contact 정보를 사용해 MuJoCo RL task와 reward 구성.
4. 독립 평가와 rollout 기록을 거쳐 Stage 4 episode 포맷으로 내보내기.

## 간단 웹 실행기

`scripts/mujoco_stage_web.py`는 고정된 첫 DexCanvas task의 Stage 1 실행, Stage 2 scene 생성/물리 smoke, 실험용 Stage 3 PPO, Stage 4 기록 smoke를 버튼과 로그로 보여준다. Stage 1/2의 mjviser 화면은 각각 포트 8001/8002에 연결한다. 실행: `.venv/bin/python scripts/mujoco_stage_web.py --port 8010 --start-stage2`. Stage 2 버튼의 성공은 reach map/arm IK/gate 통과를 의미하지 않는다.

Stage 2 버튼은 이제 1,000-step smoke 동작을 `runs/mujoco_stage_web/stage2_demo_rollout.npz`로 저장한다. 포트 8002의 viewer는 이 기록을 100프레임으로 샘플링하여 재생한다. 오른팔 관절에 사인파 목표를 준 **뷰어 검증 동작**이며 Stage 1 trajectory나 arm IK 추종 결과는 아니다.
# MuJoCo Stage 2 grounding probe

`scripts/stage2_mujoco_ground.py` is a kinematic probe for the first DexCanvas
clip. It maps the source palm and cube into the RB-Y1 scene, solves the right
arm with a MuJoCo Jacobian, then calls DexEngine's existing
`stretch.stretch_profile`, `warp._resample`, and `gate.checks.speed_ratio`.
It saves a playback NPZ and a JSON report. Run from the repository root:

```bash
./.venv/bin/python scripts/stage2_mujoco_ground.py \
  --out runs/mujoco_stage_web/stage2_grounded.npz
```

This is **not** a substitute for `scripts/stage2_ground.sh` yet. The current
DexCanvas source tree has no `contact_mano_right.npz`, so the grasp gate is
unmeasurable. The placement judge, original URDF surface-ruler and support
guards, cross repair, and the original bake artifact contract are also absent. The
probe reports `ERROR` or `FAIL` rather than an adopted Stage 2 clip. The
initial 139 mm wrist error came from an arbitrary placement without the
placement yaw. At object xy=(-0.30, -0.05) m and yaw=-90°, the 601-frame
sequence has 4.6 mm p99 and 4.8 mm maximum wrist position error after the
shared time warp. This candidate keeps the 8 cm cube inside the tabletop;
the remaining `ERROR` is because the contact sidecar is absent.

### MuJoCo collision audit

`scripts/check_stage2_mujoco_collisions.py` measures signed geom distance on
the grounded trajectory, including the hand proxy geoms with disabled MuJoCo
contact masks. It checks every frame and seven intermediate poses per interval:

```bash
./.venv/bin/python scripts/check_stage2_mujoco_collisions.py \
  --out runs/mujoco_stage_web/stage2_collision_report.json
```

After applying the ArmSpec's left idle arm pose and the HandSpec's finger rest
pose, all 5,281 sampled poses passed the 2 mm arm/hand ↔ desk/torso and arm ↔
object/cross-arm thresholds. Right hand ↔ own object is reported, as in the
original f0 gate: it touched on 1,654 samples and overlapped by up to 17.1 mm.
The object ↔ desk maximum was 0.89 mm. This is a MuJoCo shape-distance audit;
the original URDF surface-ruler guard and contact-label gate remain separate.

