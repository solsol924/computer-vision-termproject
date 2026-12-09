# 평가 실행

아래 명령은 저장소 루트에서 실행한다. Windows PowerShell 예시다. Git LFS로 받은 경우 먼저 `git lfs pull`로 모델과 영상을 가져온다.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r desktop/requirements-eval.txt
~~~

## 1. 모델과 카메라 비교

~~~powershell
.\.venv\Scripts\python.exe desktop/evaluate.py --condition A --models lstm rf --dir data/campus/paired
~~~

카메라별로 노트북과 RealSense 결과가 따로 출력된다. 제공된 p1·p2·p3의 영상 60개를 평가한다. 발표에 사용한 60개 전체의 수치는 [평가 엑셀](../evidence/benchmark.xlsx)에서 확인할 수 있다.

## 2. 학습 데이터 비교

~~~powershell
.\.venv\Scripts\python.exe desktop/evaluate.py --condition A --models lstm --dir data/campus/holdout
.\.venv\Scripts\python.exe desktop/evaluate.py --condition B --models lstm --dir data/campus/holdout
~~~

두 명령은 같은 노트북 영상 15개를 사용한다. A는 `desktop/models_exp/`, B는 `desktop/models_campus/`에서 가중치를 읽는다. B의 원래 가중치 파일명에 들어간 `CondB_Public` 표기는 보존했다. B의 학습 조건은 교내 촬영이다. 특정 영상만 확인하려면 `--dir` 대신 `--video` 뒤에 MP4 경로를 지정한다. 인접한 같은 세션의 라벨 CSV가 필요하다.

결과는 실행별로 `desktop/results/` 아래에 저장된다. `metrics.csv`의 **all**은 유효한 정답과 예측이 있는 프레임, **pure**는 최근 30프레임의 정답이 모두 같은 프레임이다. `timing_offline.csv`에는 손 검출·모델 처리 시간이, `cm_*.csv`에는 정답(행)과 예측(열)의 건수가 들어 있다. `pred_*.csv`에서 각 프레임의 정답과 예측을 대조할 수 있다. 기본 실행은 좌우 반전을 적용하며, 실행 설정과 장치 정보는 결과 폴더에 기록된다.

## 3. 손동작별 오류를 보여주는 90구간 분석

~~~powershell
.\.venv\Scripts\python.exe evidence/segments/segments.py data/campus/holdout desktop results/central-windows
~~~

각 영상의 여섯 동작에서 중앙 30프레임씩 추출해 구간마다 한 번 판정한다. 이 분석은 원본 방향에서 구간마다 손 검출기와 특징 추출 상태를 새로 시작한다. 제공된 [예측 확률 90행](../evidence/segments/predictions.csv)과 [표시용 혼동행렬](../evidence/segments/confusion.csv)로 결과를 검토할 수 있다. 실행 시 생성되는 `counts.csv`의 열은 0~6 순서이며, 표시용 표는 ‘기타’ 열을 맨 뒤에 둔다.
