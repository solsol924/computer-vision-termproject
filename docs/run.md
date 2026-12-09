# 게임 실행 안내

아래 명령은 저장소 최상위 폴더에서 실행합니다. Git으로 받은 경우 Git LFS를 설치한 뒤 `git lfs pull`로 영상과 RF 모델을 내려받습니다.

## 1. 웹 버전 실행

다음 명령으로 웹앱을 엽니다.

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory mobile
```

1. 같은 컴퓨터의 브라우저에서 [로컬 게임 열기](http://localhost:8000/)를 선택합니다.
2. **카메라 켜기**를 누르고 권한을 허용합니다. 첫 실행에는 CDN에서 MediaPipe Tasks Vision 0.10.14와 ONNX Runtime Web 1.20.1을 받으므로 인터넷 연결이 필요합니다.
3. 양손을 펼쳐 카메라 쪽으로 향하고 3초간 유지합니다. 화면 안내에 따라 동작을 바꾸세요.
4. 종료할 때는 탭을 닫고 터미널에서 Ctrl+C를 누릅니다.

**휴대폰**에서는 `mobile/` 폴더의 파일 구조를 그대로 유지한 채 HTTPS 정적 웹 서버에 배포한 후 해당 주소를 엽니다. 화면을 가로로 놓고 전면 카메라에 양손이 모두 들어오도록 조정합니다. 위의 localhost 주소는 실행한 컴퓨터 전용입니다. 휴대폰에서 PC의 일반 HTTP 주소를 열면 카메라를 쓸 수 없는 경우가 있습니다. 브라우저 버전은 기기에서 카메라 프레임을 처리하며 별도의 Python 추론 서버를 사용하지 않습니다. 배포 주소는 이 패키지에 포함하지 않았습니다.

## 2. PC 버전 및 샘플 실행

기준 환경은 Windows, Python 3.13입니다. PowerShell에서 저장소 루트를 기준으로 실행합니다. 가상환경을 활성화하지 않아도 됩니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r desktop/requirements.txt
.\.venv\Scripts\python.exe desktop/check_sample.py
.\.venv\Scripts\python.exe desktop/check_sample.py --clf rf
```

[샘플 영상](../samples/sink.mp4)은 팀이 교내 세면대에서 촬영한 시연의 51~54초 구간에서 손 주변만 잘라낸 3초 무음 영상입니다. 416 × 240, 15 FPS로 총 45프레임입니다. 정답 라벨은 없습니다. 점검 스크립트는 웹캠을 열지 않고 손 검출, 특징 추출과 모델 추론을 거쳐 30프레임씩 16개 구간의 7개 출력 확률을 확인합니다. 성공하면 `PASS`가 표시됩니다. 정확도 재현용 평가 세트는 별도입니다.

### 웹캠으로 플레이

아래 명령 중 하나만 실행합니다. 서버가 실행되면 브라우저가 열립니다. 카메라를 점유한 다른 프로그램은 먼저 종료하세요.

```powershell
.\.venv\Scripts\python.exe desktop/replay_server.py --clf lstm
```

기준 모델로 비교할 때는 아래 명령을 사용합니다.

```powershell
.\.venv\Scripts\python.exe desktop/replay_server.py --clf rf
```

기본 설정은 원래 실험용 LG 카메라를 찾을 수 있으면 해당 장치를 사용하고, 그 외에는 OpenCV 장치 0을 엽니다. 다른 카메라가 필요하면 같은 PowerShell에서 `$env:PPODDEUK_CAMERA="1"`을 설정한 다음 게임을 실행하세요. 새 터미널을 열면 기본 설정으로 돌아갑니다. 서버는 기본적으로 127.0.0.1에 연결하며 터미널에 주소를 출력합니다. OpenCV 미리 보기 창의 종료 키 또는 터미널의 Ctrl+C로 종료합니다.

**선택 사항**  RealSense와 별도 태블릿 화면을 함께 쓰는 실험은 `desktop/requirements-realsense.txt`를 설치하고, RealSense를 PC에 연결한 뒤 `desktop/replay_server.py --clf lstm --no-browser --ipad <PC의 LAN IPv4>`를 같은 Python으로 실행합니다. 꺾쇠 부분은 실제 PC 주소로 바꿉니다. 신뢰할 수 있는 같은 Wi-Fi에서만 사용하세요. 이 모드는 미리 보기 영상과 게임 상태를 LAN에 전송하므로 출력된 주소를 공개하지 않습니다. 휴대폰 자체 카메라를 쓰려면 1절의 웹 버전을 사용하세요.



