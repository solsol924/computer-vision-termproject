# 학습 자료와 교내 촬영 기록

[교내 촬영 목록](campus-files.csv)에서 각 영상과 짝을 이루는 라벨 파일을 찾을 수 있다.

프로젝트에서 비교한 두 학습 조건은 A(병원 공개 데이터)와 B(교내 촬영 데이터)다. 촬영 **1회**는 사람이 한 번 동작을 수행한 세션이다. 같은 세션을 카메라 두 대로 찍으면 MP4 두 개와 공통 라벨 CSV 한 개가 생긴다.

| 자료 | 이 저장소에 있는 파일 | 실험에서의 용도 |
|---|---|---|
| [공개 DataSet1](public/DataSet1/) | 영상 117개, 주석자별 CSV·JSON 379쌍 | 공개 학습 조건 A의 출처 자료 |
| [공개 DataSet3](public/DataSet3/) | 영상 240개, 주석자별 CSV·JSON 350쌍 | 공개 학습 조건 A의 출처 자료 |
| [교내 동시 촬영](campus/paired/) | p1·p2 각 10회. 노트북 영상 20개, RealSense 영상 20개, 라벨 20개 | 보고된 모델·카메라 비교 30회 중 원본을 확보한 20회. B의 학습에 투입한 파일별 명단은 확인되지 않았다. |
| [교내 추가 촬영](campus/holdout/) | p1·p2·p3 각 5회. 노트북 영상 15개, 라벨 15개 | A/B 가중치를 공통 평가한 새 촬영 세션. B의 학습 참여자가 다시 촬영했다. |
| [그 밖의 촬영](campus/extra/) | 첫 촬영의 test1 세션(두 시점), 추가 촬영의 1130_1913 세션(한 시점) | 정규 촬영 목록에서 분리한 영상 3개와 라벨 2개 |

## 발표 표의 30회와 보관된 20회

[평가 엑셀](../evidence/benchmark.xlsx)의 ‘영상별 결과’ 시트에는 p1·p2·p3 각 10회, 카메라별 30개 파일명이 있다. 노트북과 RealSense를 합치면 영상 60개다. 이 중 p3의 첫 촬영 10회분에 해당하는 MP4 20개와 공통 라벨 10개는 제공 자료에서 찾지 못했다. p3의 추가 평가 5회분은 포함되어 있다. 따라서 첫 비교의 전체 수치는 원표에서 검토하고, 코드는 확보된 부분집합에서 실행할 수 있다. [미확보 원본 파일명](paired-missing.csv)

## 라벨 읽기

교내 촬영 CSV의 `frame`은 0부터 시작하는 프레임 번호이고, `time_s`는 경과 시간, `label`은 녹화 프로그램의 안내 시간표에 기록된 목표 동작이다. 라벨은 -1 준비, 0 기타·전환, 1 손바닥, 2 손등, 3 손깍지, 4 손가락 마주 잡기, 5 엄지, 6 손톱 밑이다. 촬영자가 안내보다 늦게 동작을 바꾸면 실제 영상과 시간표 라벨의 경계가 어긋날 수 있다. 각 MP4의 프레임 수, FPS와 대응 라벨 파일은 [촬영 목록](campus-files.csv)에 기록했다.

공개 데이터의 CSV는 `frame_time,is_washing,movement_code` 형식이다. 같은 영상에 여러 주석자가 있어 주석 파일 수와 영상 수가 다르다. 원 데이터에는 수도꼭지를 잠그는 동작 코드 7도 있다. 최종 학습 당시의 주석자 병합 규칙, 코드 7 처리, 개별 파일의 학습·검증 분할표 및 최종 학습 스크립트는 확인되지 않았다. 357개는 보유 원본의 수이며 실제 학습에 투입한 영상 수는 별도로 확정할 수 없다. 가중치로 추론하고 평가하는 절차는 [평가 안내](../docs/evaluation.md)에 있다.

## 공개 자료의 출처와 이용 조건

Atis Elsts, Maksims Ivanovs, Martins Lulla, Aleksejs Rutkovskis, Andreta Slavinska, Aija Vilde, Anastasija Gromova (2021). *Hand Washing Video Dataset Annotated According to the World Health Organization’s Handwashing Guidelines*, v1. 원본 배포분 중 DataSet1과 DataSet3의 영상·주석·통계 파일을 수록했다. 두 ZIP의 MD5는 각각 `be7d8776e6222705175298b7dbf720c6`, `e47f52eeeefb136584daf40ff5514cf8`이다. 이 자료에는 원 저자의 CC BY-SA 4.0 조건이 적용된다. [Zenodo 원본](https://zenodo.org/records/4537209) · [라이선스](https://creativecommons.org/licenses/by-sa/4.0/) · [파일 목록](public-files.csv)
