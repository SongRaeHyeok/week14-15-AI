# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 2 - YYYY-MM-DD

### 오늘 직접 구현한 것

- backward propagation 
  - Softmax w/ CE loss
  - ReLu
  - Affine Layer
  - 

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
- 손으로 확인한 계산:
- 반드시 성립해야 하는 조건:

### 막힌 지점과 해결 과정

- 증상:
- 내가 세운 가설:
- 시도 1:
- 시도 2:
- 해결 또는 다음 확인 항목:

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
|  |  |  |

### 코드 없이 답할 질문 3개

오늘의 TODO]
  - losses.SoftmaxWithLoss.backward
  - activations.ReLU.backward
  - layers.Affine.backward

[테스트]
  => 26 passed in 0.15s

[코드를 보지 않고 답하세요]
  1. dW, db, dx의 shape는 각각 무엇과 같아야 하는가?
    2. W, b, x
  2. ReLU backward에서 gradient가 0이 되는 위치는 어디인가?
    3.  입력값이 <= 0 이면,, - 그래서 mask  사용, 입력값이 0이 아닌 경우는 그대로 보냄
  3. gradient check는 어떤 두 gradient를 비교하는가?
    4. 해석 미분값이 수치 미분값과 유사한지 - 실수하기 쉬워서 검증용으로
