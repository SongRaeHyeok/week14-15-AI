# REPORT - NumPy 신경망으로 손글씨 숫자 인식

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 7면조 | 박찬, 송래혁, 한정민 | 각자 구현 → 코어타임 코드 리뷰 → 테스트 통과한 코드만 main 병합 |

## 1. 전체 학습 흐름

B = 128(batch), H = 128(hidden)

```text
x_batch                       (B, 784)      = (128, 784)
-> Affine 1                   (B, H)        = (128, 128)
-> ReLU                       (B, H)        = (128, 128)
-> Affine 2 / logits          (B, 10)       = (128, 10)
-> SoftmaxWithLoss            scalar (loss)

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 (H, 10) / db2 (10,) / dx (B, H)
-> ReLU backward              (B, H)
-> Affine 1 backward          dW1 (784, H) / db1 (H,) / dx (B, 784)
-> optimizer update
```

각 단계가 앞 단계에서 저장한 값을 쓰기 때문에 순서가 바뀌면 안 된다.
Loss는 Forward의 logits가 필요하고, Backward는 Forward/Loss에서 저장한 `self.x`, `mask`, `y_prob`를 쓰고, Update는 Backward가 채운 `grads`가 있어야 한다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: x (B, in) @ W (in, out) + b (out,) → (B, out). b는 broadcasting으로 모든 행(샘플)에 더해진다.
- `dW = x.T @ dout`이 되는 이유: `out[n,j] = Σ x[n,i]·W[i,j] + b[j]`라서 W[i,j]가 1 늘면 out[n,j]는 x[n,i]만큼 늘어난다. W는 모든 샘플에 쓰였으니 연쇄 법칙으로 `Σ_n x[n,i]·dout[n,j]`를 더하면 되고, 이걸 행렬로 쓰면 `x.T @ dout`이다. shape도 W와 같은 (in, out)이 나온다.
- `db`를 batch 방향으로 합산하는 이유: b는 모든 샘플에 똑같이 더해졌기 때문에 샘플별 gradient를 `axis=0`으로 모은다.
- forward 입력을 저장해야 하는 이유: backward에서 dW를 계산할 때 x가 필요하다.

### 2.2 ReLU

- forward에서 저장한 mask: `x <= 0`인 위치. 입력은 `copy()`해서 원본을 바꾸지 않았다.
- backward에서 gradient가 0이 되는 위치와 이유: forward 때 0으로 막힌 위치. 그 칸은 출력에 영향을 주지 않았으니 gradient도 0이다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 클래스별 점수(음수 가능, 합 제한 없음)이고, softmax를 거쳐야 0~1이고 합이 1인 확률이 된다. 모델은 logits까지만 출력한다.
- max-shift를 적용한 이유: exp(1000) 같은 값은 overflow로 nan이 된다. 행마다 최댓값을 빼도 분자·분모가 같이 약분돼서 확률은 같다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: 확률이 전부 0.1이라 -ln(0.1) = ln(10) ≈ 2.3026.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: 정답 칸은 음수(키워야 함), 오답 칸은 양수(줄여야 함)이다. loss가 batch 평균이라 batch_size로 나눈다.
- log(0)은 `log(p + 1e-7)` 대신 `np.clip`으로 막았다. 더하는 방식은 gradient check에서 오차가 생길 수 있다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: gradient가 양수면 값을 키울수록 loss가 커지므로 줄이고, 음수면 키운다. 그래서 `W -= lr * dW`.
- 파라미터를 제자리에서 갱신해야 하는 이유: params와 Affine이 같은 배열을 공유한다. 새 배열을 대입하면 Affine은 예전 W를 계속 써서 학습이 안 된다.
- 한 미니배치에서 실행한 네 단계: `model.forward` → `criterion.forward` → `model.backward(criterion.backward())` → `optimizer.update(params, grads)`

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | 통과 (Day1 forward 13개 포함) | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (ln(10) = 2.3026) | 출력층 forward |
| gradient check | 최대 상대 오차 | 통과, 0.00e+00 (허용 1e-6) | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | 1.650 -> 0.007 | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% (test) |
| 실행 시간 | 약 2.1초 |

학습 전 모델은 테스트 앞 10장을 `[3 2 2 3 2 2 2 2 1 0]`처럼 거의 찍기 수준(정확도 9.87%)으로 예측했는데, 학습 후에는 `[7 2 1 0 4 1 4 9 6 9]`로 정답 `[7 2 1 0 4 1 4 9 5 9]` 중 5를 6으로 본 하나만 틀렸다.

**선택 심화: SGD vs Adam** (같은 초기값, optimizer만 변경)

| | SGD (lr 0.1) | Adam (lr 0.001) |
| --- | --- | --- |
| 첫 → 마지막 epoch loss | 0.4561 → 0.0903 | 0.3510 → 0.0294 |
| 관찰한 정확도 | 97.05% | 97.87% |
| 실행 시간 | 약 2.1초 | 약 3.3초 |

Adam은 gradient의 이동평균(m)과 제곱의 이동평균(v)으로 파라미터마다 이동 크기를 조절해서 loss가 더 빨리 줄었다. 대신 m, v를 따로 계산해서 시간은 약 1.6배 걸렸다. optimizer를 모델과 분리해 둔 구조라 `train()`에 넘기는 객체만 바꾸면 됐다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| softmax에서 `keepdims` 빼면 에러 | max 빼는 식이 틀림 | logits (4, 10) | `max(axis=1)`이 (4,)가 돼서 (4, 10)과 broadcasting 불가. 정사각 (10, 10)이면 에러 없이 열마다 다른 최댓값을 빼서 확률이 틀어짐 | `keepdims=True`로 (4, 1) 유지 → 행 합 1 |
| backward에서 shape 오류 | backward 로직 오류 | 단계별 shape print | loss에 logits (128, 10) 대신 x_batch (128, 784) 전달 | logits 전달로 수정 → 테스트 통과 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 | 3~5장 (softmax, 교차 엔트로피, 오차역전파 계층 구현), 6장 He 초기화 | Day1 forward 구현 | 단위 테스트, 손계산 |
| AI (Claude) | 전체 호출 흐름, 용어(logits, gradient, dout, broadcasting 등) 설명 | Day1 구현 후 이해 안 되는 부분 질문 | 노트북 셀 출력으로 값 확인 |
| AI (Claude) | Day2 backward, SGD, train 연결 코드 작성 | 과제 문서와 TODO 읽기 | 전체 테스트, gradient check, MNIST 실행 후 dW/db/dx 식을 연쇄 법칙으로 다시 유도 |
| AI (Claude) | SGD vs Adam 비교 셀 추가, Adam 원리 설명 | optimizers.py의 Adam 코드 읽기 | 노트북에서 직접 실행해 loss 곡선 비교 |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: 네 단계 흐름, Affine forward/backward 식과 shape, ReLU mask, softmax max-shift와 초기 loss, SGD 제자리 갱신
- 아직 설명하기 어려운 개념: softmax + cross entropy 미분이 (확률 - one-hot)으로 정리되는 과정, Adam의 bias 보정(bias1, bias2)이 필요한 이유
- 다시 구현한다면 먼저 확인할 것: 함수마다 작은 배열로 shape과 값을 확인한 뒤 넘어가기
