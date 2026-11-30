# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 7 | 박찬 |  |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요. -> 출력 기준 shape

```text
x_batch                       (128(mini batch) == B, 784)
-> Affine 1                   (B, 128) ( (B, 784) @ (784, 128) + (128,)
-> ReLU                       (B, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2(128, 10) / db2 (10,) / dx (B, 128)
-> ReLU backward              (B, 128)
-> Affine 1 backward          dW1(784, 128) / db1 (128, )/ dx (B, 784)
-> optimizer update        params -= lr * gradient
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.
순전파를 통해 전체 loss 값을 계산하고, 해당 loss의 각 parameter 별 gradient를 구하려 backward propagation을 진행한다. 각 gradient를 모두 구한 후 optimizer를 이용해 params를 update한다.


## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: (x1, x2),(x2, w) , (b == w col,) 
- `dW = x.T @ dout`이 되는 이유: 
  공식 써보기 + 일반화 해봄
- `db`를 batch 방향으로 합산하는 이유:  
  dB는 각 batch에 대해 모두 적용되기 때문에 gradient 계산시 각 batch의 gradient *1 합산해야 함
- forward 입력을 저장해야 하는 이유: back propagation이 forward 입력 필요로 해서

### 2.2 ReLU

- forward에서 저장한 mask: 입력값 <= 0 boolean
- backward에서 gradient가 0이 되는 위치와 이유:
  - 입력값이 0 이하인 경우,
  ```
  y= {
            0 (x <= 0)
            x (x > 0) 
            }
    dy/dx = {
    0, 
    1
    }
    ```


### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: 
logits는 확률 계산 전 신경망이 도출한 실수 전체 범위의 값이고, 확률은 logits를 이용해 계산한 모든 class의 합이 1인  0 - 1 사이의 각 class의 발생 가능성

  - • 선형 결합의 편의성: 신경망의 가중치 연산(Wx + b) 결과는 마이너스나 큰 양수가 자유롭게 나옵니다. 확률은 0과 1 사이여야 하므로 선형 연산만으로 다루기 어렵지만, 로짓은 범위 제한이 없어 그대로 더하고 뺄 수 있습니다.
  • 수치적 안정성(Numerical Stability): 확률이 0.0000001처럼 극단적으로 작아지면 로그 연산(\(\log p\)) 시 컴퓨터가 계산 오류(언더플로우)를 일으키기 쉽습니다. 로짓 상태로 손실 함수를 계산하면 지수·로그가 상쇄되어 계산이 훨씬 정확하고 안정적입니다.
  • 기울기(Gradient) 소실 방지: 확률이 0이나 1에 너무 가까워지면 시그모이드/소프트맥스의 기울기가 0에 가까워져 학습이 멈출 수 있지만, 로짓 상태에서는 기울기가 잘 유지됩니다.

- max-shift를 적용한 이유: 
  - overflow 막기 위해
  - shift가 동일해서 
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
  softmax를 적용했을 때, n개 class에 대해, 각 확률은 1/n
    CE loss 를 적용한다면 정답이 하나이므로 모두 - ln (1/n) = ln (n)

underflow는? - 일어날 수는 있지만, 계산에 영향 없고 결과가 유효 (overflow는 nan)

0으로 나누기(ZeroDivisionError) 방지: 최댓값 위치의 항이 항상 1.0 이므로, 나머지 모든 항이 언더플로우로 0.0이 되더라도 분모는 최소 1.0 이상이 보장됩니다. (만약 모든 원소가 동시에 언더플로우되면 분모가 0이 되어 0/0 = NaN이 뜨겠지만, 최댓값을 뺐기 때문에 최소 1개는 무조건 1.0입니다.)

의미적 정확성: 원래 확률이 $10^{-400}$처럼 극단적으로 작은 오답 클래스의 확률을 부동소수점 한계로 0.0으로 반올림(근사)하는 것은 실제 확률값과 오차가 거의 없으므로 수치적으로 완전히 안전합니다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:
  - softmax - w/ CE 의 gradient가 해당 수식으로 나오며, 각 출력층의 gradient가 정답과의 오차로 기능함
-

   전체 gradient 합은 0이기 때문에, 정답과의 차이와 전체 강도가 비례 (?)

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: sgd는 parameter별 gradient를 빼서 0( local minimum)으로 진행할 때까지 빼기 때문
- 파라미터를 제자리에서 갱신해야 하는 이유: 다음 epoch, minibatch에서 해당 수치로 추론해야하기 때문
- 한 미니배치에서 실행한 네 단계: 
forward => loss => backward => update

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 |  | 값과 shape |
| 초기 loss | `ln(10)`과 비교 |  | 출력층 forward |
| gradient check | 최대 상대 오차 | approx. 0 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 |  ->  | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | shape 확인 | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD,  0.1 |
| epochs / batch size | 10,  128  |
| 파라미터 수 | 101 770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% |
| 실행 시간 | 5.6s |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| shape 오류  | layer,  relu 등 내부 로직 전부 점검  | shape print | train loss 함수에 잘못된 값 전달 | runtime err. 해결 |
|  |  |  |  |  |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 / 동료 / AI |  |  |  |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:  전체 train 과정/ layer의 행렬 표현과 forward/ backward propagation 과정
- 아직 설명하기 어려운 개념: 행렬 미분 유도
- 다시 구현한다면 먼저 확인할 것: 
