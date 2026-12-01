# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 |   7 | 한정민 |  |
| 302 | 7   | 박찬 | |
| 302 | 7   | 송래혁 | |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (B, 784)
-> Affine 1                   (B, H)
-> ReLU                       (B, H)
-> Affine 2 / logits          (B, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (B, H)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: 
   ```text
   Affine #1
    x : (128, 784)
    W : (784, 128)
    b : (1, )
    
    Affine #2
    x : (128, 128)
    W : (128, 10)
    b : (1, )
    ```
    ```
    x_batch                       (128, 784) (Batch, )
    -> Affine 1                   (128, 128) (Batch, Hidden)
    -> ReLU                       (128, 128) (Batch, Hidden)
    -> Affine 2 / logits          (128, 10)  (Batch, )
    -> SoftmaxWithLoss            scalar

    loss
    -> dlogits                    (128, 10)  (Batch, )
    -> Affine 2 backward          dW2 (128, 10) / db2 (10, ) / dx (128, 128)
    -> ReLU backward              (128, 128) (Batch, Hidden)
    -> Affine 1 backward          dW1 (784, 128)/ db1 (128, ) / dx (128, 784)
    -> optimizer update
    ```

- `dW = x.T @ dout`이 되는 이유:
    ```text  
    한 샘플의 출력 하나에는 여러 가중치가 영향을 준다.
    같은 `dout`을 받아도 각 가중치의 기울기는 자신의 입력값에 따라 달라진다.
    dw1 = x1 * dout
    dw2 = x2 * dout

    dw1 = x1_A * dout_A + x1_B * dout_B + ....
    이 계산을 행렬 내적이 한 번에 수행하기 때문에 위와 같은 식을 사용한다.
    ```
- `db`를 batch 방향으로 합산하는 이유
    ```text
    같은 편향을 모든 샘플이 공유한다.  
    b[m] 하나는 N개 출력 y[0, m] - y[N-1, m]에 모두 영향을 준다.  
    연쇄법칙에서 한 변수가 여러 경로로 쓰이면 각 경로의 기울기를 더한다.

    추가로, SoftmaxWithLoss가 loss를 배치 평균으로 계산해서 전달한다. dout = (y - t) / N
    여기서 다시 평균으로 db를 계산하면 1 / N^2가 되어 너무 작아진다.
    ```
  
- forward 입력을 저장해야 하는 이유:
    ```text
    backward에서 계산하는 데 사용해야 한다.
    backward가 받는 매개변수는 dout 하나뿐이고,
    편미분 등에 이용하는 값은 순전파 때 사용했던 값이기 때문이다.
    ```

### 2.2 ReLU

- forward에서 저장한 mask:
    ```text
    x <= 0 인 값이 들어 있는 위치.
    ```
- backward에서 gradient가 0이 되는 위치와 이유:
    ```text
    ReLU 함수의 그래프, 또는 함수 식을 미분하면
    x <= 0인 부분은 0으로, x > 0인 부분은 1이 된다.
    ```

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이:
    ```text
    logits는 기계가 매긴 "샘플에 대한 점수"이다.
    이 값들의 합은 1일 필요 없고, 음수, 양수, 0 을 포함한 모든 값을 가질 수 있다.
    이 값들을 학습에 그대로 이용하기에는 그 값 자체가 정답에 얼마나 가까운지 나타내지 못하기 때문에
    Softmax 함수를 통해 0 ~ 1 사이의 값으로 만들어 준다.
    ```
- max-shift를 적용한 이유:
    ```text
    Softmax 함수가 exp를 계산하는데, exp 오버플로우를 막기 위해서 작은 숫자로 만들어 주는 것이다.
    지수함수의 계산 법칙 상 빼기 전과 후의 계산 결과가 동일하다.
    ```
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유:
    ```text
    MNIST 해석 결과는 0 ~ 9 각각의 숫자에 얼마나 가까운지 책정한 점수를 반환한다.
    모든 logits가 같다는 것은 모든 점수가 같다는 것이고, Softmax 함수를 통과한 확률의 총 합은 1이기 때문에
    10개 확률이 모두 동일한 것이고, 따라서 1 / 10.

    loss는 -ln(1/10)이 되고, 자연로그 법칙에 따라 ln(10)이 된다.
    ```
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:
    ```text
    
    ```

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유:
    ```text
    gradient는 손실이 가장 빠르게 증가하는 방향이다.
    SGD는 손실을 줄이기 위한 방법이므로, gradient 반대 방향으로 파라미터를 움직여야 한다.
    ```
- 파라미터를 제자리에서 갱신해야 하는 이유:
    ```text
    python 문법 상, param = param - lr * grad는 새로운 배열을 만든다.
    그렇게 되면 gradient가 반영되지 않아 loss가 변하지 않는다.
    한 epoch, 혹은 한 mini-batch 학습이 끝나면, 다음 학습 시작 전에 파라미터를 update해야 하는데
    그러기 위해선 배열의 제자리 변경 -> param -= lr * grad와 같은 식을 사용해야 한다.
    ```
- 한 미니배치에서 실행한 네 단계:
    Forward  : 현재 파라미터로 logits 추측.
    Loss     : logits와 정답으로 미니 배치의 평균 Cross - Entropy 계산.
    Backward : 계산한 Loss로 역전파 할 gradient 계산.
    Update   : 계산한 gradient를 각 파라미터와 계산해서 파라미터를 제자리 갱신.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Day1 13 passed, Day2 26 passed, Day3 10 passed | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (ln(10) = 2.3026) | 출력층 forward |
| gradient check | 최대 상대 오차 | 0.00e+00 (허용 1e-06), 통과 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | 1.650 -> 0.007, 모든 parameter 변화 True | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD, 0.01 |
| epochs / batch size | 500, 128 |
| 파라미터 수 | 101770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss |  0.0004 |
| 관찰한 정확도 | 97.95 |
| 실행 시간 | 1920.2s |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| Softmax 결과에 NaN | 배치 전체의 최댓값을 뺐는데, 음수 방향의 exp 지수의 크기는 상관 없다고 생각함. | logits = [[1000, 999], [0, -1]] 에서 전체 최댓값 1000을 빼면 두 번째 행이 [-1000, -1001]이 되는데, exp를 취하면 0이 된다. | 배치 행 단위가 아닌 전체 최댓값을 뺀 것이 잘못이었음. | 최소 입력 통과, 테스트케이스 통과. |
| Cross-Entropy에서 잘못된 평균 계산 | 확률의 로그값은 음수이므로 음수 부호를 붙이지 않아 틀린 것이라고 생각함. | - | 정답 label을 참조하지 않고 np.sum(temp) / np.size(temp)로 로그 확률을 전체 평균냈다. 계산 결과를 음수로 반환하지도 않았다.| 테스트케이스 통과. |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 동료 | gradient가 (확률 - one_hot) / batch_size가 되는 이유 | 유튜브 등 참고 자료를 검색함. 각 변수가 무엇을 의미하는지 파악하려고 함. | Codex, Claude 교차 질문. |
| 동료 | Affine 계층의 역전파에서 dx, dw, db 식을 도출하는 법 | 계산 그래프, 연쇄 법칙을 통해 수학적으로 계산하려고 시도함. | 동료의 설명, AI 질문. |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: 
    ```text
    two-layer network의 각 단계에서의 입력 shape와 전달 shape.
    numpy 배열과 broadcast 사용을 통한 속도 개선.
    logits와 확률의 차이. 
    ```
- 아직 설명하기 어려운 개념:
    ```text
    Affine 단계의 back-propagation에서 dx, dw, db의 수학적 도출. shape 끼워 맞추기나, "한 변수가 여러 결과에 영향을 준다."는 추상적인 개념으로 이해함.
    틀린 이해는 아니지만 수학 공식은 수학적 증명으로 이해하는 게 결과적으로 좋아 보임. 시간 부족 문제.

    gradient가 (확률 - 정답 one-hot) / batch_size 인 이유.
    각 logit을 조금 바꿨을 때 배치 평균 loss가 얼마나 변하는지 나타내는 값이라는 건 이해함.
    교재에 따르면, Softmax + Cross-Entropy Loss를 함께 미분했을 때 구해지는 기울기다.
    확률을 p, 정답을 y라고 할 때 기울기는 p - y가 된다. (교재 상)
    이 이유를 명확히 설명할 수는 없을 것 같다.
    ```
- 다시 구현한다면 먼저 확인할 것:
    ```text
    어떤 layers를 택하고 있는지.
    어떤 activation 함수와 어떤 loss함수를 택하고 있는지 파악.
    데이터셋은 (학습 + 테스트) 어떤 형식으로 구성되어 있는지, 추론 결과는 어떤 값을 뱉는지.
    Learning rate와 Epoch수가 기본적으로 어떻게 설정되어 있는지 등, 추론 함수들을 호출하는 순서를 확인할 것 같다.
    ```
