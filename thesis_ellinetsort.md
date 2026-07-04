# ElliNetSoft: Generalization to Gradual Color Transitions

## Motivation

EllipssianNet은 보로노이 다이어그램 기반의 합성 데이터셋으로 학습된다. 이 데이터셋에서 각 폴리곤은 독립적으로 선택된 랜덤 색상으로 채워지며, 인접 폴리곤 간에 색상의 연관성이 없다. 이로 인해 폴리곤 경계에서 색상이 급격하게 변하는 패턴만 학습 데이터에 존재한다.

그러나 실제 이미지에서는 색상이 점진적으로 변하는 영역(그라데이션)이 빈번하게 나타난다. 하늘, 피부, 조명에 의한 음영 등이 대표적인 예이다. 이러한 영역에서 EllipssianNet은 폴리곤 경계를 안정적으로 인식하지 못하며, gradient map과 center map의 예측 품질이 저하된다.

본 장에서는 이 한계를 해결하기 위해 점진적 색상 변화를 포함하는 새로운 합성 데이터셋을 설계하고, 이를 활용한 학습 전략을 제시한다.

## Soft Dataset Design

### Color Assignment via BFS-based Interpolation

기존 데이터셋의 보로노이 다이어그램 생성 과정은 유지하되, 색상 할당 방식을 변경한다. 기존 방식에서는 미리 정의된 색상 팔레트에서 각 폴리곤에 무작위로 색상을 배정하였다. 새로운 방식에서는 두 개의 기준 색상(primary color, secondary color)만을 사용하며, 폴리곤 간의 인접 관계에 기반하여 색상을 보간한다.

구체적인 절차는 다음과 같다:

1. **인접 그래프 구성**: OpenCV의 `Subdiv2D`로부터 Delaunay 삼각분할의 edge list를 추출한다. Delaunay 삼각분할에서 엣지로 연결된 두 시드 포인트는 보로노이 다이어그램에서 인접한 셀에 해당한다. 이를 이용하여 폴리곤 간의 인접 리스트(adjacency list)를 구성한다.

2. **BFS 기반 레벨 할당**: 임의의 폴리곤 하나를 level 0으로 선택하고, 너비 우선 탐색(BFS)을 수행하여 각 폴리곤에 레벨을 할당한다. Level 0 폴리곤에 직접 인접한 폴리곤은 level 1, level 1에 인접하되 level 0이 아닌 폴리곤은 level 2가 되며, 이 과정을 모든 폴리곤이 레벨을 부여받을 때까지 반복한다.

3. **색상 보간**: 최대 레벨을 $L_{max}$라 할 때, 레벨 $l$의 폴리곤에는 다음과 같이 보간된 색상을 할당한다:

$$C(l) = \text{lerp}(C_{primary}, C_{secondary}, \frac{l}{L_{max}})$$

이를 통해 level 0 폴리곤은 primary color, 최외곽 폴리곤은 secondary color를 가지며, 중간 레벨의 폴리곤들은 점진적으로 변화하는 색상을 갖는다. 각 폴리곤은 여전히 단일 색상(flat color)이지만, 전체적으로 보면 그라데이션과 유사한 색상 분포가 형성된다.

### Minimum Color Distance

Primary color와 secondary color가 지나치게 유사할 경우, 사실상 단색 이미지가 되어 폴리곤 경계를 학습할 수 없다. 이를 방지하기 위해 두 색상 간 RGB 유클리드 거리가 200 이상이 되도록 제약을 둔다:

$$\sqrt{(R_1 - R_2)^2 + (G_1 - G_2)^2 + (B_1 - B_2)^2} \geq 200$$

### Dataset Parameters

Soft 데이터셋의 기하학적 파라미터(폴리곤 수, 분포 등)는 기존 데이터셋과 동일하게 유지한다. 이는 색상 분포만 변경하고 기하학적 구조는 보존함으로써, 학습 시 gradient map과 center map에 대한 기존 학습 효과를 유지하기 위함이다.

## Training Strategy

ElliNetSoft의 학습을 위해 두 가지 전략을 비교한다.

### Strategy 1: Fine-tuning

기존 EllipssianNet의 가중치를 초기값으로 사용하고, soft 데이터셋만으로 추가 학습을 수행한다.

- **데이터**: Soft 데이터셋 5,000장
- **학습률**: $10^{-6} \rightarrow 10^{-7}$ (exponential decay)
- **Epoch**: 30
- **목적**: 기존 가중치를 보존하면서 soft 패턴에 적응

### Strategy 2: Mixed Training

기존 EllipssianNet의 가중치를 초기값으로 사용하되, 기존 데이터셋과 soft 데이터셋을 결합하여 학습한다.

- **데이터**: Classic 데이터셋 50,000장 + Soft 데이터셋 5,000장 = 55,000장
- **학습률**: $10^{-4} \rightarrow 10^{-6}$ (exponential decay, 기존과 동일)
- **Epoch**: 100
- **목적**: 두 분포를 동시에 학습하여 일반화 성능 확보

두 전략 모두 Adam optimizer를 사용하며, encoder와 세 decoder head에 동일한 학습률을 적용한다.

## Experimental Results

세 모델(Original, Soft-Mixed, Soft-Fine)을 두 종류의 평가 데이터셋에서 비교한다. Classic 데이터셋은 기존 랜덤 색상 보로노이, Soft 데이터셋은 BFS 기반 보간 색상 보로노이이다. 손실 함수는 모델 출력과 ground truth 간의 MSE이며, log-Cholesky 공간에서 직접 비교한다.

### Per-dataset Evaluation

| | Grad Loss | Center Loss | Cov Loss | Total |
|---|---|---|---|---|
| **Original+Classic** | **0.003212** | **0.000243** | **0.148082** | **0.151538** |
| **Original+Soft** | 0.018735 | 0.001454 | 0.559478 | 0.579666 |
| **Soft-Mixed+Classic** | 0.003203 | 0.000249 | 0.153278 | 0.156730 |
| **Soft-Mixed+Soft** | **0.012214** | **0.000882** | **0.351667** | **0.364763** |
| **Soft-Fine+Classic** | 0.008563 | 0.000763 | 0.382035 | 0.391361 |
| **Soft-Fine+Soft** | 0.018026 | 0.001337 | 0.493416 | 0.512779 |

### Combined (Classic + Soft) Evaluation

| | Grad Loss | Center Loss | Cov Loss | Total |
|---|---|---|---|---|
| **Original+Combined** | 0.004623 | 0.000353 | 0.185482 | 0.190458 |
| **Soft-Mixed+Combined** | **0.004022** | **0.000306** | **0.171314** | **0.175642** |
| **Soft-Fine+Combined** | 0.009423 | 0.000815 | 0.392161 | 0.402399 |

Combined 데이터셋에서 Soft-Mixed 모델은 Original 대비 세 head 모두에서 개선되었다: gradient 13% 감소, center 13% 감소, covariance 7.6% 감소, total 7.8% 감소. 이는 Soft-Mixed 모델이 classic 성능을 거의 보존하면서 soft에서 크게 개선되었기 때문에, 두 분포를 합산한 종합 평가에서도 우위를 점함을 의미한다.

### Analysis

**Soft-Mixed 모델**은 두 데이터셋 모두에서 가장 균형 잡힌 성능을 보인다:
- Classic 데이터셋에서 Original 대비 gradient loss와 center loss가 거의 동일하며 (0.003203 vs 0.003212, 0.000249 vs 0.000243), covariance loss만 3.5% 증가하였다 (0.148 → 0.153).
- Soft 데이터셋에서는 세 head 모두 Original 대비 유의미하게 개선되었다: gradient 35% 감소, center 39% 감소, covariance 37% 감소.

**Soft-Fine 모델**은 두 데이터셋 모두에서 가장 저조한 성능을 기록하였다. Classic 데이터셋에서 gradient loss가 2.7배 증가(0.003 → 0.009)하였으며, soft 데이터셋에서도 Original과 유사한 수준에 머물렀다. 이는 낮은 학습률($10^{-6}$)로 인해 soft 패턴에 충분히 적응하지 못하면서도, 기존에 학습된 classic 패턴의 가중치가 훼손되었음을 시사한다.

### Training Strategy Comparison

Fine-tuning이 실패한 원인은 두 가지로 분석된다:
1. **Catastrophic forgetting**: Soft 데이터만으로 학습하면 classic 분포에 대한 정보가 점진적으로 소실된다.
2. **불충분한 적응**: 낮은 학습률로 인해 soft 패턴을 학습하기에 gradient update가 부족하다.

반면, mixed training은 두 분포를 동시에 포함하므로 catastrophic forgetting을 방지하면서도, 기존과 동일한 학습률을 사용하여 충분한 적응이 가능하다.

Classic 데이터셋에서의 미미한 성능 저하(total loss 3.4% 증가)는 bias-variance trade-off의 자연스러운 결과이다. 단일 분포에 최적화된 모델은 해당 분포에서 항상 최고 성능을 달성하지만, mixed training 모델은 더 넓은 분포를 커버함으로써 실제 이미지에 대한 일반화 능력을 획득한다.

## Discussion

본 연구에서 제시한 soft 데이터셋과 mixed training 전략은 EllipssianNet의 일반화 성능을 향상시키는 효과적인 접근법임을 실험적으로 검증하였다. 특히, 모델 아키텍처의 변경 없이 데이터셋 설계와 학습 전략의 개선만으로 유의미한 성능 향상을 달성하였다는 점에서 의의가 있다.

ResNet18 기반의 현재 아키텍처는 두 분포를 동시에 학습하기에 충분한 capacity를 보유하고 있으며, classic 데이터셋에서의 미미한 성능 저하(3.4%)가 이를 뒷받침한다. 모델 capacity 증가를 통해 이 차이를 회복할 수 있으나, 추가적인 연산 비용 대비 개선 효과가 미미하여 현재 아키텍처를 유지하는 것이 합리적이다.

향후 연구에서는 텍스처, 패턴, 노이즈 등 실제 이미지의 다른 특성을 반영하는 추가적인 합성 데이터셋 설계를 통해 일반화 성능을 더욱 확장할 수 있을 것으로 기대된다.
