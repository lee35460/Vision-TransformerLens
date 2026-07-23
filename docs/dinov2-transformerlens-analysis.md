# TransformerLens를 DINOv2 이상탐지 해석에 사용하는 방안

분석 기준
- 원격 작업 위치: `/home/jwon-lee/workspace/TransformerLens`
- 분석 커밋: `4cd36aaeb5dad931d085bd5d46a12b402fe15272`
- 비교 대상: Hugging Face Transformers v5.4.0의 `Dinov2Model`
- 범위: 코드 구조와 연구 설계 분석. 아직 DINOv2 지원 코드는 추가하지 않았다.

## 1. 결론

TransformerLens의 핵심 가치인 `HookPoint`, 선택적 activation cache, hook 기반 개입은 DINOv2에도 재사용할 수 있다. 그러나 현재 저장소는 독립형 vision encoder를 실행하는 경로가 없고, 기존 CLIP/SigLIP vision bridge도 레이어 입출력 수준만 노출한다. 따라서 지금 DINOv2 adapter부터 구현하면 loader, forward contract, cache 의미론까지 동시에 건드리는 과도한 변경이 된다.

가장 작은 올바른 경로는 다음과 같다.

1. 첫 실험은 TransformerLens 코드를 수정하지 않고 Hugging Face DINOv2의 `output_hidden_states=True`와 PyTorch native forward hook으로 수행한다.
2. 정상 영상만으로 레이어별 patch geometry를 측정해 후보 레이어/특징을 좁힌다.
3. anomaly 성능은 후보 선택이 아니라 별도 검증에만 사용한다.
4. Q/K/V, attention pattern, layer-scale 전후 또는 activation intervention이 실제로 필요하다는 결과가 나온 뒤에만 DINOv2 Bridge를 추가한다.

즉, 이 저장소는 지금 바로 쓸 수 있는 DINOv2 분석 도구가 아니라, 연구 질문이 확정된 뒤 재사용할 수 있는 hook 실행 엔진이다.

## 2. 현재 저장소에 이미 있는 것

### 재사용 가능

- `HookPoint`와 hook registry: 임의 tensor를 관찰·교체할 수 있다.
- `TransformerBridge.run_with_cache(..., names_filter=...)`: 필요한 activation만 선택적으로 저장할 수 있다 (`transformer_lens/model_bridge/bridge.py:2052`).
- 재귀 component 교체: HF 모듈을 generalized component로 감싸고 원래 forward를 유지한다 (`transformer_lens/model_bridge/component_setup.py:47-214`).
- 외부 adapter 등록: 본체를 수정하지 않고 runtime/entry-point adapter를 등록할 수 있다 (`transformer_lens/factories/architecture_adapter_factory.py:175-244`).
- vision 선례:
  - CLIP vision tower (`generalized_components/clip_vision_encoder.py`)
  - SigLIP vision tower (`generalized_components/siglip_vision_encoder.py`)
  - 더 세분화된 Qwen3.5 vision block (`generalized_components/qwen3_5_vision_encoder.py`)

### 현재 지원되는 vision의 실제 범위

vision은 독립 모델이 아니라 LLaVA, Gemma3, Qwen3.5 같은 VLM 내부 tower로만 연결되어 있다. `pixel_values`도 `cfg.is_multimodal=True`인 언어 모델 forward에 추가 인자로 전달된다 (`bridge.py:1873-1880`). 저장소 전체에 DINO/Dinov2 adapter나 등록은 없다.

## 3. DINOv2가 현재 동작하지 않는 정확한 이유

### 3.1 architecture 선택 실패

`SUPPORTED_ARCHITECTURES`에 `Dinov2Model`이 없고, HF config의 `model_type="dinov2"` 매핑도 없다. 따라서 `determine_architecture_from_hf_config()`가 지원 architecture를 찾지 못한다 (`sources/transformers.py:199-273`).

### 3.2 loader가 vision-only 모델을 모른다

loader는 seq2seq, masked LM, multimodal VLM, audio 외에는 `AutoModelForCausalLM`으로 보낸다 (`sources/transformers.py:276-305`). 독립형 DINOv2에는 `AutoModel` 또는 `Dinov2Model`이 필요하다. 또한 audio가 아닌 모델에는 tokenizer를 로드하려 하며 (`sources/transformers.py:728-760`), vision-only processor 분기가 없다.

### 3.3 forward contract가 맞지 않는다

`TransformerBridge.forward`의 첫 입력은 text/token/embedding이다 (`bridge.py:1709-1722`). float tensor는 `inputs_embeds=`로 전달되고 (`bridge.py:1814-1818`, `1903-1906`), `pixel_values=`는 multimodal 언어 모델에서만 허용된다. 반면 DINOv2는 첫 계약이 `forward(pixel_values=...)`이며 token IDs나 `inputs_embeds`를 받지 않는다.

### 3.4 기존 vision bridge의 관찰 해상도가 부족하다

CLIP/SigLIP layer bridge는 각 encoder layer의 `hook_in`/`hook_out`만 제공한다. attention, Q/K/V, attention probability, MLP 내부 submodule을 기본으로 매핑하지 않는다. 따라서 “어느 레이어가 문제인가”는 볼 수 있어도 “그 레이어의 attention mixing, value content, MLP, normalization 중 무엇이 문제인가”는 분리할 수 없다.

또한 두 encoder class의 `hook_patch_embed`와 `hook_pos_embed`는 선언만 되고 forward에서 호출되지 않는다. 각 이름은 파일 내 1회만 등장한다. 실제 embed 관찰은 `embeddings.hook_out` alias에 의존하므로 patch projection과 positional encoding의 효과를 분리하지 못한다.

### 3.5 LLM용 고수준 분석은 그대로 재사용할 수 없다

`ActivationCache`의 핵심 고수준 메서드는 residual stream, unembed, token logit attribution을 전제한다. `patching.py`도 `corrupted_tokens`와 logits metric을 전제로 한다. DINOv2 이상탐지에는 patch grid, 정상 reference geometry, anomaly map/readout이 필요하므로 다음은 그대로 쓰면 안 된다.

- `logit_attrs`, `tokens_to_residual_directions`
- LLM head/MLP residual decomposition을 가정하는 helper
- logits를 평가 함수 입력으로 강제하는 activation patching wrapper

초기에는 `ActivationCache` 객체보다 hook 이름→tensor의 평범한 dict가 더 안전하다.

## 4. DINOv2에서 실제로 관찰해야 할 지점

HF Transformers v5.4.0 원문 구조는 다음과 같다.

- `embeddings.patch_embeddings.projection`: image→patch token Conv2d
- `embeddings`: CLS 결합 + 보간된 positional encoding + dropout
- `encoder.layer[i].norm1`
- `encoder.layer[i].attention.attention.query/key/value`
- `encoder.layer[i].attention.attention`: attention probability도 반환
- `encoder.layer[i].attention.output.dense`
- `encoder.layer[i].layer_scale1`
- 첫 residual addition
- `encoder.layer[i].norm2`
- `encoder.layer[i].mlp`
- `encoder.layer[i].layer_scale2`
- 두 번째 residual addition
- 최종 `layernorm`

원문: https://github.com/huggingface/transformers/blob/v5.4.0/src/transformers/models/dinov2/modeling_dinov2.py

최소 관찰 순서는 아래면 충분하다.

1. patch projection 출력: 국소 texture/edge 정보
2. positional encoding 결합 후: 위치 정보가 정상 geometry를 얼마나 지배하는지
3. 각 block 입력/출력: 레이어별 geometry 변화
4. norm1/norm2 출력: 방향과 크기 변화의 원인이 normalization인지
5. Q/K/V와 attention probability: defect 신호가 섞이거나 정상 영역으로 퍼지는지
6. layer-scale 전후: 작은 branch gain이 신호를 억제하는지
7. 최종 layernorm 전후: 최종 정규화가 anomaly distance를 개선/훼손하는지

주의: v5.4.0의 기본 `Dinov2Model`에는 CLS가 있으나 register token은 없다. register-token checkpoint는 별도의 `Dinov2WithRegistersModel` 계열이므로 첫 지원 범위에 섞지 않는 편이 낫다.

## 5. “어떤 특징/레이어/geometry가 문제인가”를 검증 가능한 질문으로 바꾸기

### 가설 A: 깊은 레이어의 semantic invariance가 작은 결함을 지운다

- 정상-only 징후: 깊어질수록 인접 patch 차이와 국소 intrinsic dimension이 급감한다.
- anomaly 검증: 작은 결함의 pixel AUROC/AUPRO는 감소하지만 image-level AUROC는 유지될 수 있다.
- 반증: geometry 축소가 있어도 국소 anomaly contrast가 유지된다.

### 가설 B: positional component가 정상 covariance를 지배한다

- 정상-only 징후: global centering 후 top eigenvectors가 patch 좌표와 강하게 정렬된다.
- 검증: position-aware centering 후 정상 residual energy가 줄고 anomaly margin이 안정된다.
- 실패 조건: 물체 정렬이 약하면 position-aware mean 자체가 잘못된 정상 모델이 된다.

### 가설 C: anisotropy/hubness가 nearest-neighbor anomaly score를 왜곡한다

- 정상-only 징후: cosine similarity 집중, 일부 patch가 과도한 kNN hub가 됨, 낮은 effective rank.
- 검증: whitening/PCA residual score가 raw cosine/kNN보다 support seed에 덜 민감하다.
- 반증: hubness와 readout 오류 사이에 관계가 없다.

### 가설 D: attention이 국소 defect를 주변 정상 patch로 확산한다

- 정상-only 징후: 레이어가 깊어질수록 attention radius와 spatial smoothing이 증가한다.
- 검증: attention branch 전후 anomaly contrast가 감소하고, 대응 branch intervention으로 회복된다.
- 반증: contrast 손실이 attention이 아니라 MLP 또는 final norm에서 발생한다.

### 가설 E: feature norm 자체가 유용한데 final normalization이 제거한다

- 정상-only 징후: layernorm 전 feature norm은 안정적 위치 구조를 가지지만 후에는 방향만 남는다.
- 검증: pre/post norm readout 비교에서 anomaly 종류별로 일관된 차이가 난다.
- 반증: norm 차이가 nuisance illumination/contrast에만 반응한다.

## 6. 최소 geometry 측정 세트

patch token에서 CLS를 제외하고, 같은 layer에 대해 아래만 우선 계산한다.

- covariance spectrum과 explained variance
- participation ratio: `(tr(C)^2) / tr(C^2)`
- entropy effective rank
- PCA residual energy
- pairwise cosine concentration
- kNN hubness/coverage
- 인접 patch local variation
- 레이어 간 subspace principal angle 또는 linear CKA

centering은 반드시 세 가지를 분리한다.

1. global: 모든 정상 image/position 평균 제거
2. position-aware: 같은 patch 위치의 정상 image 평균 제거
3. per-image: 한 영상 안의 patch 평균 제거

이 셋은 같은 전처리가 아니다. position-aware centering은 정렬된 산업 영상에서 위치 구조를 제거하지만, 비정렬 데이터에서는 결함이 아니라 pose 차이를 증폭할 수 있다. per-image centering은 image-level 전역 이상을 지울 수 있다.

## 7. 이상탐지 평가와 해석의 경계

레이어 선택에 anomaly test 성능을 쓰면 “geometry가 후보를 좁혔다”는 주장을 할 수 없다. 권장 분리는 다음과 같다.

- discovery: 정상 support만 사용해 geometry 후보 band를 선택
- validation: 별도 anomaly split에서 고정 readout으로 검증
- readout: 한 종류만 고정(PCA residual 또는 kNN distance)
- image score: smoothing 전 raw patch field의 고정 upper-tail 통계
- localization: pixel AUROC/AUPRO를 image AUROC와 별도로 보고
- negative result: geometry maximum과 task optimum이 다를 수 있음을 명시

AnomalyDINO도 frozen DINOv2 patch memory를 쓰지만, bilinear upsampling/가우시안 smoothing과 image score가 결합될 수 있다. heatmap sharpening과 image ranking을 같은 개선으로 해석하면 안 된다.

## 8. 구현한다면 필요한 최소 구조

연구 gate를 통과한 뒤 core 지원을 추가할 경우에만 다음이 필요하다.

1. `Dinov2ArchitectureAdapter`
   - `embeddings`, `blocks=encoder.layer`, `ln_final=layernorm`
2. DINOv2 전용 block bridge
   - norm1, q/k/v, attention output, layer_scale1, norm2, MLP, layer_scale2
   - 일반 LLM `BlockBridge`로 억지로 맞추지 않는다.
3. vision-only architecture category
   - loader가 `AutoModel`을 선택
   - tokenizer를 건너뛰고 `AutoImageProcessor`를 사용
4. vision-only forward contract
   - image tensor를 `pixel_values=`로 전달
   - output은 logits가 아니라 `BaseModelOutputWithPooling` 그대로 보존
5. 최소 parity test 하나
   - 같은 image에서 raw HF와 Bridge의 `last_hidden_state`가 일치
   - layer hook tensor shape와 실제 실행 여부 확인

처음부터 `Dinov2WithRegisters`, Dinov2 classification head, segmentation backbone, 모든 attention backend를 지원하지 않는다. 기본 `facebook/dinov2-small`, eager attention, eval mode 한 경로가 연구 질문에 충분하다.

## 9. 권장 첫 vertical slice

코드베이스 수정 없이 다음 한 실험만 먼저 만든다.

- 모델: 기본 DINOv2 small, eval/frozen
- 데이터: 정상 support 일부
- 수집: patch projection, embeddings output, 모든 block output, final norm
- 산출: layer×centering별 effective rank, PCA residual, local variation
- gate: 정상-only 지표가 anomaly 성능을 보지 않고 후보 레이어 band를 재현성 있게 좁히는가

이 gate가 실패하면 TransformerLens adapter는 만들 이유가 없다. 성공하고도 Q/K/V/attention 원인 분리가 필요할 때만 Bridge 구현으로 넘어간다.

## 10. 분석 중 확인된 별도 위험

- CLIP/SigLIP의 `hook_patch_embed`와 `hook_pos_embed`는 현재 실행되지 않는 선언이다. DINOv2 구현 시 이 패턴을 복사하면 안 된다.
- bridge 구성은 원래 HF submodule을 wrapper로 실제 교체한다. hook 이름만 추가되는 비침습적 관찰이 아니므로 raw-HF parity가 필수다.
- `run_with_cache` 기본값은 많은 activation을 저장할 수 있다. vision patch grid에서는 메모리 비용이 크므로 항상 `names_filter`를 사용해야 한다.
- attention implementation은 eager로 고정하지 않으면 attention probability의 의미와 가용성이 backend마다 달라질 수 있다.
- positional embedding interpolation은 새로운 고해상도 evidence가 아니라 기존 position code의 bicubic 재배치다. 이를 feature 해상도 회복으로 해석하면 안 된다.
