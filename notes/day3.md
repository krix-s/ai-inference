# Day 3: Sampling Strategies

## 1. Logits and Probability Distribution

- The model outputs logits for every token in the vocabulary.
- Logits are raw scores, not probabilities.
- Softmax converts logits into a probability distribution.
- The probability of a token depends on its score relative to the other tokens.

## 2. Greedy Decoding

- Selects the token with the highest logit at every step.
- Implemented using `argmax`.
- Deterministic: the same logits produce the same token.
- Limitation: can produce repetitive or predictable text because it always chooses the highest-probability token.

## 3. Temperature Sampling

- Temperature scales logits before applying softmax.
- Formula: `softmax(logits / T)`.
- Lower temperature makes the distribution sharper, making high-probability tokens more likely.
- Higher temperature makes the distribution flatter, giving lower-probability tokens a better chance of being selected.
- Implemented using `torch.softmax()` and `torch.multinomial()`.

**Observation:**
- Different runs can produce different outputs because sampling is stochastic.
- Cached and uncached generation may produce different sampled sequences because they consume random numbers independently.
- Therefore, output equality alone is not a reliable test of KV cache correctness.

## 4. Top-K Sampling

- Restricts sampling to the K tokens with the highest logits.
- All other token logits are masked before softmax.
- Sampling then happens only among the selected K tokens.
- Helps prevent unlikely tokens from being selected.

**Implementation:** `torch.topk()` to identify candidate tokens, followed by masking, softmax and multinomial sampling.

## 5. Top-P (Nucleus) Sampling

- Selects the smallest set of tokens whose cumulative probability reaches or exceeds a threshold P.
- Tokens outside this set are removed from the sampling distribution.
- Unlike top-K, the number of candidate tokens can change at every generation step.
- A concentrated distribution may retain fewer tokens, while a flatter distribution may retain more.

## 6. Key Takeaways

- Greedy decoding is deterministic.
- Temperature changes the shape of the probability distribution.
- Top-K places a fixed upper limit on the number of candidate tokens.
- Top-P uses a probability threshold, so the candidate set size is dynamic.
- Temperature, top-K and top-P can be combined to control generation behaviour.

only implemented greedy and temp sampiling yet