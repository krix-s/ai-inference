attention(q,k,v) = softmax(Qk_t/root(d))V
Qk_Transpose -> query key sim score
d  = dimension
root(d) scaling factor
multiplying by v combines value vectors

why scale? so that dot product vectors dont grow excessively 
    softmax(2,4) = (0.119,0,881) but softmax(20,40) ~= (0,1)



## Custom Generation + KV Cache

### Greedy generation
- Implemented my own token generation loop instead of using `model.generate()`.
- The model gives logits for every position, but I only need the logits from the last position to predict the next token.
- Used `argmax` to pick the token with the highest logit.
- Added the predicted token to the input and repeated this process.
- Added a limit of 30 new tokens and an EOS check to stop generation.

### KV Cache

**Without cache:**
- Every iteration sends the entire sequence through the model again.
- This means a lot of work from previous iterations gets repeated.

**With cache:**
- First, the entire prompt is processed.
- The model stores the Key and Value tensors from each layer.
- In the next iterations, I only pass the newly generated token.
- It uses the stored K and V from previous tokens instead of calculating them again.

### observation
- Checked the cache dimensions and sequence length while generating.
- The cache sequence length increased by one with every new token.
- Compared cached and uncached generation.
- Both produced the same tokens initially, but differed at token 29.
- The logits for some candidate tokens were very close. Small numerical differences between the two execution paths can change which token gets selected.

### conclusion 
- KV cache saves repeated computation, especially during token-by-token generation.
- It doesn't mean the model skips processing the new token. The new token still passes through all transformer layers.
- Cached generation still needs the full attention mask, even though only one new token is passed to the model.

