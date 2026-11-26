import torch
#import inspect
from transformers import AutoTokenizer, AutoModelForCausalLM
modelName = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(modelName)
model = AutoModelForCausalLM.from_pretrained(modelName)

model.eval()

messages = [

    {"role" : "user" , "content" : "Explain what is the sunk cost fallacy in behavioral psychology in 3 sentences"}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize = False,
    add_generation_prompt = True
)

inputs = tokenizer(text, return_tensors = "pt")
input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]
#tokenizer return type - input_ids - tensor, attention mask - tensor

max_new_tokens = 30
generated_tokens = []
for i in range (max_new_tokens):

    with torch.inference_mode(): #bcuz we arent training the model, save memory and computation by disabling autograd tracking etc during inference
        if i == 0:
            output = model( #pytorch calls the model.forward()
                input_ids = input_ids,
                attention_mask = attention_mask,
                use_cache = True
                #these var (lhs) are jus the arguments the forward method of the model expects
            )# could have done model(**inputs)
        else:
            output = model(
                input_ids = next_token.unsqueeze(-1),
                attention_mask=attention_mask,
                cache=cache,
                use_cache=True
            )
    #print(type(output))
    #print(output.keys())
    #print(output.logits.shape)
    
    cache = output.cache
    #print("cache type: ", type(cache))
    #print("cache seq len: ", cache.get_seq_length())
    #print("number of layers: ", len(cache.layers))

    #layer0 = cache.layers[0]
    #print("layer cache type:", type(layer0))
    #print("key shape: ", layer0.keys.shape)
    #print("val shape: ", layer0.values.shape)

    logits = output.logits
    print("current seq shape ",input_ids.shape)
    print("logits shape: ", logits.shape)

    next_token_logits = logits[:,-1,:] # now shape is 1, vocab size

    #greedy selection
    next_token = next_token_logits.argmax(dim = -1) 
    print("next token id: ", next_token.item())#.item extracts the scalar int
    print("decoded token:", tokenizer.decode(next_token))
    if next_token.item() == tokenizer.eos_token_id:
        break
    input_ids = torch.cat(
        [input_ids, next_token.unsqueeze(-1)], dim = -1
    )#unsqueeze needed to add a dim to make nexttoken id tensor same dim as input_ids
    attention_mask = torch.cat(
        [attention_mask, torch.ones_like(next_token.unsqueeze(-1))], dim = -1
    )
    generated_tokens.append(next_token.item())

print("The generated output is:\n")
print(tokenizer.decode(generated_tokens))

cached_tokens = generated_tokens.copy()
print("cached output: ", tokenizer.decode(cached_tokens))


#without cache
input_ids = inputs["input_ids"].clone()
attention_mask = inputs["attention_mask"].clone()
generated_tokens = []
for i in range (max_new_tokens):

    with torch.inference_mode(): #bcuz we arent training the model, save memory and computation by disabling autograd tracking etc during inference
        output = model( #pytorch eventually calls the model.forward()
            input_ids = input_ids,
            attention_mask = attention_mask,
            use_cache = False
                #these var (lhs) are jus the arguments the forward method of the model expects
        )# could have done model(**inputs)
        
    logits = output.logits
    #print("current seq shape ",input_ids.shape)
    #print("logits shape: ", logits.shape)

    next_token_logits = logits[:,-1,:] # now shape is 1, vocab size
 

    #greedy selection
    next_token = next_token_logits.argmax(dim = -1) 
    print("next token id: ", next_token.item())#.item extracts the scalar int
    print("decoded token:", tokenizer.decode(next_token))
    if next_token.item() == tokenizer.eos_token_id:
        break
    input_ids = torch.cat(
        [input_ids, next_token.unsqueeze(-1)], dim = -1
    )#unsqueeze needed to add a dim to make nexttoken id tensor same dim as input_ids
    attention_mask = torch.cat(
        [attention_mask, torch.ones_like(next_token.unsqueeze(-1))], dim = -1
    )
    generated_tokens.append(next_token.item())

print("The generated output is:\n")
print(tokenizer.decode(generated_tokens))


uncached_tokens = generated_tokens.copy()

print("Cached:", cached_tokens)
print("Uncached:", uncached_tokens)
print("Identical:", cached_tokens == uncached_tokens)

#print(inspect.signature(model.forward))
#print(tokenizer.eos_token)
#print(tokenizer.eos_token_id)