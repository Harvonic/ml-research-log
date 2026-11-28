I wanted to test if ChatGPT could directly look at the weights of a model, and see what it is doing.

So I asked it to train a transformer on some real English text, it chose "Lee journalism corpus". I then asked it to look at the weights and see if its doing and use existing mech interp methods to try to see if it can discover if the model is trying to learn a structure internally to help it.

It then said it discovered that the linear component of the FFNs was developing a negative identity component of approximately -0.25I. This pattern was not present at initialization and gradually emerged throughout training across multiple seeds.

This suggests that the transformer was independently learning to partially counteract its own residual connections. I wondered whether explicitly providing this operation would reduce the amount of computation the model needs to learn it independently, similar to how residual connections explicitly provide an identity transformation.

This motivated Normalized Subtractive Residual (NSR), where a fraction of the normalized input is subtracted from the residual stream.

Modification (Only applied to first layer):
y = x + FFN(LN(x))  (Original)
y = x + FFN(LN(x)) - 0.25 * LN(x)  (NSR)

GPT's Thoughts:
What makes NSR interesting is not just the modification itself, but how it was discovered. Rather than manually proposing an architectural change, we extracted a mathematical operation that the transformer independently developed during training.

The coefficient of 0.25 was derived directly from the trained weights rather than initially selected through hyperparameter tuning. NSR is currently applied only to the first transformer block's FFN, as this is where the strongest negative identity component was observed.

NSR introduces zero additional trainable parameters and negligible theoretical computational overhead. If the improvements persist at larger scales, this could support a broader research methodology in which mechanistic interpretability is iteratively used to discover architectural improvements.

However, it remains unclear whether NSR improves information removal, regulates residual magnitudes, or reduces the burden on the FFN to learn certain transformations. Further experiments are needed to distinguish these explanations.
