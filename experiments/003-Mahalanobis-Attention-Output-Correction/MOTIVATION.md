I learned how XSA could improve model performance by removing certain information from the attention output, which made me wonder whether other mathematical operations could be used to remove or emphasize useful information.

This led me to Mahalanobis distance, which is commonly used for anomaly detection because it measures differences while accounting for the variance and correlations between dimensions.

I wondered whether this could be useful for Transformer attention, specifically by measuring the similarity between value vectors and using that information to modify the attention output.

My hypothesis was that this could help the model better distinguish between different token representations, reduce redundant information, or improve how contextual information is combined.

I also wanted to test whether the direction and strength of the correction mattered, and whether combining it with XSA could provide additional improvements.