## Retrieval results are not yet model context

Retrieval returns ranked chunk records. Before generation, an AI application must decide how much evidence fits and preserve enough identity for the model to cite it.

## A simplified context budget

Language models have finite context windows. Production systems count tokens, but this exercise uses words so the budgeting mechanism is visible without a tokenizer.

For selected chunks $c_1$ through $c_m$ and budget $B$:

$$
\sum_{i=1}^{m} \operatorname{words}(c_i) \leq B
$$

- Count only words in each text field.
- Do not count the source label toward the budget.
- Do not split a chunk to force it into the remaining space.

## Why use a ranked prefix

The retriever has already ordered chunks from strongest to weakest. Taking the longest prefix that fits preserves that ranking and prevents a lower-ranked chunk from replacing stronger evidence merely because it is shorter.

## Why labels matter

Without labels:

Returns are accepted within thirty days.

With labels:

[returns-01] Returns are accepted within thirty days.

The label connects the evidence used for generation to its original chunk. A later answer can cite [returns-01], and application code can verify that the cited id was actually retrieved.

## Complexity

If the selected prefix contains T words, counting and formatting take O(T) time. The returned context also requires O(T) space.