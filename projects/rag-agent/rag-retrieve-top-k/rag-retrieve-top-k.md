## Retrieval returns evidence

The previous step attached one embedding to every chunk record. The embedding makes semantic comparison possible, while the remaining fields explain where the chunk came from and what it says. Retrieval should preserve both parts.

Returning complete records means the next stage can immediately read the selected text, label it with its source id, and build context for the language model.

## Cosine similarity

For query vector $q$ and chunk vector $c$:

$$
\operatorname{cosine}(q,c) = \frac{q \cdot c}{\lVert q \rVert_2 \lVert c \rVert_2}
$$

The dot product measures how strongly the vectors point in the same direction. Dividing by both vector lengths prevents a larger vector from receiving a better score only because of its size.

- A score near 1 means the vectors point in a similar direction.
- A score near 0 means they are largely unrelated.
- A negative score means they point in opposing directions.

When either vector has length zero, this exercise uses a similarity score of 0.0.

## Ranking the chunks

Score every chunk, sort larger scores first, and keep the first $k$ records. Original position resolves equal scores so the same input always produces the same ranking.

The returned records retain their text, source, embedding, and other metadata. Adding the score also makes retrieval inspectable before the evidence reaches generation.