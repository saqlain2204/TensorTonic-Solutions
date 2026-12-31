import math

def create_chunk_embeddings(chunks, token_embeddings, attention_masks):

    ans = []

    for i in range(len(chunks)):
        dim = len(token_embeddings[i][0])
        embedding = [0.0]*dim

        count = 0

        for j in range(len(attention_masks[i])):
            if attention_masks[i][j] == 1:
                for k in range(dim):
                    embedding[k] += token_embeddings[i][j][k]
                count += 1

        if count > 0:
            for k in range(dim):
                embedding[k] /= count

        norm = math.sqrt(sum(x*x for x in embedding))

        if norm > 0:
            for k in range(dim):
                embedding[k] /= norm

        temp = chunks[i].copy()
        temp["embedding"] = embedding
        ans.append(temp)

    return ans