import math

def cosine_similarity(q, c):
    dot = sum(q[i] * c[i] for i in range(len(q)))

    norm_q = math.sqrt(sum(x*x for x in q))
    norm_c = math.sqrt(sum(x*x for x in c))

    if norm_q == 0 or norm_c == 0:
        return 0.0

    return dot / (norm_q * norm_c)
    

def retrieve_top_k(query_embedding, chunks, k):
    """
    Returns: ranked copies of the k most similar chunk records with scores
    """
    score_id = []
    id_score_mapper = {}

    for i, chunk in enumerate(chunks):
        _id = chunk["id"]
        _embedding = chunk["embedding"]
        score = cosine_similarity(query_embedding, _embedding)

        score_id.append([score, i, _id])
        id_score_mapper[_id] = score

    score_id.sort(key=lambda x: (-x[0], x[1]))
    top_k = score_id[:k]

    ans = []

    for _, i, _id in top_k:
        f_chunk = chunks[i].copy()
        f_chunk["score"] = id_score_mapper[_id]
        ans.append(f_chunk)

    return ans
        

    