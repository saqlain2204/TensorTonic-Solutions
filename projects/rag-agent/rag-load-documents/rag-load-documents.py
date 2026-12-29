def chunk_document(text, chunk_size, overlap):
    """
    Returns: normalized overlapping text chunks
    """
    final_ans = []
    temp = []

    text = text.split()

    for word in text:
        temp.append(word)

        if len(temp) == chunk_size:
            final_ans.append(" ".join(temp))
            temp = temp[chunk_size - overlap:]

    if temp and (not final_ans or len(temp) > overlap):
        final_ans.append(" ".join(temp))

    return final_ans

                